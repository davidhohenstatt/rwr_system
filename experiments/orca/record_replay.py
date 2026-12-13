"""Record ORCA joint positions while you move the hand by hand, then replay them,
or type on a phone from one saved hover pose per key.

    record  Torque off: move the fingers yourself; joint angles are logged to CSV.
    replay  Torque on: the hand plays a recording back at its recorded timing.
    keys    Torque off: hold the hand over a key, type its name and Enter; the
            pose is saved as that key's hover pose in a keymap file.
    type    Torque on: for each character, move to its key's hover pose and tap
            with the wrist (--press-deg), then lift back.

Talks to orca_core directly, without ROS, the teleoperation stack or a policy.
--hand picks the hand (baby, the default, or v2). After orca_core's init_joints
the hand is set up as the deployment controller does it: the config's servo
acceleration ramp, and the wrist's own current limit (wrist_max_current).
Replay and type only preview unless --execute is passed.
"""

import argparse
import contextlib
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

import yaml

# Shared with the deployment controller; plain Python, so it loads without installing faive_system.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/hand_control/orca"))
import hands  # noqa: E402
import servo_profile  # noqa: E402


DEFAULT_HAND = "baby"  # the tinyOrca used for phone typing
DEFAULT_OUTPUT_DIR = Path("logs/orca_recordings")
TRAJECTORY_FILE = "trajectory.csv"
METADATA_FILE = "metadata.json"
WAIT_SLICE_S = 0.05  # longest sleep between two checks of the stop flag
DEFAULT_KEYMAP = Path("logs/orca_keymaps/keymap.json")
COMMAND_RATE_HZ = 50.0  # rate of the interpolated moves (ramps, key moves, wrist taps)
MAX_PRESS_DEG = 30.0  # refuse wrist taps larger than this
QUIT_WORDS = {"done", "quit", "exit"}  # not "q": that is a key
# Characters of the text to type -> key names in the keymap (letters are lowercased).
CHAR_KEYS = {" ": "space", "\n": "enter"}


# --------------------------------------------------------------------------- CLI

def make_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="Torque off; log joint angles while you move the hand.")
    add_hand_arguments(rec)
    rec.add_argument("--rate", type=float, default=50.0, help="Sampling rate in Hz.")
    rec.add_argument("--duration", type=float, default=None,
                     help="Stop after this many seconds (default: until Ctrl+C).")
    rec.add_argument("--countdown", type=float, default=3.0,
                     help="Seconds between torque off and the start of recording.")
    rec.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    rec.add_argument("--name", default=None,
                     help="Recording folder name (default: a UTC timestamp).")

    rep = sub.add_parser("replay", help="Torque on; play a recording back.")
    rep.add_argument("recording", type=Path,
                     help=f"Recording folder (containing {TRAJECTORY_FILE}) or the CSV itself.")
    add_hand_arguments(rep)
    rep.add_argument("--speed", type=float, default=1.0,
                     help="Playback speed factor (0.5 = half speed).")
    rep.add_argument("--loops", type=int, default=1, help="Number of times to play the recording.")
    rep.add_argument("--offset", nargs="+", default=[], metavar="JOINT=DEG",
                     help="Add a constant offset to joints in every frame, e.g. index_mcp=4 "
                          "index_pip=3 to press harder than recorded.")
    rep.add_argument("--ramp-time", type=float, default=2.0,
                     help="Seconds to move from the current pose to the first frame.")
    rep.add_argument("--hold-time", type=float, default=1.0,
                     help="Seconds to hold the last frame before torque is turned off.")
    rep.add_argument("--execute", action="store_true",
                     help="Connect and move the hand (default: preview only).")

    keys = sub.add_parser("keys", help="Torque off; save a hover pose for each key.")
    add_hand_arguments(keys)
    keys.add_argument("--keymap", type=Path, default=DEFAULT_KEYMAP,
                      help="Keymap file to create or add keys to (default: %(default)s).")
    keys.add_argument("--samples", type=int, default=5,
                      help="Readings averaged into each saved pose.")

    typ = sub.add_parser("type", help="Torque on; type text from the keymap's hover poses.")
    typ.add_argument("text", help='Text to type, e.g. "hello world" (space = the key "space").')
    add_hand_arguments(typ)
    typ.add_argument("--keymap", type=Path, default=DEFAULT_KEYMAP,
                     help="Keymap saved by the keys command (default: %(default)s).")
    typ.add_argument("--press-deg", type=float, default=5.0,
                     help="Wrist angle added to the hover pose to tap a key, in degrees. Positive "
                          "bends the wrist towards the palm (config convention); use a negative "
                          "value if your mounting needs the other way.")
    typ.add_argument("--move-time", type=float, default=0.6,
                     help="Seconds to move from one key's hover pose to the next.")
    typ.add_argument("--press-time", type=float, default=0.15,
                     help="Seconds for the wrist to go down (and again to come back up).")
    typ.add_argument("--dwell", type=float, default=0.1,
                     help="Seconds the wrist stays down on the key.")
    typ.add_argument("--ramp-time", type=float, default=2.0,
                     help="Seconds to move from the current pose to the first key.")
    typ.add_argument("--hold-time", type=float, default=0.5,
                     help="Seconds to hold the last hover pose before torque is turned off.")
    typ.add_argument("--execute", action="store_true",
                     help="Connect and move the hand (default: preview only).")
    return parser


def add_hand_arguments(parser):
    parser.add_argument("--hand", choices=sorted(hands.HANDS), default=DEFAULT_HAND,
                        help=f"Which ORCA hand (default {DEFAULT_HAND}); picks its installed config.yaml (calibration.yaml "
                             "is saved beside it), or the repo's when the workspace is not sourced.")
    parser.add_argument("--config", type=Path, default=None,
                        help="This hand's config.yaml, in place of --hand's; calibration.yaml must be "
                             "beside it.")


def resolve_config_path(args):
    """--config if given, else the default config.yaml of --hand (the installed one when available)."""
    if args.config is None:
        args.config = hands.default_config_path(args.hand)
    return args.config


def hand_name(args):
    """--hand when args.config is that hand's own config.yaml (installed or in the repo), else None."""
    own = {hands.config_path(args.hand), hands.default_config_path(args.hand)}
    return args.hand if args.config in own else None


def load_config(path):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    joint_ids = config["joint_ids"]
    if not joint_ids or len(set(joint_ids)) != len(joint_ids):
        raise ValueError("config joint_ids must be non-empty and unique")
    return config


def parse_offsets(items, joint_ids):
    offsets = {}
    for item in items:
        joint, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Offset {item!r} must look like JOINT=DEG")
        if joint not in joint_ids:
            raise ValueError(f"Unknown joint in offset: {joint!r}. Available: {joint_ids}")
        if joint in offsets:
            raise ValueError(f"Joint {joint!r} given twice in --offset")
        offsets[joint] = float(value)
        if not math.isfinite(offsets[joint]):
            raise ValueError(f"Offset for {joint} must be finite")
    return offsets


def positive(name, value):
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def non_negative(name, value):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


# --------------------------------------------------------------------------- recordings

def read_recording(path):
    """Return (times [s], joint names, frames as list of {joint: deg}) of a recording."""
    path = Path(path)
    csv_path = path / TRAJECTORY_FILE if path.is_dir() else path
    with csv_path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if not header or header[0] != "time":
            raise ValueError(f"{csv_path}: first column must be 'time'")
        joints = header[1:]
        times, frames = [], []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{csv_path}: row {len(times) + 2} has {len(row)} columns, "
                                 f"expected {len(header)}")
            t = float(row[0])
            if not math.isfinite(t) or (times and t < times[-1]):
                raise ValueError(f"{csv_path}: timestamps must be finite and non-decreasing")
            times.append(t)
            # Empty cells are joints that could not be read (uncalibrated); leave them alone.
            frames.append({j: float(v) for j, v in zip(joints, row[1:]) if v != ""})
    if len(frames) < 2:
        raise ValueError(f"{csv_path}: a recording needs at least two frames")
    t0 = times[0]
    return [t - t0 for t in times], joints, frames


def make_replay_plan(args, config):
    positive("speed", args.speed)
    non_negative("ramp_time", args.ramp_time)
    non_negative("hold_time", args.hold_time)
    if args.loops < 1:
        raise ValueError("loops must be at least 1")
    joint_ids = config["joint_ids"]
    times, joints, frames = read_recording(args.recording)
    unknown = sorted(set(joints) - set(joint_ids))
    if unknown:
        raise ValueError(f"Recording has joints this config does not know: {unknown}")
    offsets = parse_offsets(args.offset, joint_ids)
    frames = [{j: v + offsets.get(j, 0.0) for j, v in frame.items()} for frame in frames]

    # orca_core clamps every command to the ROMs; report how much would be clipped.
    clipped = {}
    for joint, (lower, upper) in config["joint_roms"].items():
        values = [f[joint] for f in frames if joint in f]
        excess = max([lower - v for v in values] + [v - upper for v in values] + [0.0])
        if excess > 0:
            clipped[joint] = round(excess, 2)
    return {
        "recording": str(Path(args.recording).resolve()),
        "config_path": str(args.config.absolute()),
        "frames": frames,
        "times": times,
        "frame_count": len(frames),
        "recorded_duration_s": round(times[-1], 3),
        "playback_duration_s": round(times[-1] / args.speed * args.loops, 3),
        "speed": args.speed,
        "loops": args.loops,
        "offsets_deg": offsets,
        "clipped_by_rom_deg": clipped,
        "servo_profile": servo_profile.describe(config),
        "max_current_ma": planned_currents(config),
    }


# --------------------------------------------------------------------------- keymaps

def char_to_key(char):
    """The keymap name of a character of the text: letters lowercased, space -> "space"."""
    return CHAR_KEYS.get(char, char.lower())


def load_keymap(path, config):
    """The keymap's {key: {joint: deg}}; refuses a keymap recorded for other joints."""
    data = json.loads(Path(path).read_text())
    if data.get("joint_ids") != config["joint_ids"]:
        raise ValueError(f"{path} was saved for other joints than this config's; "
                         "use the same hand and config as when it was recorded")
    return data


def save_keymap(path, data):
    """Write through a temporary file, so an interrupted save never leaves a broken keymap."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def make_type_plan(args, config):
    if not args.text:
        raise ValueError("Nothing to type")
    if not math.isfinite(args.press_deg) or args.press_deg == 0 or abs(args.press_deg) > MAX_PRESS_DEG:
        raise ValueError(f"press_deg must be non-zero and at most {MAX_PRESS_DEG:g} deg either way")
    for name in ("move_time", "press_time", "dwell", "ramp_time", "hold_time"):
        non_negative(name, getattr(args, name))
    keymap = load_keymap(args.keymap, config)
    poses = keymap["keys"]
    sequence = [char_to_key(c) for c in args.text]
    missing = sorted(set(sequence) - set(poses))
    if missing:
        raise ValueError(f"No hover pose for {missing} in {args.keymap}; saved keys: "
                         f"{sorted(poses) or 'none'}. Add them with the keys command.")
    no_wrist = sorted(k for k in set(sequence) if poses[k].get("wrist") is None)
    if no_wrist:
        raise ValueError(f"Keys {no_wrist} have no wrist angle (wrist not calibrated?)")

    lower, upper = config["joint_roms"]["wrist"]
    clipped = {}
    for key in sorted(set(sequence)):
        pressed = poses[key]["wrist"] + args.press_deg
        if not lower <= pressed <= upper:
            clipped[key] = round(pressed, 2)
    per_key = args.move_time + 2 * args.press_time + args.dwell
    return {
        "keymap": str(Path(args.keymap).resolve()),
        "config_path": str(args.config.absolute()),
        "text": args.text,
        "keys": sequence,
        "poses": {k: poses[k] for k in set(sequence)},
        "press_deg": args.press_deg,
        "wrist_press_outside_rom": clipped,
        "duration_s": round(args.ramp_time + len(sequence) * per_key + args.hold_time, 2),
        "servo_profile": servo_profile.describe(config),
        "max_current_ma": planned_currents(config),
    }


# --------------------------------------------------------------------------- Ctrl+C

@contextlib.contextmanager
def ctrl_c_stops():
    """Make Ctrl+C set a stop flag instead of raising KeyboardInterrupt.

    A KeyboardInterrupt raised inside an orca_core bus transaction leaves the serial
    port marked as in use, so turning torque off and disconnecting then fail. The
    loops check the flag between transactions instead. A second Ctrl+C raises as
    usual, as a way out if the hand stops answering.
    """
    stop = threading.Event()

    def handler(signum, frame):
        if stop.is_set():
            raise KeyboardInterrupt()
        stop.set()
        print("\nStopping (Ctrl+C again to force)...", file=sys.stderr)

    previous = signal.signal(signal.SIGINT, handler)
    try:
        yield stop
    finally:
        signal.signal(signal.SIGINT, previous)


@contextlib.contextmanager
def shielded():
    """Hold back a Ctrl+C until a bus transaction is over, then raise it."""
    hit = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: hit.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if hit:
        raise KeyboardInterrupt()


def wait(seconds, stop, sleep):
    """Sleep up to ``seconds``, in short slices; return False if stop was set."""
    end = seconds
    while end > 0 and not stop.is_set():
        step = min(end, WAIT_SLICE_S)
        sleep(step)
        end -= step
    return not stop.is_set()


# --------------------------------------------------------------------------- hardware

def planned_currents(config):
    """{"fingers": mA, "wrist": mA} this config asks for (wrist None: the same as the fingers)."""
    wrist = config.get("wrist_max_current")
    if wrist is not None:
        wrist = int(hands.clamp_current(int(wrist), config, what="wrist_max_current"))
    return {"fingers": config.get("max_current"), "wrist": wrist}


def set_up_hand(hand, config):
    """What orca_core's init_joints leaves out, as hand_controller_v2.py does it: write the config's servo
    acceleration ramp (and check it reads back), and give the wrist its own current limit. Returns both
    for the metadata."""
    setup = {"servo_profile": servo_profile.apply(hand, config)}
    currents = planned_currents(config)
    if currents["wrist"] is not None:
        fingers = float(hand.config.max_current)
        wrist_motor = abs(hand.config.joint_to_motor_map["wrist"])
        hand.set_max_current([float(currents["wrist"]) if motor == wrist_motor else fingers
                              for motor in hand.config.motor_ids])
        currents["fingers"] = fingers
    setup["max_current_ma"] = currents
    print(f"Servo acceleration {setup['servo_profile'][servo_profile.CONFIG_KEY]} (raw); current limit "
          f"{currents['fingers']} mA on the fingers, {currents['wrist'] or currents['fingers']} mA on the wrist")
    return setup


def open_hand(config_path, config, factory):
    if factory is None:
        # Preview and --help work without orca_core or a serial port.
        from orca_core import load_hand
        factory = load_hand
    # Not resolve(): the installed config.yaml is a symlink into the source tree, and calibration.yaml is
    # beside the link, not beside its target.
    path = Path(config_path).absolute()
    calibration = path.parent / "calibration.yaml"
    hand = factory(config_path=str(path), calibration_path=str(calibration))
    # init_joints() would auto-calibrate an uncalibrated hand; that must be deliberate.
    if not hand.calibrated or not hand.is_calibrated():
        raise RuntimeError(f"A complete {calibration} is required. Calibrate the hand first, or pass "
                           "--config with a config.yaml that has one beside it.")
    ok, message = hand.connect(interactive=False)
    if not ok:
        raise RuntimeError(f"Could not connect: {message}")
    print(message)
    # Enables torque at the current pose (no motion), sets the control mode and
    # current limit, and computes the wrap offsets joint readings depend on.
    hand.init_joints(force_calibrate=False, move_to_neutral=False)
    return hand, set_up_hand(hand, config)


def close_hand(hand):
    """Turn torque off and disconnect; return the errors instead of raising."""
    errors = []
    if hand is None:
        return errors
    try:
        if hand.is_connected():
            failed = hand.disable_torque()
            if failed:
                errors.append(f"Torque disable not acknowledged by motors {failed}")
    except Exception as exc:
        errors.append(f"disable torque: {exc}")
    try:
        result = hand.disconnect()
        if result is not None and not result[0]:
            errors.append(f"disconnect: {result[1]}")
    except Exception as exc:
        errors.append(f"disconnect: {exc}")
    for error in errors:
        print(f"Hardware cleanup failed: {error}", file=sys.stderr)
    return errors


def orca_core_version():
    try:
        return version("orca_core")
    except PackageNotFoundError:
        return None


def run_record(args, config, *, stop=None, factory=None, clock=time.monotonic, sleep=time.sleep):
    stop = stop or threading.Event()
    positive("rate", args.rate)
    non_negative("countdown", args.countdown)
    if args.duration is not None:
        positive("duration", args.duration)
    joint_ids = config["joint_ids"]
    started_at = datetime.now(timezone.utc)
    name = args.name or started_at.strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; pick another --name")

    metadata = {
        "kind": "orca_joint_recording",
        "hand": hand_name(args),
        "config_path": str(args.config.absolute()),
        "joint_ids": joint_ids,
        "rate_hz": args.rate,
        "units": {"time": "s", "joints": "deg"},
        "orca_core_version": orca_core_version(),
        "started_at_utc": started_at.isoformat(),
        "status": "starting",
    }
    hand = None
    samples = 0
    try:
        hand, setup = open_hand(args.config, config, factory)
        metadata.update(setup)
        failed = hand.disable_torque()
        if failed:
            raise RuntimeError(f"Torque disable not acknowledged by motors {failed}; "
                               "refusing to record against motors that still hold.")
        run_dir.mkdir(parents=True)
        metadata["status"] = "recording"
        (run_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")

        print(f"Torque is off. Recording starts in {args.countdown:g} s.")
        wait(args.countdown, stop, sleep)  # a Ctrl+C here ends the run with no samples
        stop_note = f"for {args.duration:g} s" if args.duration else "until Ctrl+C"
        print(f"Recording at {args.rate:g} Hz {stop_note} -> {run_dir / TRAJECTORY_FILE}")

        period = 1.0 / args.rate
        with (run_dir / TRAJECTORY_FILE).open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time", *joint_ids])
            start = clock()
            tick = 0
            max_ticks = math.inf if args.duration is None else round(args.duration * args.rate)
            while tick < max_ticks:
                sleep(max(0.0, start + tick * period - clock()))
                if stop.is_set():
                    print("Stopped by Ctrl+C.")
                    break
                reading = hand.get_joint_position().as_dict()
                t = clock() - start
                writer.writerow([f"{t:.4f}"] + [
                    "" if reading.get(j) is None else f"{reading[j]:.3f}" for j in joint_ids])
                stream.flush()  # keep everything recorded so far if the run dies
                samples += 1
                # Real timestamps are stored, so a slow read only skips ticks.
                tick = max(tick + 1, math.ceil((clock() - start) / period))
        metadata["status"] = "complete" if samples else "empty"
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        errors = close_hand(hand)
        if errors:
            metadata.setdefault("cleanup_errors", errors)
        metadata["sample_count"] = samples
        if run_dir.exists():
            (run_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"Recording {metadata['status']}: {samples} samples in {run_dir}")
    return run_dir


def ramp_to(hand, target, duration, stop, sleep, rate=COMMAND_RATE_HZ, start=None):
    """Move linearly from ``start`` (default: the measured pose) to ``target`` in
    ``duration`` seconds, one command per step so a stop takes effect at once.
    Returns False if stopped."""
    steps = max(1, round(duration * rate))
    if start is None:
        start = hand.get_joint_position().as_dict()
    start = {j: v if start.get(j) is None else start[j] for j, v in target.items()}
    for k in range(1, steps + 1):
        if stop.is_set():
            return False
        a = k / steps
        hand.set_joint_positions({j: start[j] * (1 - a) + v * a for j, v in target.items()})
        if k < steps:
            sleep(duration / steps)
    return not stop.is_set()


def play_frames(hand, times, frames, speed, stop, *, clock, sleep):
    """Send each frame at its recorded time; skip frames that are already late
    instead of sending a burst. Returns the number of skipped frames."""
    skipped = 0
    start = clock()
    for i, (t, frame) in enumerate(zip(times, frames)):
        deadline = start + t / speed
        sleep(max(0.0, deadline - clock()))
        if stop.is_set():
            break
        next_deadline = start + times[i + 1] / speed if i + 1 < len(times) else math.inf
        if clock() >= next_deadline:
            skipped += 1
            continue
        hand.set_joint_positions(frame)
    return skipped


def run_replay(args, plan, config, *, stop=None, factory=None, clock=time.monotonic,
               sleep=time.sleep):
    stop = stop or threading.Event()
    hand = None
    frames, times = plan["frames"], plan["times"]
    total_skipped = 0
    try:
        hand, _ = open_hand(args.config, config, factory)
        for loop in range(args.loops):
            print(f"Moving to the first frame ({args.ramp_time:g} s)...")
            if not ramp_to(hand, frames[0], args.ramp_time, stop, sleep):
                break
            print(f"Replaying {plan['frame_count']} frames "
                  f"({times[-1] / args.speed:.1f} s, loop {loop + 1}/{args.loops})")
            skipped = play_frames(hand, times, frames, args.speed, stop, clock=clock, sleep=sleep)
            total_skipped += skipped
            if skipped:
                print(f"Skipped {skipped} late frames; the bus is slower than the recording "
                      "rate. Try --speed below 1.", file=sys.stderr)
            if stop.is_set():
                break
        wait(args.hold_time, stop, sleep)
        if stop.is_set():
            print("Stopped by Ctrl+C; turning torque off.", file=sys.stderr)
    finally:
        errors = close_hand(hand)
    if errors and sys.exc_info()[0] is None:
        raise RuntimeError("Hardware cleanup failed; check the hand connection")
    return total_skipped


def average_pose(hand, samples, sleep):
    """Mean of ``samples`` readings per joint; joints that never read are left out."""
    sums, counts = {}, {}
    for i in range(samples):
        for joint, value in hand.get_joint_position().as_dict().items():
            if value is not None:
                sums[joint] = sums.get(joint, 0.0) + float(value)
                counts[joint] = counts.get(joint, 0) + 1
        if i + 1 < samples:
            sleep(0.02)
    return {j: round(sums[j] / counts[j], 3) for j in sums}


def run_keys(args, config, *, factory=None, input_fn=input, sleep=time.sleep):
    """Interactive: save the hand's current pose under the key name typed."""
    if args.samples < 1:
        raise ValueError("samples must be at least 1")
    if args.keymap.exists():
        keymap = load_keymap(args.keymap, config)
        print(f"Adding to {args.keymap} (saved keys: {', '.join(sorted(keymap['keys'])) or 'none'})")
    else:
        keymap = {"kind": "orca_keymap",
                  "hand": hand_name(args),
                  "config_path": str(args.config.absolute()),
                  "joint_ids": config["joint_ids"], "units": "deg", "keys": {}}
    hand = None
    try:
        hand, _ = open_hand(args.config, config, factory)
        failed = hand.disable_torque()
        if failed:
            raise RuntimeError(f"Torque disable not acknowledged by motors {failed}")
        print("Torque is off. Hold the hand over a key, fingertip a few mm above it, then type the\n"
              "key's name and Enter: a letter, or space / enter / delete... "
              "'list' shows the saved keys, 'del <key>' removes one, 'done' quits.")
        while True:
            try:
                name = input_fn("key> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not name:
                continue
            if name.lower() in QUIT_WORDS:
                break
            if name.lower() == "list":
                print(", ".join(sorted(keymap["keys"])) or "no keys saved yet")
                continue
            if name.lower().startswith("del "):
                key = name[4:].strip()
                if keymap["keys"].pop(key, None) is None:
                    print(f"No key {key!r}")
                else:
                    save_keymap(args.keymap, keymap)
                    print(f"Removed {key!r}")
                continue
            key = char_to_key(name) if len(name) == 1 else name.lower()
            with shielded():
                pose = average_pose(hand, args.samples, sleep)
            replaced = key in keymap["keys"]
            keymap["keys"][key] = pose
            save_keymap(args.keymap, keymap)
            wrist = pose.get("wrist")
            print(f"{'Replaced' if replaced else 'Saved'} {key!r} (wrist "
                  f"{'?' if wrist is None else f'{wrist:.1f}'} deg); {len(keymap['keys'])} keys")
    finally:
        close_hand(hand)
    print(f"Keymap: {args.keymap} ({len(keymap['keys'])} keys)")
    return keymap


def run_type(args, plan, config, *, stop=None, factory=None, sleep=time.sleep):
    stop = stop or threading.Event()
    poses, sequence, press = plan["poses"], plan["keys"], plan["press_deg"]
    hand = None
    try:
        hand, _ = open_hand(args.config, config, factory)
        print(f"Moving to {sequence[0]!r} ({args.ramp_time:g} s)...")
        if ramp_to(hand, poses[sequence[0]], args.ramp_time, stop, sleep):
            last = poses[sequence[0]]
            for i, key in enumerate(sequence):
                hover = poses[key]
                pressed = dict(hover, wrist=hover["wrist"] + press)
                print(f"{key!r} ({i + 1}/{len(sequence)})")
                if not (ramp_to(hand, hover, args.move_time, stop, sleep, start=last)
                        and ramp_to(hand, pressed, args.press_time, stop, sleep, start=hover)
                        and wait(args.dwell, stop, sleep)
                        and ramp_to(hand, hover, args.press_time, stop, sleep, start=pressed)):
                    break
                last = hover
        wait(args.hold_time, stop, sleep)
        if stop.is_set():
            print("Stopped by Ctrl+C; turning torque off.", file=sys.stderr)
    finally:
        errors = close_hand(hand)
    if errors and sys.exc_info()[0] is None:
        raise RuntimeError("Hardware cleanup failed; check the hand connection")


# --------------------------------------------------------------------------- main

def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(resolve_config_path(args))
        if args.command == "replay":
            plan = make_replay_plan(args, config)
        elif args.command == "type":
            plan = make_type_plan(args, config)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    try:
        if args.command == "record":
            with ctrl_c_stops() as stop:
                run_record(args, config, stop=stop)
            return 0
        if args.command == "keys":
            run_keys(args, config)
            return 0
        summary = {k: v for k, v in plan.items() if k not in ("frames", "times", "poses")}
        print(json.dumps(summary, indent=2))
        if plan.get("clipped_by_rom_deg"):
            print("Warning: some joints leave their ROM and will be clamped by orca_core "
                  "(degrees beyond the limit shown above).", file=sys.stderr)
        if plan.get("wrist_press_outside_rom"):
            print("Warning: tapping these keys would take the wrist outside its ROM, so orca_core "
                  "clamps it and the tap may not reach the screen (pressed wrist angle shown "
                  "above).", file=sys.stderr)
        if not args.execute:
            print("Preview only. Add --execute to connect and move the hand.")
            return 0
        with ctrl_c_stops() as stop:
            if args.command == "type":
                run_type(args, plan, config, stop=stop)
            else:
                run_replay(args, plan, config, stop=stop)
    except KeyboardInterrupt:
        print("\nForced stop: check that torque is off before touching the hand.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
