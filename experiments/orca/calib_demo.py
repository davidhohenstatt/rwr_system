"""Slide demo: calibrate the index finger, then show the hand's degrees of freedom, logging every motor at ~50 Hz.

What the hand does (about 2 min 30 s at --speed 1):
  setup      connect, init_joints, move to neutral; then waits for Enter so you can start the camera
  stage      thumb parked beside the palm, middle/ring/pinky turned towards the pinky (out of the index's way)
  calibrate  orca_core's own hardstop calibration, restricted to index_abd / index_mcp / index_pip
  sweep      one slow full-range sweep of index MCP, PIP and abduction (smooth trace for the graph)
  show       finger wave, fan, counting, thumb circle, wrist wave
  neutral    back to neutral, torque off

The hand has no joint encoders: its joint angle is the motor angle mapped through the calibration (linear, one
ratio per joint). So the logged "joint angle" uses the ratio this run's calibration measured, applied to the
motor angles recorded during the run.

Writes <output-dir>/<stamp>/{samples.csv, events.jsonl, meta.json} and, by default, camera.mp4: the OAK camera
on the hand mount (the one eval_policies.py uses), recorded from the moment you press Enter on the same clock as
the motor log. render_calib_demo.py turns a run into the graph video for the slide, starting at the camera video's
first frame, so both videos start together. --no-camera: no video; the sync point is then the first motion after
Enter (the stage phase starts 1 s after Enter).

    python calib_demo.py --hand baby                      # preview: plan only, no hardware
    python calib_demo.py --hand baby --mock --execute     # dry run on orca_core's in-memory mock hand
    python calib_demo.py --hand baby --execute --speed 0.6   # rehearsal, slower
    python calib_demo.py --hand baby --execute            # the take
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/hand_control/orca"))
import hands  # noqa: E402
import servo_profile  # noqa: E402

RL_INFERENCE_DIR = Path(__file__).resolve().parents[1] / "rl_inference"  # cube_eval: the evaluation's OAK camera

INDEX_JOINTS = ["index_abd", "index_mcp", "index_pip"]
FINGERS = ["index", "middle", "ring", "pinky"]
CONTROL_HZ = 30.0
ROM_MARGIN_DEG = 3.0  # every commanded pose stays this far inside the config ROM

# Thumb beside the palm (thumbs-up position): thumb_cmc negative = away from the fingers, thumb_abd near 0 = in the
# palm plane (config.yaml sign conventions). Check it once at --speed 0.6 before the take.
THUMB_PARK = {"thumb_cmc": -30.0, "thumb_abd": 10.0, "thumb_mcp": 0.0, "thumb_dip": 0.0}
# Fingers spread (positive abd = towards the thumb on this hand).
FAN = {"index_abd": 20.0, "middle_abd": 5.0, "ring_abd": -12.0, "pinky_abd": -24.0}
FIST = {"mcp": 80.0, "pip": 90.0}


def smooth(u):
    """0 -> 1 with zero slope at both ends (cosine ramp); u is clipped to [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def mix(a, b, w):
    """Pose a blended towards pose b by w (joints missing in b keep a's value)."""
    return {j: a[j] + (b.get(j, a[j]) - a[j]) * w for j in a}


class Choreography:
    """The show as functions of time. Every segment returns a full pose dict (all joints, degrees)."""

    def __init__(self, config, wrist=True):
        self.neutral = {j: float(config["neutral_position"].get(j, 0.0)) for j in config["joint_ids"]}
        self.roms = {j: tuple(config["joint_roms"][j]) for j in config["joint_ids"]}
        self.wrist = wrist
        self.open = dict(self.neutral, **THUMB_PARK)
        for f in FINGERS:
            self.open[f"{f}_mcp"] = 0.0
            self.open[f"{f}_pip"] = 0.0

    def clamp(self, pose):
        out = {}
        for j, v in pose.items():
            lo, hi = self.roms[j]
            out[j] = min(max(v, lo + ROM_MARGIN_DEG), hi - ROM_MARGIN_DEG)
        return out

    def stage(self):
        """Before calibration: thumb parked, other fingers turned to the pinky side, index at 0."""
        pose = dict(self.open)
        for f in FINGERS[1:]:
            pose[f"{f}_abd"] = self.roms[f"{f}_abd"][0]  # clamp() keeps it ROM_MARGIN_DEG inside
        pose.update({j: 0.0 for j in INDEX_JOINTS})
        return self.clamp(pose)

    def sweep_segments(self, base):
        """One full-range sweep per index joint: 0 -> upper -> lower -> 0."""
        segs = []
        for j in ["index_mcp", "index_pip", "index_abd"]:
            lo, hi = self.roms[j][0] + ROM_MARGIN_DEG, self.roms[j][1] - ROM_MARGIN_DEG
            legs = [(0.0, hi, 2.5), (hi, lo, 4.0), (lo, 0.0, 2.0)]

            def f(t, j=j, legs=legs):
                for a, b, d in legs:
                    if t <= d:
                        return dict(base, **{j: a + (b - a) * smooth(t / d)})
                    t -= d
                return dict(base, **{j: legs[-1][1]})
            segs.append((f"sweep_{j}", sum(d for _, _, d in legs), f))
        return segs

    def show_segments(self):
        o = self.open
        segs = []

        def wave(t, period=2.0):
            # travelling wave, pinky first; the thumb follows the index. Amplitude fades in and out over 1 s.
            env = smooth(t / 1.0) * smooth((10.0 - t) / 1.0)
            pose = dict(o)
            for k, f in enumerate(reversed(FINGERS)):
                w = env * 0.5 * (1 - math.cos(2 * math.pi * t / period - k * 1.1))
                pose[f"{f}_mcp"] = 60.0 * w
                pose[f"{f}_pip"] = 75.0 * w
            w = env * 0.5 * (1 - math.cos(2 * math.pi * t / period - 4 * 1.1))
            pose["thumb_mcp"] = 30.0 * w
            pose["thumb_dip"] = 40.0 * w
            return pose
        segs.append(("wave", 10.0, wave))

        def fan(t, period=2.5):
            return mix(o, FAN, 0.5 * (1 - math.cos(2 * math.pi * t / period)))
        segs.append(("fan", 5.0, fan))

        fist = dict(o, **{f"{f}_{p}": FIST[p] for f in FINGERS for p in ("mcp", "pip")})

        def count(t):
            # fist (thumb up) -> index -> middle -> ring -> pinky open one by one -> thumb out to neutral
            pose = dict(fist)
            for k, f in enumerate(FINGERS):
                w = smooth((t - 1.5 - 1.0 * k) / 0.6)
                pose[f"{f}_mcp"] = FIST["mcp"] * (1 - w)
                pose[f"{f}_pip"] = FIST["pip"] * (1 - w)
            thumb = smooth((t - 6.0) / 0.8)
            for j in THUMB_PARK:
                pose[j] = THUMB_PARK[j] + (self.neutral[j] - THUMB_PARK[j]) * thumb
            return pose
        segs.append(("count", 7.5, count))

        thumb_start = dict(o, **{j: self.neutral[j] for j in THUMB_PARK})

        def thumb_circle(t, period=3.0):
            env = smooth(t / 0.8)
            a = 2 * math.pi * t / period
            pose = dict(thumb_start)
            pose["thumb_cmc"] = self.neutral["thumb_cmc"] + env * (-10.0 + 22.0 * math.sin(a))
            pose["thumb_abd"] = self.neutral["thumb_abd"] + env * (-22.0 + 18.0 * math.cos(a))
            return pose
        segs.append(("thumb_circle", 6.0, thumb_circle))

        if self.wrist:
            bye = mix(dict(o), FAN, 0.5)

            def wrist_wave(t, period=1.6):
                env = smooth(t / 0.8) * smooth((6.4 - t) / 0.8)
                return dict(bye, wrist=-10.0 + env * 25.0 * math.sin(2 * math.pi * t / period))
            segs.append(("wrist_wave", 6.4, wrist_wave))
        return segs


class Recorder(threading.Thread):
    """Reads every motor position as fast as the bus allows (capped at rate_hz) with its phase label."""

    def __init__(self, hand, rate_hz):
        super().__init__(daemon=True)
        self.hand, self.period = hand, 1.0 / rate_hz
        self.phase = "setup"
        self.rows, self.errors = [], 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            t = time.monotonic()
            try:
                pos = np.asarray(self.hand.get_motor_pos(), dtype=float)
                self.rows.append((t, self.phase, pos))
            except Exception:  # a failed read must not kill the take
                self.errors += 1
            time.sleep(max(0.0, self.period - (time.monotonic() - t)))

    def stop(self):
        self._halt.set()
        self.join(timeout=2.0)


class CameraRecorder(threading.Thread):
    """The mount's OAK camera (cube_eval.vision.OakCamera, as in eval_policies.py) into an mp4 at a fixed frame rate.

    The device opens in the constructor (a missing camera fails before the hand moves); frames are written only
    after start_recording(). Each tick of the fixed-rate clock writes the newest frame (repeated if the camera
    skipped one), so video time = t_start + frame / fps on the motor log's clock (time.monotonic).
    """

    ROTATIONS = {0: None, 90: "ROTATE_90_CLOCKWISE", 180: "ROTATE_180", 270: "ROTATE_90_COUNTERCLOCKWISE"}

    def __init__(self, path, fps=30, camera_id="", exposure_us=5000, iso=400, rotate=0):
        super().__init__(daemon=True)
        sys.path.insert(0, str(RL_INFERENCE_DIR))
        import cv2
        from cube_eval.vision import OakCamera
        self.cv2, self.path, self.fps = cv2, str(path), float(fps)
        self.rotation = None if rotate == 0 else getattr(cv2, self.ROTATIONS[rotate])
        self.camera = OakCamera(exposure_us, iso, fps=int(fps), camera_id=camera_id)
        self.info = dict(self.camera.info, fps=self.fps, rotate=rotate)
        self.t_start, self.frames, self.new_frames, self.error = None, 0, 0, None
        self._recording, self._halt = threading.Event(), threading.Event()

    def start_recording(self):
        self._recording.set()

    def run(self):
        cv2, writer, frame, next_t = self.cv2, None, None, None
        try:
            while not self._halt.is_set():
                image = self.camera.read()
                if image is not None:
                    frame = image if self.rotation is None else cv2.rotate(image, self.rotation)
                    if writer is not None:
                        self.new_frames += 1
                if frame is None or not self._recording.is_set():
                    time.sleep(0.002)
                    continue
                now = time.monotonic()
                if writer is None:
                    h, w = frame.shape[:2]
                    for codec in ("avc1", "mp4v"):  # H.264 where this OpenCV has it
                        writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*codec), self.fps, (w, h))
                        if writer.isOpened():
                            break
                    if not writer.isOpened():
                        raise RuntimeError(f"could not open a video writer for {self.path}")
                    self.t_start = next_t = now
                while next_t <= now:
                    writer.write(frame)
                    self.frames += 1
                    next_t += 1.0 / self.fps
                time.sleep(0.002)
        except Exception as exc:  # keep the take going without video; reported at the end
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"camera: {self.error}", file=sys.stderr)
        finally:
            if writer is not None:
                writer.release()
            self.camera.close()

    def stop(self):
        self._halt.set()
        self.join(timeout=10.0)


def play(hand, segments, speed, recorder, events, t0, start_pose=None, blend=1.0, phase=None):
    """Stream segments at CONTROL_HZ; each starts with a `blend`-second cosine move from the last pose."""
    last = start_pose
    for name, duration, fn in segments:
        recorder.phase = phase or ("sweep" if name.startswith("sweep") else "show")
        events.append({"t": time.monotonic() - t0, "event": "segment", "name": name})
        print(f"  {name} ({duration / speed:.1f} s)")
        first = fn(0.0)
        if last is not None and blend > 0:
            n = max(1, int(blend / speed * CONTROL_HZ))
            for i in range(1, n + 1):
                tick = time.monotonic()
                hand.set_joint_positions(CHOREO.clamp(mix(last, first, smooth(i / n))))
                time.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.monotonic() - tick)))
        start = time.monotonic()
        while True:
            t = (time.monotonic() - start) * speed
            pose = CHOREO.clamp(fn(min(t, duration)))
            hand.set_joint_positions(pose)
            last = pose
            if t >= duration:
                break
            time.sleep(1.0 / CONTROL_HZ)
    return last


def apply_wrist_current(hand, config):
    """config.yaml's wrist_max_current on the wrist motor (init_joints writes max_current to every motor)."""
    wrist_ma = config.get("wrist_max_current")
    if wrist_ma is None:
        return
    wrist_ma = float(hands.clamp_current(int(wrist_ma), config, what="wrist_max_current"))
    wrist_motor = abs(hand.config.joint_to_motor_map["wrist"])
    hand.set_max_current([wrist_ma if m == wrist_motor else float(hand.config.max_current)
                          for m in hand.config.motor_ids])


def restore_operation(hand, config):
    """After calibration: torque on, configured mode/current/ramp (calibration leaves its motors limp)."""
    hand.enable_torque()
    hand.set_control_mode(hand.config.control_mode)
    hand.set_max_current(hand.config.max_current)
    apply_wrist_current(hand, config)
    if not getattr(hand, "_is_mock_demo", False):
        servo_profile.apply(hand, config)
    hand._compute_wrap_offsets_dict()


def mock_calibration(hand, speed, recorder, events, t0, base):
    """The mock motors have no hardstops: imitate calibration's order (flex, extend per joint) with moves."""
    segs = []
    for j in ["index_abd", "index_mcp", "index_pip"]:
        lo, hi = CHOREO.roms[j]

        def f(t, j=j, lo=lo, hi=hi):
            u = t / 3.0
            v = hi * smooth(u / 0.4) if u < 0.4 else hi + (lo - hi) * smooth((u - 0.4) / 0.4) if u < 0.8 \
                else lo * (1 - smooth((u - 0.8) / 0.2))
            return dict(base, **{j: v})
        segs.append((f"cal_{j}", 3.0, f))
    for name, d, f in segs:
        recorder.phase = "calibrate"
        events.append({"t": time.monotonic() - t0, "event": "mock_calibration_step", "name": name})
        start = time.monotonic()
        while (t := (time.monotonic() - start) * speed) < d:
            hand.set_joint_positions(f(t))
            time.sleep(1.0 / CONTROL_HZ)


def index_columns(hand, rows):
    """Joint angle (deg, through this run's calibration) and motor angle relative to joint 0 (deg) per index joint.

    The motor angle's sign follows the joint (orca_core's inverted joints count the other way), so both hands'
    graphs are lines through the origin with slope 1 / ratio.
    """
    cfg = hand.config
    out = {}
    for j in INDEX_JOINTS:
        motor = cfg.joint_to_motor_map[j]
        idx = cfg.motor_id_to_idx_dict[motor]
        m0 = hand._joint_to_motor_pos({j: 0.0})[idx]
        sign = -1.0 if cfg.joint_inversion_dict.get(j, False) else 1.0
        ratio = hand.calibration.joint_to_motor_ratios_dict[motor]  # motor rad per joint deg
        out[j] = {"motor": motor, "idx": idx, "m0": m0, "sign": sign, "ratio_deg_per_deg": math.degrees(ratio)}
    joint_rows = [hand._motor_to_joint_pos(pos) for _, _, pos in rows]
    cols = {}
    for j, info in out.items():
        cols[f"{j}_joint_deg"] = [jr[j] for jr in joint_rows]
        cols[f"{j}_motor_deg"] = [info["sign"] * math.degrees(pos[info["idx"]] - info["m0"]) for _, _, pos in rows]
    return out, cols


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hands.add_hand_argument(p, default="baby")
    p.add_argument("--config", type=Path, default=None,
                   help="This hand's config.yaml (calibration.yaml beside it). Default: the --hand config in the "
                        "source tree.")
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "logs/calib_demo")
    p.add_argument("--execute", action="store_true", help="Connect and move the hand (default: print the plan).")
    p.add_argument("--mock", action="store_true", help="orca_core's in-memory mock hand instead of the real one.")
    p.add_argument("--speed", type=float, default=1.0, help="Show/sweep speed factor (0.6 for a rehearsal).")
    p.add_argument("--rate-hz", type=float, default=50.0, help="Motor logging rate.")
    p.add_argument("--no-wrist", action="store_true", help="Leave the wrist wave out.")
    p.add_argument("--no-sweep", action="store_true", help="Skip the slow index sweep after calibration.")
    p.add_argument("--skip-calibration", action="store_true",
                   help="Use the existing calibration.yaml (no hardstop drive); the graph then fills in the sweep.")
    p.add_argument("--persist-calibration", action="store_true",
                   help="Write the new index calibration to calibration.yaml (default: in memory for this run).")
    p.add_argument("--no-wait", action="store_true", help="Do not wait for Enter before the stage phase.")
    p.add_argument("--no-camera", action="store_true", help="Do not record the mount's OAK camera.")
    p.add_argument("--camera-id", default="", help="OAK ID to use; default: the first one found.")
    p.add_argument("--camera-fps", type=int, default=30)
    p.add_argument("--exposure-us", type=int, default=5000,
                   help="Camera exposure (eval_policies.py's default); 0 = automatic.")
    p.add_argument("--iso", type=int, default=400, help="Camera sensitivity with a fixed exposure (100-1600).")
    p.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                   help="Rotate the camera image clockwise by this many degrees.")
    return p


CHOREO = None


def main(argv=None):
    global CHOREO
    args = make_parser().parse_args(argv)
    config_path = (args.config or hands.config_path(args.hand)).resolve()
    config = yaml.safe_load(config_path.read_text())
    CHOREO = Choreography(config, wrist=not args.no_wrist)
    base = CHOREO.stage()
    sweeps = [] if args.no_sweep else CHOREO.sweep_segments(base)
    show = CHOREO.show_segments()
    s = args.speed
    print(f"config: {config_path}")
    print(f"calibration: {'skipped (existing calibration.yaml)' if args.skip_calibration else 'index joints, hardstops'}"
          f"{', persisted' if args.persist_calibration else ', in memory only'}")
    for name, d, _ in sweeps + show:
        print(f"  {name:16s} {d / s:5.1f} s")
    print(f"sweep + show: {sum(d for _, d, _ in sweeps + show) / s:.0f} s plus ~1 s blends, plus calibration "
          f"(~60-90 s for three joints)")
    if not args.execute:
        print("Preview only. Add --execute to connect and move the hand (with --mock for the in-memory hand).")
        return None

    from orca_core import load_hand
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / (stamp + ("_mock" if args.mock else ""))
    run_dir.mkdir(parents=True, exist_ok=False)
    # The mock synthesises a calibration that matches its simulated motors; a real calibration.yaml would not.
    hand = load_hand(config_path=str(config_path), mock=args.mock,
                     calibration_path=str(run_dir / "mock_calibration.yaml") if args.mock else None)
    hand._is_mock_demo = args.mock
    if not args.mock and (not hand.calibrated or not hand.is_calibrated()):
        run_dir.rmdir()
        raise RuntimeError("A complete calibration.yaml beside config.yaml is required (run the full calibration "
                           "first); this demo recalibrates only the index.")
    events, meta = [], {"config_path": str(config_path), "hand": args.hand, "mock": args.mock, "speed": s,
                        "started_at_utc": stamp, "status": "starting", "args": {k: str(v) for k, v in
                                                                                 vars(args).items()}}
    recorder = Recorder(hand, args.rate_hz)
    camera = None
    t0 = time.monotonic()
    try:
        if not args.no_camera:
            camera = CameraRecorder(run_dir / "camera.mp4", args.camera_fps, args.camera_id, args.exposure_us,
                                    args.iso, args.rotate)
            camera.start()
            print(f"camera: {camera.info['camera']} {camera.info['camera_id']} (USB {camera.info['usb']})")
        ok, message = hand.connect(interactive=False)
        if not ok:
            raise RuntimeError(f"Could not connect: {message}")
        print(message)
        hand.init_joints(force_calibrate=False, move_to_neutral=True)
        restore_operation(hand, config)
        recorder.start()
        if not args.no_wait:
            input("\nHand at neutral. Press Enter to start" + (" (the camera records from now)" if camera else
                  "; start your camera first (the first motion 1 s later is the sync point)") + " ...")
        if camera is not None:
            camera.start_recording()
        time.sleep(1.0)
        events.append({"t": time.monotonic() - t0, "event": "sync"})
        recorder.phase = "stage"
        print("stage")
        last = play(hand, [("stage", 1.5, lambda t: base)], s, recorder, events, t0,
                    start_pose=CHOREO.clamp(dict(CHOREO.neutral)), blend=2.0, phase="stage")

        if not args.skip_calibration:
            recorder.phase = "calibrate"
            events.append({"t": time.monotonic() - t0, "event": "calibration_start"})
            print("calibrate (index joints)")
            if args.mock:
                mock_calibration(hand, s, recorder, events, t0, base)
            else:
                def progress(ev):
                    events.append({"t": time.monotonic() - t0, **{k: v for k, v in ev.items()
                                                                   if isinstance(v, (str, int, float, bool))}})
                hand.calibrate(joints=INDEX_JOINTS, progress_callback=progress,
                               persist=args.persist_calibration, blocking=True)
                if not hand.is_calibrated():
                    raise RuntimeError("index calibration did not complete; see events.jsonl")
            restore_operation(hand, config)
            events.append({"t": time.monotonic() - t0, "event": "calibration_done"})
            last = base
            hand.set_joint_positions(base)
            time.sleep(0.5)

        print("sweep + show")
        last = play(hand, sweeps, s, recorder, events, t0, start_pose=last)
        last = play(hand, show, s, recorder, events, t0, start_pose=last)
        recorder.phase = "neutral"
        events.append({"t": time.monotonic() - t0, "event": "neutral"})
        play(hand, [("neutral", 1.0, lambda t: CHOREO.clamp(dict(CHOREO.neutral)))], s, recorder, events, t0,
             start_pose=last, blend=2.0, phase="neutral")
        time.sleep(0.5)
        meta["status"] = "complete"
    except BaseException as exc:
        meta.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        recorder.stop()
        if camera is not None:
            camera.stop()
            meta["camera"] = dict(camera.info, file="camera.mp4", frames=camera.frames,
                                  camera_frames=camera.new_frames, error=camera.error,
                                  t_start=None if camera.t_start is None else camera.t_start - t0)
            if camera.t_start is not None:
                seconds = camera.frames / camera.fps
                print(f"camera: {seconds:.1f} s, {camera.new_frames / max(seconds, 1e-9):.1f} new frames/s "
                      f"from the camera -> {run_dir / 'camera.mp4'}")
        try:
            info, cols = index_columns(hand, recorder.rows) if recorder.rows else ({}, {})
        except Exception as exc:  # keep the raw log even if the conversion fails
            info, cols = {}, {}
            meta["conversion_error"] = f"{type(exc).__name__}: {exc}"
        for op in (hand.disable_torque, hand.disconnect):
            try:
                if hand.is_connected() or op is hand.disconnect:
                    op()
            except Exception as exc:
                print(f"cleanup ({op.__name__}) failed: {exc}", file=sys.stderr)
        write_run(run_dir, hand, recorder, events, meta, info, cols, t0)
    return run_dir


def write_run(run_dir, hand, recorder, events, meta, info, cols, t0):
    motor_ids = list(hand.config.motor_ids)
    with open(run_dir / "samples.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "phase"] + list(cols) + [f"motor_{m}_rad" for m in motor_ids])
        for i, (t, phase, pos) in enumerate(recorder.rows):
            w.writerow([f"{t - t0:.4f}", phase] + [f"{cols[c][i]:.3f}" if cols[c][i] is not None else ""
                                                    for c in cols] + [f"{p:.5f}" for p in pos])
    with open(run_dir / "events.jsonl", "w") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")
    meta.update(
        samples=len(recorder.rows), read_errors=recorder.errors,
        sync_t=next((e["t"] for e in events if e["event"] == "sync"), None),
        index=info,
        joint_roms={j: list(hand.config.joint_roms_dict[j]) for j in INDEX_JOINTS},
        calibration_index={str(v["motor"]): {"limits_rad": list(hand.calibration.motor_limits_dict[v["motor"]]),
                                             "ratio_motor_deg_per_joint_deg": v["ratio_deg_per_deg"]}
                           for v in info.values()},
    )
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"{meta['status']}: {len(recorder.rows)} samples ({recorder.errors} read errors) in {run_dir}")
    for j, v in info.items():
        print(f"  {j}: {v['ratio_deg_per_deg']:.3f} motor deg per joint deg")


if __name__ == "__main__":
    main()
