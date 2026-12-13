"""Offline record/replay tests; never open serial ports or move a physical hand."""

import csv
import importlib.util
import json
from pathlib import Path
import signal
import sys
import threading
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "orca_record_replay", ROOT / "experiments/orca/record_replay.py"
)
rr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rr)
CONFIG_PATH = rr.hands.config_path(rr.DEFAULT_HAND)
CONFIG = rr.load_config(CONFIG_PATH)
JOINTS = CONFIG["joint_ids"]
WRIST_MOTOR = abs(CONFIG["joint_to_motor_map"]["wrist"])


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.now += max(0.0, duration)


class Hand:
    calibrated = True

    def __init__(self, clock, stop_after=None):
        self.clock = clock
        self.events, self.commands = [], []
        self.connected = False
        self.reads = 0
        self.stop_after = stop_after
        self.stop = threading.Event()  # what Ctrl+C sets
        self.command_latency = 0.0
        self.config = SimpleNamespace(motor_ids=CONFIG["motor_ids"], max_current=CONFIG["max_current"],
                                      joint_to_motor_map=CONFIG["joint_to_motor_map"])
        self.servo_profiles = {}
        self.max_current = None

    def is_calibrated(self):
        return self.calibrated

    def connect(self, **kwargs):
        self.events.append("connect")
        self.connected = True
        return True, "Fake connection"

    def is_connected(self):
        return self.connected

    def init_joints(self, **kwargs):
        assert kwargs == dict(force_calibrate=False, move_to_neutral=False)
        self.events.append("init")

    def set_servo_profile(self, profiles):
        self.events.append("servo_profile")
        self.servo_profiles.update(profiles)

    def get_servo_profile(self):
        return {motor: self.servo_profiles.get(motor) for motor in self.config.motor_ids}

    def set_max_current(self, value):
        self.events.append("max_current")
        self.max_current = value

    def disable_torque(self):
        self.events.append("disable")
        return []

    def disconnect(self):
        self.events.append("disconnect")
        self.connected = False
        return True, "Disconnected"

    def get_joint_position(self):
        self.reads += 1
        if self.reads == self.stop_after:
            self.stop.set()  # Ctrl+C lands during this read; the read itself completes
        pose = {j: float(self.reads) for j in JOINTS}
        pose["wrist"] = None  # an uncalibrated joint reads as None
        return SimpleNamespace(as_dict=lambda: pose)

    def set_joint_positions(self, command, **kwargs):
        self.commands.append((dict(command), kwargs))
        self.clock.sleep(self.command_latency)


def record(tmp_path, *extra, hand=None, factory=None):
    args = rr.make_parser().parse_args([
        "record", "--output-dir", str(tmp_path), "--name", "take", "--countdown", "0", *extra])
    rr.resolve_config_path(args)
    clock = Clock()
    hand = hand or Hand(clock)
    hand.clock = clock
    run_dir = rr.run_record(args, CONFIG, stop=hand.stop, factory=factory or (lambda **kw: hand),
                            clock=clock, sleep=clock.sleep)
    return run_dir, hand


def test_record_writes_csv_with_torque_off_and_cleans_up(tmp_path):
    run_dir, hand = record(tmp_path, "--rate", "10", "--duration", "1")
    assert hand.events == ["connect", "init", "servo_profile", "max_current",
                           "disable", "disable", "disconnect"]
    with (run_dir / "trajectory.csv").open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["time", *JOINTS]
    assert len(rows) == 11  # header + 10 samples at 10 Hz for 1 s
    assert rows[1][1] == ""  # uncalibrated wrist kept as an empty cell
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["sample_count"] == 10
    assert metadata["hand"] == "baby"


def test_baby_hand_gets_its_servo_ramp_and_wrist_current(tmp_path):
    run_dir, hand = record(tmp_path, "--duration", "0.1")
    raw = rr.servo_profile.acceleration_raw(CONFIG)
    assert len(hand.servo_profiles) == len(CONFIG["motor_ids"])
    currents = dict(zip(CONFIG["motor_ids"], hand.max_current))
    assert currents.pop(WRIST_MOTOR) == CONFIG["wrist_max_current"]
    assert set(currents.values()) == {CONFIG["max_current"]}
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["servo_profile"]["servo_acceleration_raw"] == raw
    assert metadata["max_current_ma"] == {"fingers": CONFIG["max_current"],
                                          "wrist": CONFIG["wrist_max_current"]}


def test_hand_option_picks_the_config():
    args = rr.make_parser().parse_args(["record", "--hand", "v2"])
    assert rr.resolve_config_path(args) == rr.hands.default_config_path("v2")
    args = rr.make_parser().parse_args(["record", "--config", "/x/config.yaml"])
    assert rr.resolve_config_path(args) == Path("/x/config.yaml")


def test_default_config_prefers_the_installed_one(tmp_path, monkeypatch):
    installed = rr.hands.config_path("baby", configs_dir=tmp_path)
    monkeypatch.setattr(rr.hands, "installed_configs_dir", lambda: tmp_path)
    assert rr.hands.default_config_path("baby") == rr.hands.config_path("baby")  # not built: the repo's
    installed.parent.mkdir(parents=True)
    installed.symlink_to(rr.hands.config_path("baby"))
    assert rr.hands.default_config_path("baby") == installed


def test_calibration_is_looked_up_beside_the_symlink(tmp_path):
    # The installed config.yaml links into the source tree; calibration.yaml is beside the link.
    link = tmp_path / "config.yaml"
    link.symlink_to(CONFIG_PATH)
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(calibrated=False, is_calibrated=lambda: False)

    with pytest.raises(RuntimeError, match="calibration.yaml"):
        rr.open_hand(link, CONFIG, factory)
    assert seen == {"config_path": str(link), "calibration_path": str(tmp_path / "calibration.yaml")}


def test_ctrl_c_ends_recording_and_keeps_samples(tmp_path):
    run_dir, hand = record(tmp_path, hand=Hand(None, stop_after=6))
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["sample_count"] == 6 and metadata["status"] == "complete"
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_ctrl_c_during_countdown_records_nothing(tmp_path):
    hand = Hand(None)
    hand.stop.set()
    run_dir, _ = record(tmp_path, "--countdown", "3", hand=hand)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["sample_count"] == 0 and metadata["status"] == "empty"
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_ctrl_c_sets_the_flag_and_a_second_one_raises(capsys):
    with rr.ctrl_c_stops() as stop:
        signal.raise_signal(signal.SIGINT)
        assert stop.is_set()
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_record_refuses_to_overwrite(tmp_path):
    (tmp_path / "take").mkdir()
    with pytest.raises(FileExistsError):
        record(tmp_path, "--duration", "1")


def test_uncalibrated_hand_is_never_initialized(tmp_path):
    hand = Hand(None)
    hand.calibrated = False
    with pytest.raises(RuntimeError, match="calibration"):
        record(tmp_path, "--duration", "1", hand=hand)
    assert "init" not in hand.events


def write_recording(path, rows, joints=("index_mcp", "index_pip")):
    path.mkdir()
    with (path / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", *joints])
        writer.writerows(rows)
    return path


def replay_args(recording, *extra):
    args = rr.make_parser().parse_args(["replay", str(recording), *extra])
    rr.resolve_config_path(args)
    return args


def test_preview_does_not_touch_hardware(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "orca_core", None)
    rec = write_recording(tmp_path / "r", [[10.0, 0, 0], [10.5, 5, 5]])
    assert rr.main(["replay", str(rec), "--offset", "index_mcp=3"]) == 0
    out = capsys.readouterr().out
    assert "Preview only" in out
    assert '"recorded_duration_s": 0.5' in out


@pytest.mark.parametrize("options", [
    ["--speed", "0"], ["--loops", "0"], ["--offset", "thumb_pip=2"],
    ["--offset", "index_mcp"], ["--offset", "index_mcp=1", "index_mcp=2"],
])
def test_invalid_replay_options_are_rejected(tmp_path, options):
    rec = write_recording(tmp_path / "r", [[0, 0, 0], [1, 5, 5]])
    with pytest.raises(SystemExit) as exc:
        rr.main(["replay", str(rec), *options, "--execute"])
    assert exc.value.code == 2


def test_offsets_and_rom_clipping_are_reported(tmp_path):
    upper = CONFIG["joint_roms"]["index_mcp"][1]
    rec = write_recording(tmp_path / "r", [[0, upper - 1, 0], [1, upper, ""]])
    plan = rr.make_replay_plan(replay_args(rec, "--offset", "index_mcp=3"), CONFIG)
    assert plan["frames"][1] == {"index_mcp": upper + 3}  # empty cell left out
    assert plan["clipped_by_rom_deg"] == {"index_mcp": 3}


def test_replay_ramps_then_streams_at_recorded_times(tmp_path):
    rec = write_recording(tmp_path / "r", [[0, 0, 0], [0.1, 1, 1], [0.2, 2, 2]])
    args = replay_args(rec, "--execute", "--loops", "2", "--speed", "2")
    plan = rr.make_replay_plan(args, CONFIG)
    clock = Clock()
    hand = Hand(clock)
    assert rr.run_replay(args, plan, CONFIG, factory=lambda **kw: hand,
                         clock=clock, sleep=clock.sleep) == 0
    sent = [c[0]["index_mcp"] for c in hand.commands]
    assert len(sent) == 2 * (100 + 3)  # per loop: a 2 s ramp at 50 Hz, then the 3 frames
    ramp = sent[:100]
    assert ramp[0] == pytest.approx(1 - 1 / 100) and ramp[-1] == 0  # from the read pose (1) to frame 0
    assert sent[100:103] == [0, 1, 2] and sent[-3:] == [0, 1, 2]
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_ctrl_c_during_replay_stops_and_turns_torque_off(tmp_path):
    rec = write_recording(tmp_path / "r", [[i * 0.1, i, i] for i in range(50)])
    args = replay_args(rec, "--execute", "--loops", "3")
    plan = rr.make_replay_plan(args, CONFIG)
    clock = Clock()
    hand = Hand(clock)
    original = hand.set_joint_positions

    def press_ctrl_c_on_frame_10(command, **kwargs):
        original(command, **kwargs)
        if len(hand.commands) == 100 + 10:
            hand.stop.set()

    hand.set_joint_positions = press_ctrl_c_on_frame_10
    rr.run_replay(args, plan, CONFIG, stop=hand.stop, factory=lambda **kw: hand,
                  clock=clock, sleep=clock.sleep)
    assert len(hand.commands) == 110  # nothing sent after the stop, no second loop
    assert clock.now < 5  # no hold time either
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_late_frames_are_skipped_not_burst(tmp_path):
    rows = [[i * 0.01, i, i] for i in range(10)]
    rec = write_recording(tmp_path / "r", rows)
    args = replay_args(rec, "--execute", "--ramp-time", "0", "--hold-time", "0")
    plan = rr.make_replay_plan(args, CONFIG)
    clock = Clock()
    hand = Hand(clock)
    hand.command_latency = 0.025  # bus slower than the 100 Hz recording
    skipped = rr.run_replay(args, plan, CONFIG, factory=lambda **kw: hand,
                            clock=clock, sleep=clock.sleep)
    sent = [c[0]["index_mcp"] for c in hand.commands[1:]]  # after the one-step ramp
    assert skipped == 10 - len(sent) > 0
    assert sent[-1] == 9  # the final pose is always sent


def test_round_trip_with_installed_orca_core_mock(tmp_path):
    """Record and replay through orca_core's own mock hand (no serial I/O)."""
    core = pytest.importorskip("orca_core")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_PATH.read_text())
    hands = []

    def factory(**kwargs):
        hands.append(core.load_hand(**kwargs, mock=True))
        return hands[-1]

    args = rr.make_parser().parse_args([
        "record", "--config", str(config_path), "--output-dir", str(tmp_path / "data"),
        "--name", "take", "--countdown", "0", "--rate", "20", "--duration", "0.5"])
    clock = Clock()
    run_dir = rr.run_record(args, CONFIG, factory=factory, clock=clock, sleep=clock.sleep)
    assert json.loads((run_dir / "metadata.json").read_text())["sample_count"] == 10
    _, joints, frames = rr.read_recording(run_dir)
    assert joints == JOINTS and all(len(frame) == len(JOINTS) for frame in frames)

    args = replay_args(run_dir, "--config", str(config_path), "--execute",
                       "--ramp-time", "0.1", "--hold-time", "0", "--offset", "index_mcp=2")
    plan = rr.make_replay_plan(args, CONFIG)
    assert rr.run_replay(args, plan, CONFIG, factory=factory, clock=clock, sleep=clock.sleep) == 0
    assert not any(hand.is_connected() for hand in hands)
    # Mock calibration must never be written over a real hand's calibration.
    assert not (tmp_path / "calibration.yaml").exists()


# --------------------------------------------------------------------------- keys / type

def keys_args(tmp_path, *extra):
    args = rr.make_parser().parse_args(
        ["keys", "--keymap", str(tmp_path / "keymap.json"), "--samples", "2", *extra])
    rr.resolve_config_path(args)
    return args


def capture(tmp_path, answers, hand=None):
    hand = hand or Hand(Clock())
    answers = iter(answers)
    keymap = rr.run_keys(keys_args(tmp_path), CONFIG, factory=lambda **kw: hand,
                         input_fn=lambda prompt: next(answers), sleep=lambda s: None)
    return keymap, hand


def test_keys_saves_averaged_poses_and_quits(tmp_path, capsys):
    keymap, hand = capture(tmp_path, ["h", "", "Space", "list", "del space", "q", "done"])
    assert hand.events[:5] == ["connect", "init", "servo_profile", "max_current", "disable"]
    assert hand.events[-2:] == ["disable", "disconnect"]
    saved = json.loads((tmp_path / "keymap.json").read_text())
    assert sorted(saved["keys"]) == ["h", "q"]  # "q" is a key, not quit; space was deleted
    assert saved["keys"]["h"]["index_mcp"] == 1.5  # mean of reads 1 and 2
    assert "wrist" not in saved["keys"]["h"]  # never read (None) -> left out
    assert saved["joint_ids"] == JOINTS and saved["hand"] == "baby"
    assert "h, space" in capsys.readouterr().out  # list output


def test_keys_adds_to_an_existing_keymap_and_survives_ctrl_c(tmp_path):
    capture(tmp_path, ["a", "done"])

    def answers():
        yield "b"
        raise KeyboardInterrupt()

    keymap, hand = capture(tmp_path, answers())
    assert sorted(json.loads((tmp_path / "keymap.json").read_text())["keys"]) == ["a", "b"]
    assert hand.events[-2:] == ["disable", "disconnect"]


def write_keymap(tmp_path, keys):
    path = tmp_path / "keymap.json"
    path.write_text(json.dumps({"joint_ids": JOINTS, "keys": keys}))
    return path


def hover(wrist, index_mcp):
    return {"wrist": wrist, "index_mcp": index_mcp}


def type_args(keymap, text, *extra):
    args = rr.make_parser().parse_args(["type", text, "--keymap", str(keymap), *extra])
    rr.resolve_config_path(args)
    return args


def test_type_plan_maps_text_to_keys(tmp_path):
    keymap = write_keymap(tmp_path, {"h": hover(-10, 1), "i": hover(-12, 2), "space": hover(-8, 3)})
    plan = rr.make_type_plan(type_args(keymap, "Hi hi"), CONFIG)
    assert plan["keys"] == ["h", "i", "space", "h", "i"]
    assert plan["wrist_press_outside_rom"] == {}


@pytest.mark.parametrize("text, options, message", [
    ("hex", [], r"No hover pose for \['e', 'x'\]"),
    ("h", ["--press-deg", "0"], "press_deg"),
    ("h", ["--press-deg", "45"], "press_deg"),
    ("h", ["--dwell", "-1"], "dwell"),
])
def test_type_plan_rejects_bad_input(tmp_path, text, options, message):
    keymap = write_keymap(tmp_path, {"h": hover(-10, 1)})
    with pytest.raises(ValueError, match=message):
        rr.make_type_plan(type_args(keymap, text, *options), CONFIG)


def test_type_plan_refuses_a_keymap_of_other_joints(tmp_path):
    path = tmp_path / "keymap.json"
    path.write_text(json.dumps({"joint_ids": ["wrist"], "keys": {"h": hover(0, 0)}}))
    with pytest.raises(ValueError, match="other joints"):
        rr.make_type_plan(type_args(path, "h"), CONFIG)


def test_type_plan_reports_wrist_taps_outside_rom(tmp_path):
    upper = CONFIG["joint_roms"]["wrist"][1]
    keymap = write_keymap(tmp_path, {"h": hover(upper - 2, 1)})
    plan = rr.make_type_plan(type_args(keymap, "h", "--press-deg", "5"), CONFIG)
    assert plan["wrist_press_outside_rom"] == {"h": upper + 3}


def test_preview_of_type_does_not_touch_hardware(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "orca_core", None)
    keymap = write_keymap(tmp_path, {"h": hover(-10, 1)})
    assert rr.main(["type", "hh", "--keymap", str(keymap)]) == 0
    assert "Preview only" in capsys.readouterr().out


def test_type_taps_each_key_with_the_wrist_only(tmp_path):
    keymap = write_keymap(tmp_path, {"h": hover(-10, 1), "i": hover(-20, 7)})
    args = type_args(keymap, "hi", "--press-deg", "6", "--execute")
    plan = rr.make_type_plan(args, CONFIG)
    hand = Hand(Clock())
    rr.run_type(args, plan, CONFIG, factory=lambda **kw: hand, sleep=lambda s: None)
    wrist = [c[0]["wrist"] for c in hand.commands]
    index = [c[0]["index_mcp"] for c in hand.commands]
    move, tap = 30, round(0.15 * 50)  # steps at 50 Hz
    first = 100  # the 2 s ramp to "h"
    h_tap = slice(first + move, first + move + 2 * tap)
    assert max(wrist[h_tap]) == pytest.approx(-4) and set(index[h_tap]) == {1}
    i_tap = slice(first + 2 * move + 2 * tap, first + 2 * move + 4 * tap)
    assert max(wrist[i_tap]) == pytest.approx(-14) and set(index[i_tap]) == {7}
    assert len(hand.commands) == first + 2 * (move + 2 * tap)
    assert hand.commands[-1][0] == hover(-20, 7)  # lifted back to the hover pose
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_ctrl_c_while_typing_stops_and_turns_torque_off(tmp_path):
    keymap = write_keymap(tmp_path, {"h": hover(-10, 1)})
    args = type_args(keymap, "hhhhhhhh", "--execute")
    plan = rr.make_type_plan(args, CONFIG)
    hand = Hand(Clock())
    original = hand.set_joint_positions

    def press_ctrl_c(command, **kwargs):
        original(command, **kwargs)
        if len(hand.commands) == 150:
            hand.stop.set()

    hand.set_joint_positions = press_ctrl_c
    rr.run_type(args, plan, CONFIG, stop=hand.stop, factory=lambda **kw: hand, sleep=lambda s: None)
    assert len(hand.commands) == 150
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_keys_then_type_with_installed_orca_core_mock(tmp_path):
    """Save a key and type it through orca_core's own mock hand (no serial I/O)."""
    core = pytest.importorskip("orca_core")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_PATH.read_text())
    hands = []

    def factory(**kwargs):
        hands.append(core.load_hand(**kwargs, mock=True))
        return hands[-1]

    keymap_path = tmp_path / "keymap.json"
    args = rr.make_parser().parse_args(
        ["keys", "--config", str(config_path), "--keymap", str(keymap_path)])
    answers = iter(["a", "done"])
    rr.run_keys(args, CONFIG, factory=factory, input_fn=lambda prompt: next(answers),
                sleep=lambda s: None)
    assert len(json.loads(keymap_path.read_text())["keys"]["a"]) == len(JOINTS)

    args = rr.make_parser().parse_args(
        ["type", "aa", "--config", str(config_path), "--keymap", str(keymap_path), "--execute",
         "--ramp-time", "0.1", "--move-time", "0.1", "--hold-time", "0"])
    plan = rr.make_type_plan(args, CONFIG)
    rr.run_type(args, plan, CONFIG, factory=factory, sleep=lambda s: None)
    assert not any(hand.is_connected() for hand in hands)
    assert not (tmp_path / "calibration.yaml").exists()
