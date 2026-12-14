"""One stand (hand + camera) of the competition, in a process of its own.

The process has its own ROS domain (ROS_DOMAIN_ID, set before rclpy starts), so the two hand controllers can both
publish /right/hand/... without seeing each other. It starts its hand controller (hand_control_node.py, or the mock
node) with the servo ramp and current limit the selected model wants, restarting it when they change, and runs the
policy with demo.py's Hand class (policy loop in a thread of its own, 20 Hz) and demo.py's Run class (turn counter,
the run's files). The camera process (competition/camera.py) sends it the cube detections.

    cmd_q     in:  dict(cmd=prepare|start|pause|resume|estop|end|park|torque_off|restart_controller|shutdown, ...)
    out_q     out: ("status", name, dict) about 10 times a second, ("log", name, level, text)
    det_q     in:  the camera process's events
    cam_q     out: the camera process's control (cube edge, video path, mock cube)
"""

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RL = HERE.parent
REPO = RL.parents[1]
HAND_NODE = REPO / "src/hand_control/hand_control_node.py"
MOCK_HAND_NODE = RL / "cube_eval/mock_hand_node.py"
STATUS_HZ = 10.0
STALE_JOINTS_S = 2.0
CONTROLLER_TIMEOUT_S = 90.0


class EStop(Exception):
    pass


class Shutdown(Exception):
    pass


def repo_path(value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else REPO / path


def run(name, scfg, common, cmd_q, out_q, det_q, cam_q, mock, parent_pid):
    """The process's target."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the app shuts the station down (torque off first)
    os.environ["ROS_DOMAIN_ID"] = str(int(scfg["ros_domain_id"]))
    sys.path.insert(0, str(RL))
    sys.path.insert(0, str(REPO / "src/hand_control/orca"))
    station = None
    try:
        station = Station(name, scfg, common, cmd_q, out_q, det_q, cam_q, mock, parent_pid)
        station.main()
    except Exception as e:
        out_q.put(("log", name, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        out_q.put(("status", name, dict(name=name, state="error", message=f"{type(e).__name__}: {e}")))
    finally:
        if station is not None:
            station.shutdown()


class Station:
    def __init__(self, name, scfg, common, cmd_q, out_q, det_q, cam_q, mock, parent_pid):
        import torch

        import demo
        import hands
        from cube_eval.thermal import ThermalModel
        from cube_spin_policy import CUBE_POSE_TIMEOUT_S, geometry, hand_T_camera

        self.name, self.scfg, self.common = name, scfg, common
        self.cmd_q, self.out_q, self.det_q, self.cam_q = cmd_q, out_q, det_q, cam_q
        self.mock_hand, self.mock_camera = bool(mock.get("hand")), bool(mock.get("camera"))
        self.mock = self.mock_hand  # the hand controller is the mock node
        self.parent_pid = parent_pid
        self.demo = demo
        self.hand_name = scfg["hand"]
        demo.HAND = self.hand_name  # demo.Hand's cube filter uses the training hand's frame
        demo.HAND_CONFIG, demo.HAND_CFG_NAME = hands.config_path(self.hand_name), hands.cfg_name(self.hand_name)
        self.geometry = geometry(self.hand_name)
        torch.set_num_threads(int(common.get("torch_threads", 1)))

        config = yaml.safe_load(hands.config_path(self.hand_name).read_text())
        self.joint_ids = list(config["joint_ids"])
        roms = config["joint_roms"]
        low, high = roms["wrist"]
        wrist = scfg.get("start_wrist_deg")
        wrist = float(wrist) if wrist is not None else high - 2.0
        self.start_pose = np.array([float(config["neutral_position"][j]) for j in self.joint_ids])
        self.start_pose[self.joint_ids.index("wrist")] = wrist
        self.config_defaults = dict(servo_acc=config.get("servo_acceleration_raw"), max_current=config.get("max_current"),
                                    wrist_max_current=config.get("wrist_max_current"))

        self.out = repo_path(common.get("out", "logs/competition"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_dir = self.out / "node_logs" / name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.temp_limit = float(common.get("temp_limit_c", 65.0))
        self.start_temp = float(common.get("start_temp_c", 45.0))
        self.thermal = ThermalModel(self.joint_ids, self.temp_limit, float(common.get("temp_margin_c", 2.0)),
                                    self.out / f"thermal_history_{name}.json")

        # the camera in the hand: for the cube pose (policies with it) and the axis of the turns (x, y)
        self.hand_T_camera, self.calibration_note = None, "none"
        if scfg.get("alignment"):  # align_camera.py's .yaml: its calibration and hand_to_tag win
            apath = repo_path(scfg["alignment"])
            if apath.exists():
                al = yaml.safe_load(apath.read_text()) or {}
                if al.get("hand") not in (None, self.hand_name):
                    self.log(f"alignment {apath.name} was made for the {al.get('hand')} hand, not {self.hand_name}",
                             "warn")
                scfg = dict(scfg, calibration=al.get("calibration", scfg.get("calibration")),
                            hand_to_tag=al.get("hand_to_tag", scfg.get("hand_to_tag")))
                self.scfg = scfg
            else:
                self.log(f"alignment {apath} not found: using calibration and hand_to_tag", "warn")
        if self.mock_camera:  # the drawn cube: a camera looking down at the palm
            from cube_eval.vision import MockCamera
            obs_T_camera = np.diag([1.0, -1.0, -1.0, 1.0])
            obs_T_camera[:3, 3] = np.array(self.geometry.goal_pos) - obs_T_camera[:3, :3] @ MockCamera.HOME
            self.hand_T_camera = np.linalg.inv(self.geometry.obs_t_hand) @ obs_T_camera
            self.calibration_note = "mock"
        elif scfg.get("calibration"):
            path = repo_path(scfg["calibration"])
            if path.exists() and scfg.get("hand_to_tag") is not None:
                self.hand_T_camera = hand_T_camera(np.load(path), [float(v) for v in scfg["hand_to_tag"]])
                self.calibration_note = str(path)
            else:
                self.calibration_note = f"missing: {path}"

        self.pending = deque()
        self.state, self.message, self.warnings = "starting", "starting", []
        self.controller = None            # subprocess
        self.controller_log = None
        self.controller_settings = None   # (servo_acc, max_current) it was started with
        self.camera_info, self.camera_error = {}, None
        self.det_times = deque(maxlen=90)
        self.last_det = None
        self.policy = self.spec = self.run = None
        self.t0 = None
        self.result = None
        self.round = None
        self.segment_temps = None
        self.last_status = 0.0
        self.last_overlay, self.overlay_on = 0.0, False

        import rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.rclpy = rclpy
        self.hand = demo.Hand(self.joint_ids, CUBE_POSE_TIMEOUT_S)

    # ------------------------------------------------------------------------------------------------ messages
    def log(self, text, level="info"):
        self.out_q.put(("log", self.name, level, text))

    def set_state(self, state, message=None):
        if state != self.state or (message and message != self.message):
            self.log(f"[{state}] {message or ''}".rstrip(), dict(error="error", stopped="error", cooling="warn")
                     .get(state, "info"))
        self.state = state
        if message is not None:
            self.message = message
        self.publish(force=True)

    def publish(self, force=False):
        now = time.time()
        if not force and now - self.last_status < 1.0 / STATUS_HZ:
            return
        self.last_status = now
        try:
            self.out_q.put(("status", self.name, self.status(now)))
        except Exception as e:  # never let the status break the loop
            self.log(f"status: {type(e).__name__}: {e}", "warn")

    def status(self, now):
        h = self.hand
        temps = h.temperatures()
        with h.lock:
            q = None if h.q is None else h.q.copy()
            cmd = h.last_command if h.policy_on else None
            voltage = None if h.voltage is None else h.voltage.copy()
        track = float(np.degrees(np.nanmean(np.abs(cmd - q)))) if q is not None and cmd is not None and len(q) == len(cmd) \
            else None
        dets = [t for t in self.det_times if now - t <= 2.0]
        cube = None
        state = h.cube_state(now) if self.hand_T_camera is not None else None
        if state is not None:
            pos, _, age = state
            cube = dict(offset_mm=[round(float(v), 1) for v in (pos - np.array(self.geometry.goal_pos)) * 1000.0],
                        age_s=round(float(age), 2))
        run = None
        if self.run is not None:
            r = self.run
            elapsed = r.elapsed() if r.started else 0.0
            run = dict(elapsed=round(elapsed, 2), duration=self.spec["duration"],
                       turns=round(float(r.sign * r.counter.turns), 2) if r.started else 0.0,
                       speed=round(float(r.sign * r.counter.speed(elapsed, 5.0)), 2) if r.started else 0.0,
                       heat_pauses=r.heat_pauses, pauses=r.pauses, stops=r.stops)
            if r.goals is not None:
                error = r.goals.error
                run.update(goals=len(h.goal_log), goal_error_deg=None if error is None else round(float(np.degrees(error)), 1),
                           holding=bool(getattr(h, "holding", False)), hold_s=getattr(h, "goal_hold_s", 0.0))
        ctl = self.controller_settings
        return dict(
            name=self.name, state=self.state, message=self.message, warnings=list(self.warnings), time=now,
            temps=None if temps is None else [None if not np.isfinite(t) else float(t) for t in temps],
            joint_names=self.joint_ids, temp_limit=self.temp_limit, start_temp=self.start_temp,
            temp_max=None if temps is None or not np.any(np.isfinite(temps)) else float(np.nanmax(temps)),
            hottest=None if temps is None or not np.any(np.isfinite(temps)) else self.joint_ids[int(np.nanargmax(temps))],
            voltage=None if voltage is None or not np.any(np.isfinite(voltage)) else float(np.nanmin(voltage)),
            loop=h.loop_stats(), track_err_deg=track, torque=h.torque_on,
            joints_ok=h.joints_age() < 1.0,
            controller=dict(running=self.controller is not None and self.controller.poll() is None,
                            servo_acc=None if ctl is None else ctl[0], max_current=None if ctl is None else ctl[1],
                            config=self.config_defaults, port=self.scfg.get("port") or "config.yaml's",
                            mock=self.mock_hand),
            camera=dict(ok=bool(self.camera_info) and self.camera_error is None, error=self.camera_error,
                        info={k: v for k, v in self.camera_info.items() if k != "K"}, det_hz=len(dets) / 2.0,
                        det_age=None if self.last_det is None else round(now - self.last_det, 2)),
            calibration=self.calibration_note, cube=cube,
            spec=None if self.spec is None else {k: v for k, v in self.spec.items() if k != "training"},
            policy=None if self.policy is None else dict(obs=self.policy.obs_dim, cube_pose=self.policy.use_cube_pose),
            run=run, result=self.result, round=self.round, t0=self.t0)

    # ------------------------------------------------------------------------------------------------ the loop
    def tick(self, sleep=0.02, interruptible=True):
        """Events in, status out. With interruptible, an E-stop or a shutdown command raises here (also inside a
        move to the start pose)."""
        from scipy.spatial.transform import Rotation
        while True:
            try:
                event = self.det_q.get_nowait()
            except queue.Empty:
                break
            kind = event[0]
            if kind == "det":
                _, stamp, position, quat, pixel = event
                position, rotation = np.array(position), Rotation.from_quat(quat)
                self.det_times.append(stamp)
                self.last_det = stamp
                if self.hand_T_camera is not None:
                    T = np.eye(4)
                    T[:3, :3], T[:3, 3] = rotation.as_matrix(), position
                    self.hand.cube_detection(stamp, self.hand_T_camera @ T)
                if self.run is not None:
                    self.run.detection(stamp, position, rotation, pixel)
            elif kind == "ready":
                self.camera_info, self.camera_error = event[1], None
                i = event[1]
                self.log(f"camera {i.get('camera')} {i.get('camera_id')} (USB {i.get('usb')}), detector on "
                         f"{i.get('detector_device')}")
                if any(s in str(i.get("usb")) for s in ("HIGH", "FULL", "LOW")) and not self.mock_camera:
                    self.log("the camera is on a slow USB connection (USB 2): fewer cube poses per second", "warn")
            elif kind == "error":
                self.camera_error = event[1].splitlines()[0]
                self.log(event[1], "error")
            elif kind == "warn":
                self.log(event[1], "warn")
        while True:
            try:
                command = self.cmd_q.get_nowait()
            except queue.Empty:
                break
            if command.get("cmd") == "shutdown":
                raise Shutdown
            if command.get("cmd") == "estop" and interruptible:
                self.pending.clear()
                raise EStop
            self.pending.append(command)
        if os.getppid() != self.parent_pid:
            self.log("the app is gone: shutting down", "error")
            raise Shutdown
        for t, interval, joints_ms in self.hand.take_stalls():
            if self.run is not None:
                self.run.stalls.append((round(t, 2), round(interval), round(joints_ms)))
            self.log(f"{t:5.1f} s: policy step {interval:.0f} ms after the one before (should be 50); joint positions "
                     f"{joints_ms:.0f} ms old", "warn")
        self.publish()
        self.goal_overlay()
        if sleep:
            time.sleep(sleep)

    def goal_overlay(self):
        """Goal task: the goal orientation in the camera frame (the video draws it on the cube), the angle to it and
        whether the hand holds at a reached goal; about 10 times a second."""
        now = time.time()
        if now - self.last_overlay < 0.1:
            return
        self.last_overlay = now
        goals = self.run.goals if self.run is not None else None
        if goals is None or self.hand_T_camera is None or goals.quat is None:
            if self.overlay_on:
                self.camera(goal_R=None)
                self.overlay_on = False
            return
        from scipy.spatial.transform import Rotation
        w, x, y, z = (float(v) for v in goals.quat)
        obs_R_goal = Rotation.from_quat([x, y, z, w]).as_matrix()
        obs_T_camera = self.geometry.obs_t_hand @ self.hand_T_camera
        camera_R_goal = obs_T_camera[:3, :3].T @ obs_R_goal
        self.camera(goal_R=camera_R_goal.tolist(),
                    goal_err=None if goals.error is None else float(np.degrees(goals.error)),
                    goal_tol=float(np.degrees(goals.tolerance)), holding=bool(getattr(self.hand, "holding", False)))
        self.overlay_on = True

    def main(self):
        self.log(f"{self.scfg.get('label', self.name)}: ROS domain {os.environ['ROS_DOMAIN_ID']}, hand {self.hand_name}"
                 f", calibration {self.calibration_note}" + (" (MOCK hand)" if self.mock_hand else "")
                 + (" (MOCK camera)" if self.mock_camera else ""))
        try:
            try:
                if self.needs_port():
                    self.set_state("idle", "Choose this hand's USB: Settings, Devices")
                else:
                    ctl = self.scfg.get("controller") or {}
                    self.ensure_controller(ctl.get("servo_acc"), ctl.get("max_current"))
                    self.park()
                    self.set_state("idle", "Ready to prepare a model")
            except EStop:
                self.estop()
            except RuntimeError as e:
                self.set_state("error", str(e))
            while True:
                try:
                    self.tick()
                    while self.pending:
                        self.handle(self.pending.popleft())
                    self.supervise()
                except EStop:
                    self.estop()
                except RuntimeError as e:
                    self.log(f"{e}", "error")
                    self.fail_run(str(e))
        except Shutdown:
            return

    def handle(self, command):
        cmd = command.get("cmd")
        if cmd == "prepare":
            self.prepare(command["spec"])
        elif cmd == "start":
            self.arm(command)
        elif cmd == "pause":
            self.pause()
        elif cmd == "resume":
            self.resume(command["t0"])
        elif cmd == "end":
            self.end_run(command.get("outcome", "stopped"))
        elif cmd == "park":
            if self.state in ("running", "armed"):
                self.log("park: not while a run runs (pause it first)", "warn")
            else:
                self.park()
                self.set_state(self.state if self.state not in ("error",) else "idle")
        elif cmd == "torque_off":
            self.hand.stop_policy()
            self.hand.set_torque(False)
            self.log("torque off")
        elif cmd == "set_port":
            self.set_port(command.get("port") or "")
        elif cmd == "restart_controller":
            if self.state in ("running", "armed"):
                self.log("restart: not while a run runs", "warn")
                return
            settings = self.controller_settings or (None, None)
            self.stop_controller()
            self.ensure_controller(*settings)
            self.park()
            self.set_state("ready" if self.policy is not None else "idle")
        else:
            self.log(f"unknown command {cmd!r}", "warn")

    # ------------------------------------------------------------------------------------------------ controller
    def needs_port(self):
        """Two real hands: a station without its USB chosen must not start a controller ('auto' could find the other
        hand)."""
        return not self.mock_hand and bool(self.scfg.get("require_port")) and not self.scfg.get("port")

    def set_port(self, port):
        """The page chose this hand's USB: the controller restarts on it (THE HAND MOVES to its start pose)."""
        if self.state in ("running", "armed", "paused", "cooling", "finishing") or (self.state == "stopped" and
                                                                                    self.run is not None):
            self.log("hand USB: not during a run", "warn")
            return
        settings = self.controller_settings
        if settings is None:
            ctl = self.scfg.get("controller") or {}
            settings = (ctl.get("servo_acc"), ctl.get("max_current"))
        self.stop_controller()
        self.scfg = dict(self.scfg, port=port)
        self.policy, self.spec = None, None  # prepare again on the new hand
        if not port:
            self.set_state("idle", "Choose this hand's USB: Settings, Devices")
            return
        self.ensure_controller(*settings)
        self.park()
        self.set_state("idle", "Ready to prepare a model")

    def ensure_controller(self, servo_acc, max_current):
        wanted = (None if servo_acc is None else int(servo_acc), None if max_current is None else int(max_current))
        running = self.controller is not None and self.controller.poll() is None
        if running and self.controller_settings == wanted and self.hand.joints_age() < STALE_JOINTS_S:
            return
        if running:
            self.log(f"servo settings change {self.controller_settings} -> {wanted}: restarting the hand controller")
            self.stop_controller()
        self.start_controller(*wanted)

    def start_controller(self, servo_acc, max_current):
        if self.needs_port():
            raise RuntimeError("Choose this hand's USB first: Settings, Devices")
        acc = "config.yaml's" if servo_acc is None else servo_acc
        cur = "config.yaml's" if max_current is None else f"{max_current} mA"
        self.set_state("starting", f"Starting the hand controller (servo acc {acc}, max current {cur}): "
                                   "THE HAND MOVES to its neutral pose")
        if self.mock:
            cmd = [sys.executable, str(MOCK_HAND_NODE), "0.1"]
        else:
            params = self.log_dir / "hand_params.yaml"
            params.write_text(yaml.safe_dump({"/**": {"ros__parameters": {
                "hand_controller/hand_name": "orca_v2", "hand_controller/hand_chirality": "right",
                "hand_controller/hand_cfg_name": self.demo.HAND_CFG_NAME, "hand_controller/calibrate": False,
                "hand_controller/compliant_test_mode": False, "hand_controller/torque_off_on_exit": True,
                "hand_controller/servo_acceleration_raw": -1 if servo_acc is None else int(servo_acc),
                "hand_controller/max_current_ma": -1 if max_current is None else int(max_current),
                "hand_controller/port": str(self.scfg.get("port") or "")}}}))
            cmd = [sys.executable, str(HAND_NODE), "--ros-args", "-r", "__ns:=/right", "--params-file", str(params)]
        if self.controller_log is None:
            self.controller_log = open(self.log_dir / "hand_controller.log", "a")
        self.controller_log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} ROS_DOMAIN_ID="
                                  f"{os.environ['ROS_DOMAIN_ID']} {' '.join(cmd)}\n")
        self.controller_log.flush()
        env = dict(os.environ)
        env.pop("ORCA_HAND_PORT", None)  # the station's own port only (the params), never one from the app's shell
        self.controller = subprocess.Popen(cmd, stdout=self.controller_log, stderr=subprocess.STDOUT,
                                           start_new_session=True, env=env)
        self.controller_settings = (servo_acc, max_current)
        self.hand.torque_on = None
        self.wait("joint positions from the hand controller", lambda: self.hand.joints_age() < 1.0,
                  CONTROLLER_TIMEOUT_S)
        self.wait("motor temperatures", lambda: self.hand.temperatures() is not None, 20.0)
        temps = self.hand.temperatures()
        self.log(f"hand controller up: motors mean {np.nanmean(temps):.1f} C, hottest {np.nanmax(temps):.1f} C", "ok")

    def wait(self, what, check, timeout):
        t0 = time.time()
        while not check():
            if self.controller is not None and self.controller.poll() is not None:
                tail = self.log_tail()
                self.controller = None
                raise RuntimeError(f"the hand controller stopped ({what}): {tail}")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"no {what} after {timeout:.0f} s (see {self.log_dir / 'hand_controller.log'})")
            self.tick()

    def log_tail(self, lines=3):
        try:
            text = (self.log_dir / "hand_controller.log").read_text(errors="replace").strip().splitlines()
            return " | ".join(text[-lines:])
        except OSError:
            return "no log"

    def stop_controller(self):
        self.hand.stop_policy()
        p = self.controller
        if p is None:
            return
        try:
            if p.poll() is None and self.hand.joints_age() < STALE_JOINTS_S:
                self.hand.set_torque(False, timeout=2.0)
        except Exception as e:
            self.log(f"could not switch the torque off before stopping the controller: {e}", "warn")
        if p.poll() is None:
            for sig, patience in ((signal.SIGINT, 8), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
                try:
                    os.killpg(p.pid, sig)
                    p.wait(timeout=patience)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    break
        self.controller = None
        self.controller_settings = None
        # the old controller's last messages must not count as a live hand
        with self.hand.lock:
            self.hand.q_time, self.hand.temps_time = 0.0, 0.0

    def check_controller(self):
        if self.controller is None or self.controller.poll() is not None:
            raise RuntimeError(f"the hand controller stopped: {self.log_tail()}")
        if self.hand.joints_age() > STALE_JOINTS_S:
            raise RuntimeError("the hand controller sends no joint positions")

    # ------------------------------------------------------------------------------------------------ the hand
    def park(self):
        """To the start pose, then torque off: the cube can lie in the open palm and the motors cool."""
        self.check_controller()
        self.hand.stop_policy()
        self.hand.move_to(self.start_pose, tick=lambda sleep=0.0: self.tick(sleep=sleep))
        self.hand.set_torque(False)

    def estop(self):
        """Torque off where the hand is, at once."""
        self.hand.stop_policy()
        try:
            self.hand.set_torque(False, timeout=2.0)
        except Exception as e:
            self.log(f"COULD NOT SWITCH THE TORQUE OFF ({e}): SWITCH THE HAND'S POWER OFF", "error")
        if self.run is not None and self.run.started:
            self.close_stretch()
            self.run.stops += 1
            self.camera(record_on=False, running=False)
            self.set_state("stopped", "E-STOP: torque off. Continue or end the run.")
        else:
            self.t0 = None
            self.set_state("stopped" if self.run is not None else ("ready" if self.policy is not None else "idle"),
                           "E-STOP: torque off")

    def camera(self, **update):
        try:
            self.cam_q.put_nowait(update)
        except queue.Full:
            pass

    # ------------------------------------------------------------------------------------------------ a run
    def prepare(self, spec):
        """Load the model, bring the controller to its settings, park the hand. spec: see app.run_spec()."""
        from cube_spin_policy import CubeSpinPolicy
        if self.state in ("running", "armed", "paused", "cooling") or (self.state == "stopped" and self.run is not None):
            self.log("prepare: end the current run first", "warn")
            return
        if self.needs_port():
            self.set_state("idle", "Choose this hand's USB first: Settings, Devices")
            return
        self.hand.stop_policy()
        self.run, self.result, self.t0 = None, None, None
        self.policy, self.spec, self.warnings = None, None, []
        self.set_state("preparing", f"Loading {spec['model_name']}")
        path = repo_path(spec["model"])
        if not path.exists():
            self.set_state("error", f"no policy file {path}")
            return
        goals_task = spec.get("task") == "goals"
        try:
            extra = dict(goal_tolerance=np.radians(float(spec["goal_tolerance_deg"])), goal_mode=spec["goal_mode"]) \
                if goals_task else {}
            policy = CubeSpinPolicy(path, self.joint_ids, goal_ang_vel=float(spec["speed"]), use_cube_pose=None,
                                    action_alpha=float(spec["action_alpha"]), axis=spec["axis"], hand=self.hand_name,
                                    **extra)
        except Exception as e:
            self.set_state("error", f"cannot load {path.name}: {e}")
            return
        if policy.goals is not None and not goals_task:
            self.set_state("error", f"{spec['model_name']} is a goal-orientation policy: choose the orientation "
                                    "competition")
            return
        if goals_task and policy.goals is None:
            self.set_state("error", f"{spec['model_name']} is a spin policy, not a goal-orientation policy")
            return
        if policy.goals is not None:
            policy.goals.hold = float(spec.get("goal_hold_s") or 0.0) > 0  # a reached goal stays during the hold
        if policy.use_cube_pose and self.hand_T_camera is None:
            self.set_state("error", f"{spec['model_name']} needs the cube pose: no camera calibration "
                                    f"({self.calibration_note})")
            return
        if policy.use_cube_pose and self.camera_error:
            self.set_state("error", f"{spec['model_name']} needs the cube pose, but the camera does not work: "
                                    f"{self.camera_error}")
            return
        warnings = list(spec.get("warnings") or [])
        if spec["axis"] != "z" and self.hand_T_camera is None:
            warnings.append(f"no calibration: turns about {spec['axis']} cannot be counted")
        self.demo.warm_up(policy)
        self.ensure_controller(spec.get("servo_acc"), spec.get("max_current"))
        self.camera(cube_edge=float(spec["cube_edge"]))
        self.set_state("preparing", "Moving to the start pose")
        self.park()
        self.policy, self.spec, self.warnings = policy, spec, warnings
        task = (f"{spec['goal_mode']} goal orientations within {spec['goal_tolerance_deg']:g} deg, holding "
                f"{spec['goal_hold_s']:g} s at each" if goals_task else f"{spec['speed']:+.2f} rad/s about {spec['axis']}")
        self.log(f"prepared {spec['model_name']}: {policy.obs_dim} observations "
                 f"({'with' if policy.use_cube_pose else 'without'} the cube pose), {task}, "
                 f"alpha {spec['action_alpha']:g}, cube {spec['cube_edge'] * 1000:.1f} mm", "ok")
        for w in warnings:
            self.log(f"warning: {w}", "warn")
        self.set_state("ready", "Cube in the palm, then Start")

    def arm(self, command):
        """A new run, starting at wall time command['t0'] (both stations get the same t0)."""
        from cube_spin_policy import axis_in_camera
        if self.state not in ("ready", "finished") or self.policy is None:
            self.log(f"start: not prepared (state {self.state})", "warn")
            return
        if command.get("duration"):
            self.spec["duration"] = float(command["duration"])
        spec = self.spec
        self.round = command.get("round")
        run_dir = Path(command["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        axis = spec["axis"]
        if axis == "z" or self.hand_T_camera is None:
            up = (0.0, 0.0, -1.0)  # about the camera's viewing axis, as the evaluation counts z turns
        else:
            up = axis_in_camera(self.hand_T_camera, axis)
        self.run = self.demo.Run(f"round {self.round}", axis, float(spec["speed"]), run_dir, self.policy, up,
                                 bool(self.common.get("symmetric_cube", True)))
        with self.hand.lock:
            self.hand.goal_log, self.hand.skipped = [], 0
            self.hand.joint_log, self.hand.step_log, self.hand.stalls = [], [], []
        self.result = None
        self.t0 = float(command["t0"])
        self.set_state("armed", "Countdown")

    def resume(self, t0):
        if self.run is None or not self.run.started or self.state not in ("paused", "cooling", "stopped"):
            self.log(f"continue: nothing to continue (state {self.state})", "warn")
            return
        temps = self.hand.temperatures()
        remaining = self.spec["duration"] - self.run.elapsed()
        if temps is not None and not self.thermal.ready(temps, remaining):
            hot = int(np.nanargmax(temps))
            self.log(f"continue: still too warm ({self.joint_ids[hot]} {temps[hot]:.0f} C for {remaining:.0f} s more)",
                     "warn")
            self.set_state(self.state, f"Too warm to continue: {self.joint_ids[hot]} {temps[hot]:.0f} C")
            return
        self.t0 = float(t0)
        self.set_state("armed", "Countdown")

    def go(self):
        """t0 reached: the policy takes over (torque on at the present pose)."""
        run, spec = self.run, self.spec
        self.check_controller()
        temps = self.hand.temperatures()
        if not run.started:
            run.begin(temps)
        self.segment_temps = temps
        self.hand.start_policy(self.policy, run.elapsed, spec["duration"],
                               goal_hold_s=float(spec.get("goal_hold_s") or 0.0) if self.policy.goals is not None else 0.0,
                               on_hold=run.set_hold)
        run.resume()
        self.t0 = None
        mock_spin = spec["speed"] or 1.0  # the drawn cube (--mock-camera) turns also in the goal task
        if self.common.get("record_video", True):
            self.camera(record=str(run.run_dir / "video.mp4"), record_on=True, running=True, goal=mock_spin)
        else:
            self.camera(running=True, goal=mock_spin)
        self.set_state("running", "Running")

    def close_stretch(self):
        """The policy stopped: the stretch's time and temperatures."""
        run = self.run
        self.hand.stop_policy()
        if run.active:
            run.pause()
            run.segments.append((run.elapsed() - run.segment_start_elapsed, self.segment_temps,
                                 self.hand.temperatures()))
        run.collect(self.hand)

    def pause(self):
        if self.state == "armed" and self.run is not None and not self.run.started:
            self.t0 = None  # the countdown of a new run: back to ready
            self.run = None
            self.set_state("ready", "Start cancelled")
            return
        if self.state not in ("running", "armed"):
            return
        self.t0 = None
        self.close_stretch()
        self.run.pauses += 1
        self.camera(record_on=False, running=False, want_cube=True)
        self.set_state("paused", "Paused: moving to the start pose")
        self.park()
        self.set_state("paused", "Paused (hand parked, torque off). Continue or end the run.")

    def supervise(self):
        """While armed or running: the countdown, the run's end, heat, the controller."""
        if self.state == "armed" and self.t0 is not None and time.time() >= self.t0:
            self.go()
            return
        if self.state != "running":
            return
        run = self.run
        if run.elapsed() >= self.spec["duration"] or (self.hand._thread is not None and not self.hand._thread.is_alive()
                                                      and run.elapsed() >= self.spec["duration"] - 0.2):
            self.finish("completed")
            return
        self.check_controller()
        run.log_health(self.hand, "running")
        temps = self.hand.temperatures()
        if temps is not None and self.thermal.over_limit(temps) is not None:
            hot = self.thermal.over_limit(temps)
            self.close_stretch()
            self.hand.set_torque(False)
            run.heat_pauses += 1
            self.camera(record_on=False, running=False)
            self.set_state("cooling", f"TOO HOT: {self.joint_ids[hot]} {temps[hot]:.0f} C (limit "
                                      f"{self.temp_limit:.0f} C). Torque off; continue when cooler.")

    def end_run(self, outcome="stopped"):
        if self.run is None:
            return
        if not self.run.started:
            self.run, self.t0 = None, None
            self.set_state("ready" if self.policy is not None else "idle", "Start cancelled")
            return
        self.finish(outcome)

    def fail_run(self, why):
        if self.run is not None and self.run.started and self.run.outcome == "":
            try:
                self.finish(f"error: {why}")
            except Exception as e:
                self.log(f"could not finish the run: {e}", "error")
        self.set_state("error", why)

    def finish(self, outcome):
        run, spec = self.run, self.spec
        self.close_stretch()
        run.outcome = outcome
        end_temps = self.hand.temperatures()
        self.camera(running=False, want_cube=True, goal_R=None)
        self.overlay_on = False
        self.set_state("finishing", "Run over: parking the hand, writing the files")
        try:
            if self.controller is not None and self.controller.poll() is None and self.hand.joints_age() < STALE_JOINTS_S:
                self.park()
        except EStop:
            raise
        except Exception as e:
            self.log(f"could not park the hand: {e}", "warn")
        self.camera(record=None)
        t_end = time.time() + 1.0
        while time.time() < t_end:  # the camera process closes the video
            self.tick(interruptible=False)
        if outcome == "completed":
            self.thermal.learn(run.segments)
        a = argparse.Namespace(camera=bool(self.camera_info) and self.camera_error is None,
                               kind="goals" if run.goals is not None else
                               "axes" if spec["axis"] != "z" else ("extero" if self.policy.use_cube_pose else "proprio"),
                               policy=repo_path(spec["model"]), servo_acc=spec.get("servo_acc"),
                               max_current=spec.get("max_current"), action_alpha=float(spec["action_alpha"]))
        meta = dict(competition=dict(station=self.name, round=self.round, mode=spec.get("mode"), spec=spec,
                                     hand=self.hand_name, mock=dict(hand=self.mock_hand, camera=self.mock_camera),
                                     port=self.scfg.get("port"),
                                     calibration=self.calibration_note,
                                     hand_T_camera=None if self.hand_T_camera is None else
                                     np.round(self.hand_T_camera, 5).tolist()),
                    camera_info=self.camera_info, controller_settings=self.controller_settings)
        row = None
        try:
            row = run.write(a, self.joint_ids, end_temps, list(self.hand.goal_log), self.hand.skipped, meta)
            self.demo.append_row(self.out / "results.csv", dict(row, station=self.name, round=self.round))
        except Exception as e:
            self.log(f"could not write the run's files: {type(e).__name__}: {e}", "error")
        turns = float(run.sign * run.counter.turns)
        active = float(run.accumulated)
        goals = len(self.hand.goal_log) if run.goals is not None else None
        self.result = dict(round=self.round, outcome=outcome, turns=round(turns, 2) if a.camera else None,
                           active_s=round(active, 1),
                           mean_speed=round(turns * 2 * np.pi / active, 3) if a.camera and active > 0 else None,
                           heat_pauses=run.heat_pauses, pauses=run.pauses, stops=run.stops,
                           temp_peak=None if row is None else row.get("temp_peak_c"), run_dir=str(run.run_dir),
                           model=spec["model_name"], goals=goals,
                           s_per_goal=round(active / goals, 1) if goals else None)
        score = f"{goals} goal{'' if goals == 1 else 's'}" if goals is not None else (f"{turns:+.2f} turns" if a.camera else
                                                            "no camera: no turn count")
        self.log(f"RESULT round {self.round}: {outcome}, {score} in {active:.1f} s",
                 "ok" if outcome == "completed" else "warn")
        self.run = None
        self.set_state("finished", "Finished. Start again, or prepare another model.")

    # ------------------------------------------------------------------------------------------------ the end
    def shutdown(self):
        try:
            self.hand.stop_policy()
            if self.hand.joints_age() < STALE_JOINTS_S:
                self.hand.set_torque(False, timeout=2.0)
                self.log("torque off")
        except Exception as e:
            self.log(f"could not switch the torque off ({e}): SWITCH THE HAND'S POWER OFF if it holds a pose", "error")
        try:
            self.camera(record=None, quit=True)
        except Exception:
            pass
        try:
            self.stop_controller()
        except Exception as e:
            self.log(f"stopping the controller: {e}", "warn")
        try:
            self.hand.close()
            self.rclpy.try_shutdown()
        except Exception:
            pass
        self.publish(force=True)
