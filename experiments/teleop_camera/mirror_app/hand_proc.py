"""One hand of the mirror app, in a process of its own.

The process has its own ROS domain (ROS_DOMAIN_ID, set before rclpy starts), so the two hand controllers can both use
/right/hand/... without seeing each other (as in the competition app). It starts the hand controller
(hand_control_node.py, or the mock node), retargets the camera's 22 MANO points to this hand (the same Retargeter /
AngleRetargeter, contact_depth_fix and One Euro filter as retargeter_node.py) and, while it follows, sends the result
to the hand: ramped in from the measured pose, speed-limited per joint, and held while the camera loses the hand.

    cmd_q   in:  dict(cmd=follow|stop|park|estop|torque_on|restart_controller|set|reload_mapping|shutdown, ...)
    out_q   out: ("status", name, dict) about 10 times a second, ("log", name, level, text)
    shared  the camera's latest points: [sequence number, time.time() of the frame, 66 values (22 x 3, m)]
"""

import contextlib
import io
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HAND_NODE = REPO / "src/hand_control/hand_control_node.py"
MOCK_HAND_NODE = REPO / "experiments/rl_inference/cube_eval/mock_hand_node.py"
CFG_DIR = REPO / "experiments/cfgs/retargeter"
CONFIGS_DIR = REPO / "src/hand_control/orca/configs"
HAND_CFG = {"v2": "orcahand_v2", "baby": "orcahand_baby"}
LOOP_HZ = 100.0           # retargeter_node runs at 200 Hz; the fingertip optimisation takes one step per call
STATUS_HZ = 20.0          # also the rate of the 3D view's poses
STALE_JOINTS_S = 2.0
CONTROLLER_TIMEOUT_S = 90.0


def repo_path(value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else REPO / path


def use_this_repo():
    """Import faive_system from this checkout (the environment's .pth points at ros_ws/src/rwr_system, which may be on
    another branch)."""
    import types
    pkg = sys.modules.get("faive_system")
    if pkg is not None and str(REPO) in list(getattr(pkg, "__path__", [])):
        return
    pkg = types.ModuleType("faive_system")
    pkg.__path__ = [str(REPO)]
    sys.modules["faive_system"] = pkg


def pythonpath_dir():
    """A folder with faive_system -> this checkout, for the hand controller's PYTHONPATH (same reason)."""
    d = Path.home() / ".cache/rwr_mirror_app/pythonpath"
    d.mkdir(parents=True, exist_ok=True)
    link = d / "faive_system"
    if not (link.is_symlink() and Path(os.readlink(link)) == REPO):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(REPO)
    return d


def run(name, hcfg, common, cmd_q, out_q, shared, mock):
    """The process's target."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the app shuts the hand down (torque off first)
    os.environ["ROS_DOMAIN_ID"] = str(int(hcfg["ros_domain_id"]))
    import warnings
    warnings.filterwarnings("ignore")  # pytorch_kinematics' tracer warnings, torch.cross's deprecation
    use_this_repo()
    worker = None
    try:
        worker = HandWorker(name, hcfg, common, cmd_q, out_q, shared, mock)
        worker.main()
    except HandWorker.Shutdown:
        pass
    except Exception as e:
        out_q.put(("log", name, "error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        out_q.put(("status", name, dict(name=name, state="error", message=f"{type(e).__name__}: {e}")))
    finally:
        if worker is not None:
            worker.shutdown()


class HandIO:
    """The hand controller's topics and torque service (one ROS executor thread)."""

    def __init__(self):
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from std_msgs.msg import Float32MultiArray
        from std_srvs.srv import SetBool

        self._msg, self._SetBool = Float32MultiArray, SetBool
        self.lock = threading.Lock()
        self.q, self.q_time = None, 0.0
        self.temps, self.temps_time = None, 0.0
        self.torque_on = None
        self.node = Node("mirror_app_hand")
        self.node.create_subscription(Float32MultiArray, "/right/hand/joint_position_from_motor", self._position, 20)
        self.node.create_subscription(Float32MultiArray, "/right/hand/motor_temperature", self._temperature, 20)
        self.pub = self.node.create_publisher(Float32MultiArray, "/right/hand/policy_output", 10)
        self.torque_client = self.node.create_client(SetBool, "/right/hand/set_torque_enabled")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True, name="ros").start()

    def _position(self, msg):
        with self.lock:
            self.q, self.q_time = np.array(msg.data, dtype=np.float64), time.time()

    def _temperature(self, msg):
        with self.lock:
            self.temps, self.temps_time = np.array(msg.data, dtype=np.float64), time.time()

    def joints_age(self):
        return time.time() - self.q_time if self.q_time else float("inf")

    def measured(self):
        """Measured joint angles (rad, joint order) or None."""
        with self.lock:
            return None if self.q is None else self.q.copy()

    def temperatures(self, max_age=5.0):
        with self.lock:
            if self.temps is None or time.time() - self.temps_time > max_age:
                return None
            return self.temps.copy()

    def publish(self, q_rad):
        self.pub.publish(self._msg(data=[float(v) for v in q_rad]))

    def set_torque(self, enabled, timeout=5.0):
        if enabled:  # the measured pose as the goal first, so the hand does not jump to an old goal
            q = self.measured()
            if q is not None and np.all(np.isfinite(q)):
                for _ in range(3):
                    self.publish(q)
                    time.sleep(0.05)
        if not self.torque_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("no torque service: is the hand controller running?")
        future = self.torque_client.call_async(self._SetBool.Request(data=bool(enabled)))
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > timeout:
                raise RuntimeError("the hand controller did not answer the torque request")
            time.sleep(0.02)
        if not future.result().success:
            raise RuntimeError(f"could not switch the torque: {future.result().message}")
        self.torque_on = bool(enabled)

    def close(self):
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()


class HandWorker:
    def __init__(self, name, hcfg, common, cmd_q, out_q, shared, mock):
        import torch
        torch.set_num_threads(1)

        self.name, self.hcfg, self.common = name, hcfg, common
        self.cmd_q, self.out_q, self.shared = cmd_q, out_q, shared
        self.mock = bool(mock)
        self.hand = hcfg["hand"]
        self.cfg_name = HAND_CFG[self.hand]
        config = yaml.safe_load((CONFIGS_DIR / self.cfg_name / "right/config.yaml").read_text())
        self.joint_ids = list(config["joint_ids"])
        roms = config["joint_roms"]
        self.rom_low = np.array([float(roms[j][0]) for j in self.joint_ids])
        self.rom_high = np.array([float(roms[j][1]) for j in self.joint_ids])
        self.neutral = np.array([float(config["neutral_position"][j]) for j in self.joint_ids])
        self.wrist_i = self.joint_ids.index("wrist")

        self.state, self.message = "starting", "starting"
        self.controller = self.controller_log = None
        self.log_dir = repo_path(common.get("out", "logs/mirror_app")) / "node_logs" / name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # settings the page can change
        self.mode = hcfg.get("mode", "angles")
        self.min_cutoff = float(hcfg.get("one_euro_min_cutoff", 1.0))
        self.beta = float(hcfg.get("one_euro_beta", 0.01))
        self.max_speed = float(hcfg.get("max_speed_deg_s", 360.0))
        # the wrist is held (the camera does not measure it): "start" = the evaluations' start angle (demo.py,
        # competition app: flexed, 2 deg before the wrist's upper limit), a number in deg, or null = the retargeter's
        wrist = hcfg.get("wrist_deg", "start")
        self.wrist_start = float(self.rom_high[self.wrist_i]) - 2.0
        self.wrist_deg = None if wrist is None else (self.wrist_start if str(wrist) == "start" else float(wrist))
        self.ramp_s = float(common.get("ramp_s", 1.0))
        self.hold_s = float(common.get("lost_hold_s", 0.4))
        self.temp_limit = float(common.get("temp_limit_c", 65.0))

        self.following = False
        self.ramp = None              # (t0, start pose deg) while ramping in
        self.cmd_deg = None           # last command sent (deg, joint order)
        self.target_deg = None        # filtered retargeter output (deg, joint order), before wrist, ramp, speed limit
        self.raw_deg = None
        self.seq = -1.0
        self.frame_t = 0.0
        self.loop_times, self.solve_ms = [], []
        self.pinch = None
        self.last_status = 0.0

        self.build_solvers()

        import rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.rclpy = rclpy
        self.io = HandIO()

    # ------------------------------------------------------------------------------------------------ messages
    def log(self, text, level="info"):
        self.out_q.put(("log", self.name, level, text))

    def set_state(self, state, message=None):
        if state != self.state or (message and message != self.message):
            self.log(f"[{state}] {message or ''}".rstrip(),
                     dict(error="error", stopped="warn", hot="error").get(state, "info"))
        self.state = state
        if message is not None:
            self.message = message
        self.publish_status(force=True)

    def publish_status(self, force=False):
        now = time.time()
        if not force and now - self.last_status < 1.0 / STATUS_HZ:
            return
        self.last_status = now
        try:
            self.out_q.put(("status", self.name, self.status(now)))
        except Exception as e:
            self.log(f"status: {type(e).__name__}: {e}", "warn")

    def status(self, now):
        q = self.io.measured() if hasattr(self, "io") else None
        temps = self.io.temperatures() if hasattr(self, "io") else None
        lt = np.array(self.loop_times[-50:])
        hz = float(1.0 / np.mean(np.diff(lt))) if len(lt) > 2 else None
        r = lambda a: None if a is None else [round(float(v), 1) for v in a]  # noqa: E731
        command = self.cmd_deg if self.following else self.preview()
        return dict(
            name=self.name, hand=self.hand, state=self.state, message=self.message, following=self.following,
            torque=self.io.torque_on if hasattr(self, "io") else None,
            mode=self.mode, modes=sorted(self.solvers), min_cutoff=self.min_cutoff, beta=self.beta,
            max_speed=self.max_speed, wrist_deg=self.wrist_deg,
            mapping=self.mapping_note, adjustments=self.adjustments_note,
            joints=self.joint_ids, low=r(self.rom_low), high=r(self.rom_high),
            # the bars: what is sent while following, else what would be (the camera's pose, live)
            command=r(command), target=r(self.target_deg),
            measured=None if q is None else r(np.degrees(q)),
            temp_max=None if temps is None else round(float(np.nanmax(temps)), 1),
            temp_mean=None if temps is None else round(float(np.nanmean(temps)), 1),
            tracking=bool(now - self.frame_t < self.hold_s), frame_age=round(now - self.frame_t, 2) if self.frame_t else None,
            loop_hz=None if hz is None else round(hz, 1),
            solve_ms=round(float(np.mean(self.solve_ms[-50:])), 2) if self.solve_ms else None,
            pinch=self.pinch, temp_limit=self.temp_limit, mock=self.mock,
            poses=self.poses(command, None if q is None else np.degrees(q)))

    def poses(self, command_deg, measured_deg):
        """The 3D view: link transforms of the commanded and the measured pose (joint order in, deg)."""
        if not hasattr(self, "kin"):
            return None
        rows, which = [], []
        for key, q in (("command", command_deg), ("measured", measured_deg)):
            if q is not None and len(q) == len(self.joint_ids) and np.all(np.isfinite(q)):
                qt = np.zeros(len(self.r.tendon_names))
                qt[self.perm] = q
                rows.append(qt)
                which.append(key)
        if not rows:
            return None
        try:
            T = self.kin.poses(np.array(rows))
        except Exception as e:
            self.log(f"3D view: {type(e).__name__}: {e}", "warn")
            return None
        return {key: {link: m[i] for link, m in T.items()} for i, key in enumerate(which)}

    # ------------------------------------------------------------------------------------------------ retargeting
    def build_solvers(self):
        import xacro
        from faive_system.src.retargeter.angle_retargeter import AngleRetargeter
        from faive_system.src.retargeter.one_euro import OneEuroFilter
        from faive_system.src.retargeter.retargeter import Retargeter

        model = REPO / "src/viz/models" / self.cfg_name
        urdf = xacro.process_file(str(model / f"{self.cfg_name}.urdf.xacro"), mappings={"hand_chirality": "right"}).toxml()
        adj = self.hcfg.get("adjustments")
        if adj:
            adj = repo_path(adj)
        else:  # the camera-fitted adjustments when there are some, else the glove's
            adj = CFG_DIR / f"mano_adjustment_{self.cfg_name}_webcam.yaml"
            if not adj.exists():
                adj = CFG_DIR / f"mano_adjustment_{self.cfg_name}.yaml"
        self.adjustments_note = adj.name
        self.log(f"building the retargeter ({self.cfg_name}, adjustments {adj.name})")
        with contextlib.redirect_stdout(io.StringIO()):
            self.r = Retargeter(device="cpu", urdf_string=urdf, hand_scheme=str(model / f"scheme_{self.cfg_name}.yaml"),
                                mano_adjustments=str(adj), retargeter_cfg=str(CFG_DIR / f"retargeter_cfgs_{self.cfg_name}.yaml"))
        self.solvers = {"fingertips": self.r}
        self.mapping_path = repo_path(self.hcfg.get("angle_mapping") or CFG_DIR / f"angle_mapping_{self.cfg_name}_webcam.yaml")
        self.mapping_note = "missing"
        if self.mapping_path.exists():
            self.log(f"building the angle retargeter ({self.mapping_path.name}; its pinch tables take a few seconds)")
            with contextlib.redirect_stdout(io.StringIO()):
                self.solvers["angles"] = AngleRetargeter(self.r, str(self.mapping_path))
            self.mapping_note = self.mapping_path.name
        elif self.mode == "angles":
            self.log(f"{self.mapping_path} not found: fingertip mode", "warn")
            self.mode = "fingertips"
        names = list(self.r.tendon_names)
        missing = [j for j in self.joint_ids if j not in names]
        if missing:
            raise RuntimeError(f"the retargeter has no joints {missing}")
        self.perm = np.array([names.index(j) for j in self.joint_ids])
        from viz_model import Kinematics, visuals
        self.kin = Kinematics(self.r, [v["link"] for v in visuals(urdf)])
        self.one_euro = OneEuroFilter(self.min_cutoff, self.beta, 1.0)
        self.log(f"retargeter ready ({', '.join(sorted(self.solvers))}; mode {self.mode})", "ok")

    def reload_mapping(self):
        if "angles" not in self.solvers:
            if not self.mapping_path.exists():
                raise RuntimeError(f"{self.mapping_path} not found")
            from faive_system.src.retargeter.angle_retargeter import AngleRetargeter
            with contextlib.redirect_stdout(io.StringIO()):
                self.solvers["angles"] = AngleRetargeter(self.r, str(self.mapping_path))
        else:
            self.solvers["angles"].set_mapping(yaml.safe_load(self.mapping_path.read_text()) or {})
        self.mapping_note = self.mapping_path.name
        self.log(f"reloaded {self.mapping_path.name}", "ok")

    def latest_points(self):
        with self.shared.get_lock():
            seq, t = self.shared[0], self.shared[1]
            if seq == self.seq:
                return None
            pts = np.array(self.shared[2:], dtype=np.float64).reshape(22, 3)
        self.seq, self.frame_t = seq, t
        return pts

    def retarget_step(self, now):
        pts = self.latest_points()
        if pts is not None:
            self.points = pts
        if getattr(self, "points", None) is None or now - self.frame_t > self.hold_s:
            return
        t0 = time.perf_counter()
        solver = self.solvers[self.mode]
        with contextlib.redirect_stdout(io.StringIO()):
            q, dbg = solver.retarget(self.points, {})
        self.solve_ms.append((time.perf_counter() - t0) * 1000.0)
        del self.solve_ms[:-200]
        p = (dbg or {}).get("pinch")
        self.pinch = None if not p or p[0] is None or p[1] <= 0 else [str(p[0]), round(float(p[1]), 2)]
        q = np.asarray(q, dtype=float)[self.perm]
        self.raw_deg = q
        self.one_euro.min_cutoff, self.one_euro.beta = self.min_cutoff, self.beta
        self.target_deg = self.one_euro(q, now)

    # ------------------------------------------------------------------------------------------------ commanding
    def preview(self):
        if self.target_deg is None:
            return self.cmd_deg
        d = self.target_deg.copy()
        if self.wrist_deg is not None:
            d[self.wrist_i] = self.wrist_deg
        return np.clip(d, self.rom_low, self.rom_high)

    def desired(self, now):
        """This tick's command (deg, joint order) while following, or None."""
        if self.target_deg is None:
            return None
        d = self.target_deg.copy()
        if self.wrist_deg is not None:
            d[self.wrist_i] = self.wrist_deg
        d = np.clip(d, self.rom_low, self.rom_high)
        if self.ramp is not None:
            t0, start = self.ramp
            a = min(1.0, (now - t0) / max(self.ramp_s, 1e-3))
            d = start + a * (d - start)
            if a >= 1.0:
                self.ramp = None
        return d

    def command_step(self, now, dt):
        if not self.following:
            return
        if now - self.frame_t > self.hold_s and self.cmd_deg is not None:
            return  # the camera lost the hand: hold the last command
        d = self.desired(now)
        if d is None:
            return
        if self.cmd_deg is None:
            self.cmd_deg = d
        else:
            step = self.max_speed * dt
            self.cmd_deg = self.cmd_deg + np.clip(d - self.cmd_deg, -step, step)
        self.io.publish(np.radians(self.cmd_deg))

    def follow(self):
        self.check_controller()
        if self.state in ("hot",):
            raise RuntimeError("the motors are too hot: let them cool")
        if self.io.torque_on is not True:
            self.io.set_torque(True)
        q = self.io.measured()
        start = np.degrees(q) if q is not None and np.all(np.isfinite(q)) else (self.cmd_deg if self.cmd_deg is not None
                                                                                 else self.neutral.copy())
        self.cmd_deg = start.copy()
        self.ramp = (time.time(), start.copy())
        self.following = True
        self.set_state("following", "Following the camera")

    def stop_following(self, message="Holding the last pose"):
        self.following = False
        self.ramp = None
        if self.state == "following":
            self.set_state("holding" if self.io.torque_on else "idle", message)

    def move_to(self, pose_deg, seconds=2.0):
        """Torque on and a ramp from the measured pose to pose_deg (deg, joint order)."""
        self.io.set_torque(True)
        target = np.asarray(pose_deg, dtype=float)
        q = self.io.measured()
        start = np.degrees(q) if q is not None and np.all(np.isfinite(q)) else target
        steps = max(1, int(seconds * 50))
        for i in range(1, steps + 1):
            self.cmd_deg = start + (target - start) * i / steps
            self.io.publish(np.radians(self.cmd_deg))
            time.sleep(0.02)
            self.publish_status()
        time.sleep(0.3)

    def park(self):
        """To the neutral pose with the wrist as held (the evaluations' start pose by default), then torque off."""
        self.check_controller()
        self.stop_following()
        pose = self.neutral.copy()
        if self.wrist_deg is not None:
            pose[self.wrist_i] = self.wrist_deg
        self.set_state("parking", "Moving to the neutral pose")
        self.move_to(pose)
        self.io.set_torque(False)
        self.set_state("idle", "Parked, torque off")

    def estop(self, why="E-STOP: torque off"):
        self.following = False
        self.ramp = None
        try:
            self.io.set_torque(False, timeout=2.0)
        except Exception as e:
            self.log(f"COULD NOT SWITCH THE TORQUE OFF ({e}): SWITCH THE HAND'S POWER OFF", "error")
        self.set_state("stopped", why)

    # ------------------------------------------------------------------------------------------------ controller
    def start_controller(self):
        self.set_state("starting", "Starting the hand controller: THE HAND MOVES to its neutral pose")
        ctrl = self.hcfg.get("controller") or {}
        if self.mock:
            cmd = [sys.executable, str(MOCK_HAND_NODE), "0.02"]
        else:
            params = self.log_dir / "hand_params.yaml"
            acc, cur = ctrl.get("servo_acc"), ctrl.get("max_current")
            params.write_text(yaml.safe_dump({"/**": {"ros__parameters": {
                "hand_controller/hand_name": "orca_v2", "hand_controller/hand_chirality": "right",
                "hand_controller/hand_cfg_name": self.cfg_name, "hand_controller/calibrate": False,
                "hand_controller/compliant_test_mode": False, "hand_controller/torque_off_on_exit": True,
                "hand_controller/servo_acceleration_raw": -1 if acc is None else int(acc),
                "hand_controller/max_current_ma": -1 if cur is None else int(cur),
                "hand_controller/port": str(self.hcfg.get("port") or "")}}}))
            cmd = [sys.executable, str(HAND_NODE), "--ros-args", "-r", "__ns:=/right", "--params-file", str(params)]
        if self.controller_log is None:
            self.controller_log = open(self.log_dir / "hand_controller.log", "a")
        self.controller_log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} ROS_DOMAIN_ID="
                                  f"{os.environ['ROS_DOMAIN_ID']} {' '.join(cmd)}\n")
        self.controller_log.flush()
        env = dict(os.environ)
        env.pop("ORCA_HAND_PORT", None)  # this hand's own port only (the params), never one from the app's shell
        env["PYTHONPATH"] = os.pathsep.join([str(pythonpath_dir())] + [p for p in [env.get("PYTHONPATH")] if p])
        self.controller = subprocess.Popen(cmd, stdout=self.controller_log, stderr=subprocess.STDOUT,
                                           start_new_session=True, env=env)
        self.io.torque_on = None
        t0 = time.time()
        while self.io.joints_age() > 1.0:
            if self.controller.poll() is not None:
                tail = self.log_tail()
                self.controller = None
                raise RuntimeError(f"the hand controller stopped: {tail}")
            if time.time() - t0 > CONTROLLER_TIMEOUT_S:
                raise RuntimeError(f"no joint positions after {CONTROLLER_TIMEOUT_S:.0f} s "
                                   f"(see {self.log_dir / 'hand_controller.log'})")
            self.handle_commands(only_shutdown=True)
            time.sleep(0.05)
            self.publish_status()
        self.io.torque_on = True  # the controller starts with the torque on, holding the neutral pose
        q = self.io.measured()
        self.cmd_deg = np.degrees(q) if q is not None else None
        if self.wrist_deg is not None and self.cmd_deg is not None:  # the wrist to where it is held, at once
            pose = self.cmd_deg.copy()
            pose[self.wrist_i] = self.wrist_deg
            self.move_to(pose)
        temps = self.io.temperatures()
        note = "" if temps is None else f": motors mean {np.nanmean(temps):.1f} C, hottest {np.nanmax(temps):.1f} C"
        self.log(f"hand controller up{note}", "ok")
        self.set_state("holding", "Ready: press Follow")

    def log_tail(self, lines=3):
        try:
            text = (self.log_dir / "hand_controller.log").read_text(errors="replace").strip().splitlines()
            return " | ".join(text[-lines:])
        except OSError:
            return "no log"

    def stop_controller(self):
        self.following = False
        p = self.controller
        if p is None:
            return
        try:
            if p.poll() is None and self.io.joints_age() < STALE_JOINTS_S:
                self.io.set_torque(False, timeout=2.0)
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
        with self.io.lock:
            self.io.q_time, self.io.temps_time = 0.0, 0.0

    def check_controller(self):
        if self.controller is None or self.controller.poll() is not None:
            raise RuntimeError(f"the hand controller is not running: {self.log_tail()}")
        if self.io.joints_age() > STALE_JOINTS_S:
            raise RuntimeError("the hand controller sends no joint positions")

    # ------------------------------------------------------------------------------------------------ main loop
    class Shutdown(BaseException):  # not caught by the "except Exception" around commands
        pass

    def handle_commands(self, only_shutdown=False):
        while True:
            try:
                c = self.cmd_q.get_nowait()
            except queue.Empty:
                return
            if c.get("cmd") == "shutdown":
                raise HandWorker.Shutdown()
            if only_shutdown:
                if c.get("cmd") == "estop":
                    self.estop()
                continue
            try:
                self.handle(c)
            except Exception as e:
                self.log(f"{c.get('cmd')}: {type(e).__name__}: {e}", "error")
                self.publish_status(force=True)

    def handle(self, c):
        cmd = c.get("cmd")
        if cmd == "follow":
            if not self.following:
                self.follow()
        elif cmd == "stop":
            self.stop_following()
        elif cmd == "park":
            self.park()
        elif cmd == "estop":
            self.estop()
        elif cmd == "restart_controller":
            self.stop_following()
            self.stop_controller()
            try:
                self.start_controller()
            except HandWorker.Shutdown:
                raise
            except Exception as e:
                self.stop_controller()
                self.set_state("error", f"{type(e).__name__}: {e}")
        elif cmd == "reload_mapping":
            self.reload_mapping()
        elif cmd == "set":
            if "mode" in c:
                if c["mode"] not in self.solvers:
                    raise ValueError(f"mode {c['mode']} is not available ({', '.join(self.solvers)})")
                if c["mode"] != self.mode:
                    self.mode = c["mode"]
                    if self.mode == "fingertips":
                        self.r.clean()
                    self.one_euro.reset()
                    if self.following:  # ramp into the other mode's pose
                        self.ramp = (time.time(), self.cmd_deg.copy())
                    self.log(f"mode {self.mode}")
            for key, attr in (("min_cutoff", "min_cutoff"), ("beta", "beta"), ("max_speed", "max_speed")):
                if key in c:
                    setattr(self, attr, float(c[key]))
            if "wrist_deg" in c:
                self.wrist_deg = None if c["wrist_deg"] is None else float(c["wrist_deg"])
            self.publish_status(force=True)
        else:
            self.log(f"unknown command {cmd!r}", "warn")

    def check_health(self):
        if self.controller is None:
            return
        if self.controller.poll() is not None:
            self.following = False
            self.set_state("error", f"the hand controller stopped: {self.log_tail()}")
            self.controller = None
            return
        temps = self.io.temperatures()
        if temps is not None and np.nanmax(temps) >= self.temp_limit and self.state != "hot":
            self.estop()
            self.set_state("hot", f"A motor reached {np.nanmax(temps):.0f} C (limit {self.temp_limit:.0f} C): torque "
                                  "off. Let it cool, then Follow again.")
        elif self.state == "hot" and temps is not None and np.nanmax(temps) < self.temp_limit - 5.0:
            self.set_state("stopped", "Cooled down: Follow to continue")

    def main(self):
        try:
            self.start_controller()
        except HandWorker.Shutdown:
            raise
        except Exception as e:  # stay up: "Restart controller" in the page tries again
            self.stop_controller()
            self.set_state("error", f"{type(e).__name__}: {e}")
        period = 1.0 / LOOP_HZ
        last = time.time()
        while True:
            self.handle_commands()
            now = time.time()
            dt = min(now - last, 0.1)
            last = now
            self.loop_times.append(now)
            del self.loop_times[:-200]
            self.retarget_step(now)
            self.command_step(now, dt)
            self.check_health()
            self.publish_status()
            time.sleep(max(0.0, period - (time.time() - now)))

    def shutdown(self):
        try:
            self.following = False
            if hasattr(self, "io") and self.io.joints_age() < STALE_JOINTS_S:
                self.io.set_torque(False, timeout=2.0)
                self.log("torque off")
        except Exception as e:
            self.log(f"could not switch the torque off ({e}): SWITCH THE HAND'S POWER OFF if it holds a pose", "error")
        try:
            self.stop_controller()
        except Exception as e:
            self.log(f"stopping the controller: {e}", "warn")
        try:
            if hasattr(self, "io"):
                self.io.close()
                self.rclpy.try_shutdown()
        except Exception:
            pass
        self.state, self.message = "off", "shut down"
        self.publish_status(force=True)
