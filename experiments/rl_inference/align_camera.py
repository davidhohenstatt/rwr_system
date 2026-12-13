#!/usr/bin/env python3
"""Align the camera to the hand by eye, without a tag: shift the cube in the simulation's world frame until it sits in
the RViz hand where the real cube sits in the real hand.

    python experiments/rl_inference/align_camera.py            # baby hand, starts from the 13 Nov camera transform

Camera and detector: exactly the evaluation's (cube_eval.vision.run in its own process, with eval_policies.py's
settings and its camera window). The cube lies still during the alignment, so its pose is averaged much more than in
the evaluation: the detections of the last --window-s seconds, without outliers (more than --pos-tol from the median
position, more than --rot-tol from the medoid orientation), the position as their mean and the orientation as their
mean rotation. The orientation keeps the network's face labels (which face is up, as in the simulation): a frame
whose labels differ from most of the window is an outlier. --plain-cube: the faces look alike, every detection is
turned to the labelling of the others, and the shown orientation is the one of the 24 next to upright.

1. The hand moves to the evaluation's start pose (neutral pose, wrist flexed), then the torque goes off. Put the cube
   in the palm and let it lie.
2. RViz (the evaluation's twin, eval_twin.rviz, without the goal) shows the hand at its measured angles and the
   averaged cube. The window "align camera" has three sliders: dx, dy, dz = shift in the world frame sim_world, 0.5 mm
   per step. Only the camera's position changes, not its orientation.
3. Keys (in either window): s = save, r = sliders back to 0, q / Esc = quit (the torque stays off).

Saved (--out): hand_to_tag for eval_policies.py / demo.py (with --calibration = the same .npy, here only a fixed
stand-in for the tag), hand_T_camera, the shift and the averaged cube pose.
"""

import argparse
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src/hand_control/orca"))

import hands  # noqa: E402
from cube_eval.symmetry import SYMMETRY_MATRICES, closest_symmetry  # noqa: E402
from cube_spin_policy import MOUNT_IN_HAND, geometry, hand_T_camera  # noqa: E402

CALIB_DIR = REPO / "experiments/cfgs/calibration"
LOG_DIR = REPO / "logs/align_camera"
WINDOW = "align camera"
STEP_M = 0.0005
HALF_RANGE = 300  # steps each way: +-150 mm
SLIDERS = ("dx world 0.5mm", "dy world 0.5mm", "dz world 0.5mm")
LOST_S = 0.5  # the twin shows the cube as lost this long after the last detection


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hands.add_hand_argument(p, default="baby")
    p.add_argument("--calibration", type=Path, default=CALIB_DIR / "camera_extrinsics_baby_2026-12-13.npy",
                   help="cam_T_tag (.npy) of the start transform; kept fixed.")
    p.add_argument("--start", type=float, nargs=6, default=[0.0, -0.04, 0.423, 60.0, 0.0, 0.0],
                   metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"), help="hand_to_tag of the start transform (m, deg).")
    p.add_argument("--out", type=Path, help="Where to save (default: the .yaml next to --calibration).")
    # the camera and detector settings of eval_policies.py
    p.add_argument("--cube-edge", type=float, help="Edge length (m); default: --hand's (0.0225 for baby).")
    p.add_argument("--plain-cube", action="store_true", help="The faces look alike: which face is up is unknown, "
                   "show the orientation next to upright (default: the network's face labels, majority of the window; "
                   "= eval_policies.py --lettered-cube).")
    p.add_argument("--camera-id", default="")
    p.add_argument("--exposure-us", type=int, default=5000)
    p.add_argument("--iso", type=int, default=400)
    p.add_argument("--detect-gamma", type=float, default=1.0)
    p.add_argument("--detect-clahe", type=float, default=0.0)
    p.add_argument("--detector", type=Path, help="Detector checkpoint (default: eval_policies.py's).")
    p.add_argument("--device", default="auto")
    # the averaging
    p.add_argument("--window-s", type=float, default=2.0, help="Average the detections of this many seconds.")
    p.add_argument("--pos-tol", type=float, default=4.0, help="Outlier: farther from the median position (mm).")
    p.add_argument("--rot-tol", type=float, default=10.0, help="Outlier: farther from the medoid orientation (deg).")
    p.add_argument("--start-wrist-deg", type=float, help="Wrist angle of the start pose (default: as eval_policies.py).")
    p.add_argument("--no-hand", action="store_true", help="No hand controller (RViz shows the start pose).")
    a = p.parse_args()
    a.lettered_cube = not a.plain_cube
    a.calibration = a.calibration.expanduser()
    a.out = (a.out or a.calibration.with_suffix(".yaml")).expanduser()
    if a.cube_edge is None:
        a.cube_edge = float(geometry(a.hand).cube_edge)
    if a.detector is None:
        from cube_eval.detector import DEFAULT_CKPT
        a.detector = DEFAULT_CKPT
    return a


def shifted(H0, obs_T_hand, d_world):
    """hand_T_camera after shifting everything the camera sees by d_world (m) in the world frame."""
    T = np.eye(4)
    T[:3, 3] = d_world
    return np.linalg.inv(obs_T_hand) @ T @ obs_T_hand @ H0


def hand_to_tag_of(H, cam_T_tag):
    """The --hand-to-tag values (m, deg) that give hand_T_camera H with this cam_T_tag."""
    hand_T_tag = H @ cam_T_tag
    xyz = hand_T_tag[:3, 3] - MOUNT_IN_HAND
    rpy = Rotation.from_matrix(hand_T_tag[:3, :3]).as_euler("XYZ", degrees=True)
    return [float(v) for v in xyz] + [float(v) for v in rpy]


def angles_deg(R_ref, Rs):
    """Angles (deg) between R_ref (3x3) and each of Rs (n, 3, 3)."""
    traces = np.einsum("ij,nij->n", R_ref, Rs)
    return np.degrees(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)))


def align_to(Rs, R_ref):
    """Each of Rs (n, 3, 3) turned by the cube symmetry that brings it closest to R_ref."""
    cand = Rs[:, None] @ SYMMETRY_MATRICES[None]                        # (n, 24, 3, 3)
    traces = np.einsum("ij,nkij->nk", R_ref, cand)
    return cand[np.arange(len(Rs)), np.argmax(traces, axis=1)]


class StillCube:
    """Robust average of the detections (camera frame) of a cube that lies still."""

    MAX_MEDOID = 40  # detections tried as the medoid (evenly spaced), to bound the work

    def __init__(self, window_s, pos_tol_m, rot_tol_deg, symmetric):
        self.window_s, self.pos_tol, self.rot_tol, self.symmetric = window_s, pos_tol_m, rot_tol_deg, symmetric
        self.items = deque()  # (stamp, t (3,), R (3, 3))
        self.last_stamp = None

    def add(self, stamp, t, R):
        self.items.append((float(stamp), np.asarray(t, float), np.asarray(R, float)))
        self.last_stamp = float(stamp)

    def estimate(self, now):
        """(t, R, info) or None: the mean of the inliers; info: counts and spreads."""
        while self.items and self.items[0][0] < now - self.window_s:
            self.items.popleft()
        if not self.items:
            return None
        ts = np.array([i[1] for i in self.items])
        Rs = np.array([i[2] for i in self.items])
        med = np.median(ts, axis=0)
        keep = np.linalg.norm(ts - med, axis=1) <= self.pos_tol
        if keep.sum() == 0:
            return None
        ts, Rs = ts[keep], Rs[keep]
        # the medoid orientation: the detection with the smallest median angle to the others
        idx = np.unique(np.linspace(0, len(Rs) - 1, min(len(Rs), self.MAX_MEDOID)).astype(int))
        best, best_score = 0, np.inf
        for i in idx:
            others = align_to(Rs, Rs[i]) if self.symmetric else Rs
            score = np.median(angles_deg(Rs[i], others))
            if score < best_score:
                best, best_score = i, score
        aligned = align_to(Rs, Rs[best]) if self.symmetric else Rs
        ang = angles_deg(Rs[best], aligned)
        inl = ang <= self.rot_tol
        ts_in, Rs_in = ts[inl], aligned[inl]
        t = ts_in.mean(axis=0)
        R = Rotation.from_matrix(Rs_in).mean().as_matrix()
        info = dict(n=len(self.items), used=int(inl.sum()),
                    pos_spread_mm=float(1000 * np.sqrt(np.mean(np.sum((ts_in - t) ** 2, axis=1)))),
                    rot_spread_deg=float(np.sqrt(np.mean(angles_deg(R, Rs_in) ** 2))))
        return t, R, info


def start_vision(a):
    """cube_eval.vision.run in its own process with eval_policies.py's config (EvalApp.start_vision)."""
    from cube_eval import vision
    ctx = multiprocessing.get_context("spawn")
    status_q, events_q, stop = ctx.Queue(), ctx.Queue(), ctx.Event()
    config = dict(mock=False, mock_drop_after=None, exposure_us=a.exposure_us, iso=a.iso, camera_id=a.camera_id,
                  detector_ckpt=str(a.detector), device=a.device, cube_edge=a.cube_edge,
                  symmetric_cube=not a.lettered_cube, detect_gamma=a.detect_gamma, detect_clahe=a.detect_clahe,
                  window=True, camera=True, dashboard=False, fullscreen=False)
    process = ctx.Process(target=vision.run, args=(config, status_q, events_q, stop, None), daemon=True)
    process.start()
    return process, status_q, events_q, stop


def make_twin(joint_ids, start_pose_rad, a):
    """The evaluation's digital twin (RViz with eval_twin.rviz, measured hand) without the goal; the cube pose given to
    it is shown as it is (the averaging is done here)."""
    from cube_eval.twin import Twin

    class NoGoalTwin(Twin):
        def _markers(self, *args, **kwargs):
            array = super()._markers(*args, **kwargs)
            array.markers = [m for m in array.markers if m.ns != "goal"]
            array.markers.append(self._Marker(ns="goal", id=0, action=self._Marker.DELETE))
            return array

    twin = NoGoalTwin(joint_ids, start_pose_rad, a.cube_edge, LOST_S, LOG_DIR, hand=a.hand)
    twin.cube.smoothing = False
    return twin


class Hand:
    """The hand controller as a child process, driven over ROS on the twin's node."""

    def __init__(self, node, a):
        from std_msgs.msg import Float32MultiArray
        from std_srvs.srv import SetBool
        self.Float32MultiArray, self.SetBool = Float32MultiArray, SetBool
        self.pub = node.create_publisher(Float32MultiArray, "/right/hand/policy_output", 10)
        self.torque = node.create_client(SetBool, "/right/hand/set_torque_enabled")
        node.create_subscription(Float32MultiArray, "/right/hand/joint_position_from_motor", self._joints, 10)
        self.q, self.q_time = None, 0.0
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        params = LOG_DIR / "hand_params.yaml"
        params.write_text(yaml.safe_dump({"/**": {"ros__parameters": {
            "hand_controller/hand_name": "orca_v2", "hand_controller/hand_chirality": "right",
            "hand_controller/hand_cfg_name": hands.cfg_name(a.hand), "hand_controller/calibrate": False,
            "hand_controller/compliant_test_mode": False, "hand_controller/torque_off_on_exit": True}}}))
        log = open(LOG_DIR / "hand_controller.log", "a")
        cmd = [sys.executable, str(REPO / "src/hand_control/hand_control_node.py"), "--ros-args", "-r", "__ns:=/right",
               "--params-file", str(params)]
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        log.flush()
        self.process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def _joints(self, msg):
        self.q, self.q_time = np.array(msg.data, dtype=np.float64), time.time()

    def set_torque(self, on, timeout=5.0):
        if not self.torque.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("no torque service from the hand controller")
        future = self.torque.call_async(self.SetBool.Request(data=bool(on)))
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > timeout:
                raise RuntimeError("the hand controller did not answer the torque request")
            time.sleep(0.02)

    def go_to(self, pose_rad, seconds=2.0):
        t0 = time.time()
        while self.q is None or time.time() - self.q_time > 0.5:
            if self.process.poll() is not None:
                raise RuntimeError(f"the hand controller stopped; see {LOG_DIR / 'hand_controller.log'}")
            if time.time() - t0 > 90:
                raise RuntimeError("no joint angles from the hand controller after 90 s")
            time.sleep(0.1)
        start = self.q.copy()
        self.pub.publish(self.Float32MultiArray(data=start.astype(np.float32).tolist()))  # no jump to an old goal
        time.sleep(0.1)
        self.set_torque(True)
        steps = int(seconds * 20)
        for i in range(1, steps + 1):
            q = start + (pose_rad - start) * i / steps
            self.pub.publish(self.Float32MultiArray(data=q.astype(np.float32).tolist()))
            time.sleep(0.05)
        time.sleep(1.0)
        self.set_torque(False)

    def stop(self):
        if self.process.poll() is None:
            try:
                self.set_torque(False, timeout=2.0)
            except Exception as e:
                print(f"Torque off failed ({e}); switch the hand's power off if it holds a pose.")
            for sig, patience in ((signal.SIGINT, 5), (signal.SIGKILL, 2)):
                try:
                    os.killpg(self.process.pid, sig)
                    self.process.wait(timeout=patience)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    break


def panel(lines, width=760):
    img = np.zeros((20 + 26 * len(lines), width, 3), np.uint8)
    for i, (s, color) in enumerate(lines):
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return img


def main():
    a = parse_args()
    obs_T_hand = geometry(a.hand).obs_t_hand
    cam_T_tag = np.load(a.calibration)
    H0 = hand_T_camera(cam_T_tag, a.start)

    config = yaml.safe_load(hands.config_path(a.hand).read_text())
    joint_ids = list(config["joint_ids"])
    start_deg = np.array([float(config["neutral_position"][j]) for j in joint_ids])
    start_deg[joint_ids.index("wrist")] = (a.start_wrist_deg if a.start_wrist_deg is not None
                                           else config["joint_roms"]["wrist"][1] - 2.0)

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    vision_process = twin = hand = None
    status_q = events_q = stop = None
    window = False
    d = np.zeros(3)
    still = StillCube(a.window_s, a.pos_tol / 1000.0, a.rot_tol, symmetric=not a.lettered_cube)
    try:
        print(f"Starting the camera and the cube detector (as eval_policies.py; cube {1000 * a.cube_edge:.1f} mm) ...")
        vision_process, status_q, events_q, stop = start_vision(a)
        t0 = time.time()
        while True:  # wait for the camera, as eval_policies.py does
            try:
                event = events_q.get(timeout=0.5)
            except queue.Empty:
                event = None
            if event is not None and event[0] == "ready":
                print(f"Camera ready, detector on {event[1].get('detector_device')}.")
                break
            if event is not None and event[0] == "error":
                raise RuntimeError(f"camera process: {event[1]}")
            if not vision_process.is_alive() or time.time() - t0 > 120:
                raise RuntimeError("the camera process did not start (camera plugged in?)")
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        twin = make_twin(joint_ids, np.deg2rad(start_deg), a)
        twin.start()
        if not a.no_hand:
            print("Starting the hand controller: THE HAND MOVES to the start pose, then the torque goes off.")
            hand = Hand(twin.node, a)
            hand.go_to(np.deg2rad(start_deg))
            print("Start pose reached, torque off. Put the cube in the palm and let it lie.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 760, 260)
        for name in SLIDERS:
            cv2.createTrackbar(name, WINDOW, HALF_RANGE, 2 * HALF_RANGE, lambda _: None)
        window = True
        ref_world = None  # the shown orientation in the world frame (no 90 deg flips between frames)
        last_banner = 0.0
        while True:
            keys = []
            try:
                while True:
                    event = events_q.get_nowait()
                    if event[0] == "det":
                        _, stamp, position, quat, _ = event
                        still.add(stamp, position, Rotation.from_quat(quat).as_matrix())
                    elif event[0] == "key":
                        keys.append(event[1])
                    elif event[0] == "error":
                        raise RuntimeError(f"camera process: {event[1]}")
            except queue.Empty:
                pass
            now = time.time()
            d = np.array([(cv2.getTrackbarPos(n, WINDOW) - HALF_RANGE) * STEP_M for n in SLIDERS])
            H = shifted(H0, obs_T_hand, d)
            est = still.estimate(now)
            world = None
            if est is not None:
                t, R, info = est
                cam_T_cube = np.eye(4)
                cam_T_cube[:3, :3], cam_T_cube[:3, 3] = R, t
                hand_T_cube = H @ cam_T_cube
                if not a.lettered_cube:  # of the 24 alike orientations: the one next to the last shown (first: upright)
                    R_world = (obs_T_hand @ hand_T_cube)[:3, :3]
                    S = closest_symmetry(R_world, np.eye(3) if ref_world is None else ref_world)
                    hand_T_cube[:3, :3] = hand_T_cube[:3, :3] @ S
                    ref_world = R_world @ S
                twin.cube_detection(still.last_stamp, hand_T_cube)
                world = (obs_T_hand @ hand_T_cube)
            fresh = still.last_stamp is not None and now - still.last_stamp < LOST_S
            lines = [("shift in world (mm):  " + "  ".join(f"{1000 * v:+.1f}" for v in d), (255, 255, 255))]
            if world is not None and fresh:
                rpy = Rotation.from_matrix(world[:3, :3]).as_euler("XYZ", degrees=True)
                lines += [("cube in world (mm):  " + "  ".join(f"{1000 * v:+.1f}" for v in world[:3, 3])
                           + "   rpy (deg): " + " ".join(f"{v:+.0f}" for v in rpy), (120, 255, 120)),
                          (f"{info['used']}/{info['n']} detections of {a.window_s:.1f} s used, spread "
                           f"{info['pos_spread_mm']:.1f} mm, {info['rot_spread_deg']:.1f} deg", (200, 200, 200))]
            else:
                lines.append(("cube NOT DETECTED", (80, 80, 255)))
            lines.append(("s = save   r = reset sliders   q = quit", (200, 200, 200)))
            cv2.imshow(WINDOW, panel(lines))
            if now - last_banner > 0.3:  # the shift also in the camera window's panel
                status_q.put(dict(model="align camera (s save, r reset, q quit)",
                                  phase="shift in world (mm): " + " ".join(f"{1000 * v:+.1f}" for v in d)))
                last_banner = now
            key = cv2.waitKey(30) & 0xFF
            if key != 255:
                keys.append(chr(key))
            if any(k in ("q", "\x1b") for k in keys) or twin.stopped():
                break
            if not vision_process.is_alive():
                print("The camera process stopped.")
                break
            if hand is not None and hand.process.poll() is not None:
                print(f"The hand controller stopped; see {LOG_DIR / 'hand_controller.log'}")
                break
            if "r" in keys:
                for name in SLIDERS:
                    cv2.setTrackbarPos(name, WINDOW, HALF_RANGE)
            if "s" in keys:
                values = hand_to_tag_of(H, cam_T_tag)
                out = dict(
                    saved=time.strftime("%Y-%m-%d %H:%M:%S"), hand=a.hand, calibration=str(a.calibration),
                    hand_to_tag=[round(v, 5) for v in values],
                    start_hand_to_tag=[float(v) for v in a.start],
                    shift_world_mm=[round(1000 * float(v), 2) for v in d],
                    hand_T_camera=np.round(H, 6).tolist(),
                    cube_world_mm_at_save=None if world is None else [round(1000 * float(v), 2) for v in world[:3, 3]],
                    cube_world_rpy_deg_at_save=None if world is None else [round(float(v), 1) for v in
                        Rotation.from_matrix(world[:3, :3]).as_euler("XYZ", degrees=True)],
                )
                a.out.write_text(yaml.safe_dump(out, sort_keys=False))
                print(f"Saved to {a.out}\n  use: --calibration {a.calibration} --hand-to-tag "
                      + " ".join(f"{v:.5f}" for v in values))
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if window:
            cv2.destroyAllWindows()
        if hand is not None:
            hand.stop()
        if vision_process is not None:
            stop.set()
            vision_process.join(timeout=5)
            if vision_process.is_alive():
                vision_process.terminate()
        if twin is not None:
            twin.stop()
        rclpy.try_shutdown()
        print("Last shift (mm, world): " + " ".join(f"{1000 * v:+.1f}" for v in d), flush=True)
        os._exit(0)  # everything is stopped; skip the interpreter's teardown of the ROS executor thread (it can abort)


if __name__ == "__main__":
    main()
