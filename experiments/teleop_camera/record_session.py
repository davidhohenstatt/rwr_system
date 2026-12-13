#!/usr/bin/env python3
"""Record a guided camera-teleop session: what the camera detects, what the retargeter commands, and where the
simulated hand's fingertips end up, per maneuver, so the mapping can be refined offline.

Run it next to a running camera teleop (either launch; nothing else needs to change):

    ros2 launch experiments teleop_rokoko.launch.py hand:=baby ingress:=webcam sim:=true enable_keyboard_runner:=false \
        [adjustments:=webcam]
    python src/rwr_system/experiments/teleop_camera/record_session.py            # all maneuvers, ~3 min
    python src/rwr_system/experiments/teleop_camera/record_session.py --only pinch_index pinch_middle

For each maneuver it prints what to do; press Enter when ready, get into the pose during the countdown, then hold (or
move, for the dynamic ones) until it says done. Ctrl+C stops early and still saves what was recorded.

Saved to teleop_sessions/<time>/ next to the workspace (ros_ws):
    session.npz   mano_t, mano (N, 22, 3) as published (camera frame, m); mano_adj (N, 22, 3) the same points after
                  the hand frame + adjustments, in the robot's palm frame (the markers in RViz);
                  q_t, q_deg (M, 17) the commanded angles; robot_tips (M, 5, 3) the simulated fingertips (palm frame, m)
                  label_mano, label_q: the maneuver each sample belongs to ("" = between maneuvers)
    meta.json     maneuvers (name, instruction, start/end time), joint names, the live retargeter's parameters and the
                  contents of its adjustment and cfg files
    video.mp4     the annotated camera picture (10 Hz) with the maneuver written on it
    summary.txt   per maneuver: thumb-to-fingertip distances (human vs robot), mean finger angles
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
WS = REPO.parents[1]  # ros_ws
sys.path.insert(0, str(REPO / "src" / "retargeter"))

FINGERS5 = ["thumb", "index", "middle", "ring", "pinky"]
TIP_IDX = {"thumb": 5, "index": 9, "middle": 13, "ring": 17, "pinky": 21}  # in the 22 MANO points (row 0 = forearm)

# (name, instruction, seconds, dynamic)
MANEUVERS = [
    ("flat", "Flat hand: fingers straight and together, palm to the camera, fingers up.", 3, False),
    ("spread", "Spread all fingers wide, palm to the camera.", 3, False),
    ("fist", "Make a fist (thumb over the fingers).", 3, False),
    ("table", "Table / L: fingers straight and together, bent 90 deg at the knuckles.", 3, False),
    ("hook", "Hook: knuckles straight, fingers curled at the middle and last joints.", 3, False),
    ("pinch_index", "Touch the THUMB tip to the INDEX fingertip, other fingers relaxed and straight.", 3, False),
    ("pinch_middle", "Touch the THUMB tip to the MIDDLE fingertip.", 3, False),
    ("pinch_ring", "Touch the THUMB tip to the RING fingertip.", 3, False),
    ("pinch_pinky", "Touch the THUMB tip to the PINKY fingertip.", 3, False),
    ("pinch_sequence", "Slowly touch the thumb to index, middle, ring, pinky, ring, middle, index (~1.5 s each).",
     12, True),
    ("curl_index", "Curl only the INDEX finger fully, the others straight.", 3, False),
    ("curl_middle", "Curl only the MIDDLE finger fully, the others straight.", 3, False),
    ("curl_ring", "Curl only the RING finger fully, the others straight (as far as it goes).", 3, False),
    ("curl_pinky", "Curl only the PINKY fully, the others straight.", 3, False),
    ("thumb_across", "Flat hand, thumb tip across the palm to the base of the pinky.", 3, False),
    ("thumb_out", "Flat hand, thumb spread out to the side as far as comfortable.", 3, False),
    ("open_close", "Slowly open and close the fist, 3 times.", 10, True),
    ("flat_tilted", "Flat hand again, but turned ~45 deg so the palm faces partly sideways.", 3, False),
    ("flat_end", "Flat hand again, palm to the camera (drift check).", 3, False),
]


def ros_param(node, name):
    """The value of a parameter of a running node (None if the node or parameter does not exist)."""
    try:
        out = subprocess.run(["ros2", "param", "get", node, name], capture_output=True, text=True, timeout=10).stdout
    except subprocess.TimeoutExpired:
        return None
    for prefix in ("String value is: ", "Double value is: ", "Boolean value is: ", "Integer value is: "):
        if out.startswith(prefix):
            return out[len(prefix):].strip()
    return None


def live_retargeter():
    """(node name, {param: value}) of the running retargeter (the glove launch's node or the config helper)."""
    for node in ("/right/retargeter_node", "/right/retargeter_config_helper"):
        adj = ros_param(node, "retarget/mano_adjustments")
        if adj:
            params = {p: ros_param(node, p) for p in ("retarget/mode", "retarget/angle_mapping",
                                                      "retarget/mano_adjustments", "retarget/retargeter_cfg",
                                                      "retarget/hand_scheme", "retarget/joint_angle_mea",
                                                      "retarget/device")}
            return node, params
    return None, {}


class Recorder:
    def __init__(self, out_dir):
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.node import Node
        from sensor_msgs.msg import Image
        from std_msgs.msg import Float32MultiArray

        self.rclpy = rclpy
        rclpy.init()
        self.node = Node("teleop_session_recorder")
        self.lock = threading.Lock()
        self.label = ""
        self.mano_t, self.mano, self.label_mano = [], [], []
        self.q_t, self.q, self.label_q = [], [], []
        self.bridge = CvBridge()
        self.video = None
        self.video_path = out_dir / "video.mp4"
        self.node.create_subscription(Float32MultiArray, "/ingress/right/mano", self.mano_cb, 50)
        self.node.create_subscription(Float32MultiArray, "/right/hand/policy_output", self.q_cb, 50)
        self.node.create_subscription(Image, "/ingress/right/mediapipe/annotated_image", self.image_cb, 5)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.running = True
        self.thread.start()

    def spin(self):
        while self.running and self.rclpy.ok():
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def mano_cb(self, msg):
        with self.lock:
            self.mano_t.append(time.time())
            self.mano.append(np.array(msg.data, dtype=np.float32).reshape(-1, 3))
            self.label_mano.append(self.label)

    def q_cb(self, msg):
        with self.lock:
            self.q_t.append(time.time())
            self.q.append(np.degrees(np.array(msg.data, dtype=np.float32)))
            self.label_q.append(self.label)

    def image_cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.lock:
            label = self.label
        cv2.putText(frame, label or "-", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if self.video is None:
            h, w = frame.shape[:2]
            self.video = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
        self.video.write(frame)

    def set_label(self, label):
        with self.lock:
            self.label = label

    def counts(self):
        with self.lock:
            return len(self.mano), len(self.q)

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        if self.video is not None:
            self.video.release()
        self.node.destroy_node()
        self.rclpy.shutdown()


def countdown(text, seconds):
    for k in range(seconds, 0, -1):
        print(f"\r  {text} {k} ", end="", flush=True)
        time.sleep(1)
    print("\r" + " " * 40 + "\r", end="")


def run_maneuvers(rec, maneuvers, meta):
    print(f"\n{len(maneuvers)} maneuvers. Right hand, ~40-60 cm from the camera. Ctrl+C stops and saves.\n")
    for i, (name, text, seconds, dynamic) in enumerate(maneuvers, 1):
        input(f"[{i}/{len(maneuvers)}] {name}: {text}\n  Enter when ready ...")
        countdown("get into it:", 2)
        n0, q0 = rec.counts()
        rec.set_label(name)
        t0 = time.time()
        countdown("MOVE" if dynamic else "HOLD", seconds)
        rec.set_label("")
        n1, q1 = rec.counts()
        meta["maneuvers"].append(dict(name=name, instruction=text, start=t0, end=time.time(), dynamic=dynamic,
                                      mano_frames=n1 - n0, q_frames=q1 - q0))
        warn = "  <- no hand detected: redo with --only " + name if n1 - n0 < 5 else ""
        print(f"  done: {n1 - n0} camera frames, {q1 - q0} commands{warn}")


def postprocess(out, rec, meta, live_params):
    """Robot fingertips (FK of the commanded angles) and the adjusted human points, as the live retargeter has them."""
    import torch
    from faive_system.src.retargeter.retargeter import Retargeter, transform_from_anchor
    from faive_system.src.retargeter.utils import retarget_utils
    import contextlib
    import io

    mano = np.array(rec.mano) if rec.mano else np.zeros((0, 22, 3))
    q = np.array(rec.q) if rec.q else np.zeros((0, 17))
    adj_path, cfg_path = live_params.get("retarget/mano_adjustments"), live_params.get("retarget/retargeter_cfg")
    hand = meta["hand"]
    import xacro
    urdf = xacro.process_file(str(REPO / "src/viz/models" / f"orcahand_{hand}" / f"orcahand_{hand}.urdf.xacro"),
                              mappings={"hand_chirality": "right"}).toxml()
    scheme = live_params.get("retarget/hand_scheme") or str(REPO / "src/viz/models" / f"orcahand_{hand}" /
                                                              f"scheme_orcahand_{hand}.yaml")
    with contextlib.redirect_stdout(io.StringIO()):
        r = Retargeter(device="cpu", urdf_string=urdf, hand_scheme=scheme, mano_adjustments=adj_path,
                       retargeter_cfg=cfg_path)
    meta["joint_names"] = list(r.tendon_names)

    print(f"computing the simulated fingertips for {len(q)} commands ...")
    tips = np.zeros((len(q), 5, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(q), 256):
            qb = torch.tensor(np.radians(q[i:i + 256]), dtype=torch.float32)
            T = r.chain.forward_kinematics(qb @ r.joint_map.T, frame_indices=r.frames_we_care_about)
            for j, f in enumerate(FINGERS5):
                tips[i:i + 256, j] = transform_from_anchor(T, r.finger_to_tip[f], r.anchor_name).transform_points(
                    r.root).numpy().reshape(-1, 3)
    mano_adj = np.zeros_like(mano)
    for i, kp in enumerate(mano):
        local, _ = retarget_utils.normalize_points_to_hands_local(kp.astype(np.float64))
        mano_adj[i] = r.adjust_mano_fingers(local) @ r.model_rotation.T + r.model_center

    np.savez_compressed(out / "session.npz", mano_t=np.array(rec.mano_t), mano=mano, mano_adj=mano_adj,
                        label_mano=np.array(rec.label_mano), q_t=np.array(rec.q_t), q_deg=q, robot_tips=tips,
                        label_q=np.array(rec.label_q))
    return mano, mano_adj, q, tips, r


def summary(meta, mano, mano_adj, q, tips, label_mano, label_q, names):
    lines = []
    lm, lq = np.array(label_mano), np.array(label_q)
    lines.append("thumb tip to fingertip distance (mm), median over the maneuver:")
    lines.append(f"  {'maneuver':15s} {'finger':7s} {'camera raw':>10s} {'adjusted':>9s} {'robot':>7s}")
    for m in meta["maneuvers"]:
        name = m["name"]
        if not name.startswith("pinch_") or name == "pinch_sequence":
            continue
        f = name.split("_")[1]
        sel_m, sel_q = lm == name, lq == name
        if sel_m.sum() == 0 or sel_q.sum() == 0:
            lines.append(f"  {name:15s} {f:7s} (no data)")
            continue
        raw = np.median(np.linalg.norm(mano[sel_m, TIP_IDX["thumb"]] - mano[sel_m, TIP_IDX[f]], axis=1)) * 1000
        adj = np.median(np.linalg.norm(mano_adj[sel_m, TIP_IDX["thumb"]] - mano_adj[sel_m, TIP_IDX[f]], axis=1)) * 1000
        rob = np.median(np.linalg.norm(tips[sel_q, 0] - tips[sel_q, FINGERS5.index(f)], axis=1)) * 1000
        lines.append(f"  {name:15s} {f:7s} {raw:10.1f} {adj:9.1f} {rob:7.1f}")
    lines.append("")
    lines.append("mean commanded angles (deg) per maneuver:")
    cols = [n for n in names if n != "wrist"]
    lines.append(f"  {'maneuver':15s} " + " ".join(f"{c[:10]:>10s}" for c in cols))
    for m in meta["maneuvers"]:
        sel = lq == m["name"]
        if sel.sum() == 0:
            continue
        mean = q[sel].mean(0)
        lines.append(f"  {m['name']:15s} " + " ".join(f"{mean[names.index(c)]:10.0f}" for c in cols))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=[m[0] for m in MANEUVERS], help="record only these maneuvers")
    ap.add_argument("--hand", default="baby", choices=["baby", "v2"])
    ap.add_argument("--out", default=str(WS / "teleop_sessions"), help="parent folder of the session folder")
    args = ap.parse_args()

    node, live_params = live_retargeter()
    if node is None:
        raise SystemExit("no running retargeter (/right/retargeter_node or /right/retargeter_config_helper): "
                         "start the camera teleop first")
    out = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    meta = dict(created=datetime.now().isoformat(), hand=args.hand, retargeter_node=node, retargeter_params=live_params,
                maneuvers=[], camera_pinch_depth_fix=ros_param("/mediapipe_node", "pinch_depth_fix"))
    for key in ("retarget/mano_adjustments", "retarget/retargeter_cfg"):
        if live_params.get(key) and Path(live_params[key]).exists():
            meta[key.split("/")[1] + "_contents"] = yaml.safe_load(Path(live_params[key]).read_text())
    print(f"retargeter: {node}\n  adjustments: {live_params.get('retarget/mano_adjustments')}\n"
          f"  smoothing (joint_angle_mea): {live_params.get('retarget/joint_angle_mea')}\nsaving to {out}")

    maneuvers = [m for m in MANEUVERS if not args.only or m[0] in args.only]
    rec = Recorder(out)
    try:
        time.sleep(1.0)
        n, k = rec.counts()
        if k == 0:
            print("  note: no commands on /right/hand/policy_output yet (is your right hand, green, in view?)")
        run_maneuvers(rec, maneuvers, meta)
    except KeyboardInterrupt:
        print("\nstopped early, saving what was recorded")
    finally:
        rec.stop()

    mano, mano_adj, q, tips, r = postprocess(out, rec, meta, live_params)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    text = summary(meta, mano, mano_adj, q, tips, rec.label_mano, rec.label_q, meta["joint_names"])
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text + f"\n\nsaved to {out}")


if __name__ == "__main__":
    main()
