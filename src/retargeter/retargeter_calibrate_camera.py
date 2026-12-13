#!/usr/bin/env python3
"""Calibrate the retargeter's MANO adjustments for camera (MediaPipe) teleoperation, without the real hand. Writes
mano_adjustment_orcahand_<hand>_webcam.yaml (the launch uses it with ingress:=webcam); the glove's file is not touched.

Why: the retargeter matches fingertip and knuckle positions, not joint angles. If the adjusted human hand is smaller
than the robot hand, the robot curls its fingers to reach the human fingertips, so an open hand gives bent robot
fingers. The 'all' scale/rotation/translation decide that; the glove values do not fit the camera.

How: you hold two poses whose robot joint angles are known, the script records your keypoints from
/ingress/right/mano, and fits the 9 'all' values (least squares) so that your adjusted knuckles and fingertips land on
the robot's knuckles and fingertips in those poses, plus one length factor per finger (the per-finger 'scale'):
    flat   fingers straight and together                      -> every finger joint 0 deg
    table  fingers straight and together, 90 deg at knuckles  -> MCP 90 deg, PIP 0 deg
The per-finger rotations and translations are reset to identity (they were tuned for the glove).

    # terminal 1: the camera teleop (keep it running, RViz shows the result live)
    ros2 launch experiments retargeter_config_helper.launch.py hand:=baby ingress:=webcam launch_hand_controller:=false
    # terminal 2 (pixi shell, install sourced)
    python src/rwr_system/src/retargeter/retargeter_calibrate_camera.py --hand baby
    python src/rwr_system/src/retargeter/retargeter_calibrate_camera.py --hand baby --from-json <saved poses>  # refit

The old YAML is copied to <name>.yaml.bak-<time> before it is overwritten.
"""

import argparse
import contextlib
import copy
import io
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from faive_system.src.retargeter.retargeter import Retargeter, transform_from_anchor
from faive_system.src.retargeter.utils import retarget_utils

REPO = Path(__file__).resolve().parents[2]
FINGERS = ["index", "middle", "ring", "pinky"]
MANO_IDX = {"index": (6, 9), "middle": (10, 13), "ring": (14, 17), "pinky": (18, 21)}  # (MCP, tip) in the 22 points
POSES = {
    "flat": ("Flat hand: fingers straight and together, palm to the camera, fingers up.", {}),
    "table": ("Table: fingers straight and together, bent 90 deg at the knuckles (an L), palm to the camera.",
              {f"{f}_mcp": 90.0 for f in FINGERS}),
}
ROT_REG = 0.02    # m per rad: keeps the rotation small unless the data needs it
SHIFT_REG = 0.3   # keeps the per-finger translations small unless the data needs them


def paths(hand):
    name = f"orcahand_{hand}"
    cfg = REPO / "experiments" / "cfgs" / "retargeter"
    model = REPO / "src" / "viz" / "models" / name
    # the camera has its own adjustments (the launch uses them with ingress:=webcam), the glove's stay as they are
    adjust = cfg / f"mano_adjustment_{name}_webcam.yaml"
    if not adjust.exists():
        shutil.copy2(cfg / f"mano_adjustment_{name}.yaml", adjust)
    return dict(xacro=model / f"{name}.urdf.xacro", scheme=model / f"scheme_{name}.yaml",
                adjust=adjust, cfg=cfg / f"retargeter_cfgs_{name}.yaml")


def build_retargeter(p, adjustments):
    import xacro
    urdf = xacro.process_file(str(p["xacro"]), mappings={"hand_chirality": "right"}).toxml()
    with contextlib.redirect_stdout(io.StringIO()):
        return Retargeter(device="cpu", urdf_string=urdf, hand_scheme=str(p["scheme"]), mano_adjustments=adjustments,
                          retargeter_cfg=str(p["cfg"]))


def record(pose_names, seconds=2.0):
    """{pose: median of the keypoints (22 x 3) over `seconds`} from /ingress/right/mano."""
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray
    rclpy.init()
    node = Node("retargeter_calibrate_camera")
    frames = []
    node.create_subscription(Float32MultiArray, "/ingress/right/mano",
                             lambda m: frames.append(np.array(m.data, dtype=np.float64).reshape(-1, 3)), 10)
    out = {}
    try:
        for name in pose_names:
            text, _ = POSES[name]
            input(f"\n[{name}] {text}\n  Hold it and press Enter ...")
            for k in (3, 2, 1):
                print(f"  {k}", flush=True)
                t = time.time() + 1
                while time.time() < t:
                    rclpy.spin_once(node, timeout_sec=0.05)
            frames.clear()
            t = time.time() + seconds
            while time.time() < t:
                rclpy.spin_once(node, timeout_sec=0.05)
            if len(frames) < 10:
                raise SystemExit(f"  only {len(frames)} frames from /ingress/right/mano: is the camera node running and "
                                 "your right hand (green) in view?")
            out[name] = np.median(np.stack(frames), axis=0)
            print(f"  recorded {len(frames)} frames")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return out


def target_angles(r, name):
    q = np.zeros(len(r.tendon_names))
    for joint, deg in POSES[name][1].items():
        i = r.tendon_names.index(joint)
        q[i] = np.clip(deg, r.gc_limits_lower[i], r.gc_limits_upper[i])
    return q


def robot_tips(r, q_deg):
    """The 4 fingertips (4 x 3) in the retargeter's model frame, for joint angles q_deg (tendon order)."""
    with torch.no_grad():
        T = r.chain.forward_kinematics(r.joint_map @ torch.tensor(np.radians(q_deg), dtype=torch.float32),
                                       frame_indices=r.frames_we_care_about)
        return np.array([transform_from_anchor(T, r.finger_to_tip[f], r.anchor_name).transform_points(r.root).numpy()[0]
                         for f in FINGERS])


def robot_knuckles(r):
    """The centre each fingertip turns about when its MCP joint moves (4 x 3): the robot's knuckle. The finger's base
    frame (finger_to_base) is not on that axis (~9 mm off on the baby hand)."""
    out = []
    for i, f in enumerate(FINGERS):
        tips = []
        for a in (0.0, 30.0, 60.0, 90.0):
            q = np.zeros(len(r.tendon_names))
            q[r.tendon_names.index(f"{f}_mcp")] = a
            tips.append(robot_tips(r, q)[i])
        tips = np.array(tips)
        # sphere through the points, restricted to their plane: least squares centre of the circle
        normal = np.linalg.svd(tips - tips.mean(0))[2][2]
        A = np.c_[2 * tips, np.ones(len(tips))]
        A = np.vstack([A, np.r_[normal, 0.0]])
        b = np.r_[(tips ** 2).sum(1), normal @ tips.mean(0)]
        out.append(np.linalg.lstsq(A, b, rcond=None)[0][:3])
    return np.array(out)


def robot_points(r, q_deg, knuckles):
    """(4 fingers x [knuckle, tip]) x 3 in the model frame; the knuckles do not move with the finger joints."""
    tips = robot_tips(r, q_deg)
    return np.array([p for k, t in zip(knuckles, tips) for p in (k, t)])


N_THETA = 9 + 4 + 12  # 'all' [t(3), rot(3), scale(3)], per-finger length (4), per-finger translation (4 x 3)


def human_points(r, local, theta):
    """The human's knuckles and fingertips after the adjustment theta: 'all', then per finger a uniform scale about
    the knuckle and a translation (no per-finger rotation), in the model frame, as Retargeter.adjust_mano_fingers +
    retarget() compute them."""
    t, rot, s = theta[:3], theta[3:6], theta[6:9]
    lengths, shifts = theta[9:13], theta[13:25].reshape(4, 3)
    p = (local * s + t) @ Rotation.from_euler("xyz", rot).as_matrix().T
    out = []
    for f, k, d in zip(FINGERS, lengths, shifts):
        base, tip = MANO_IDX[f]
        out += [p[base] + d, p[base] + k * (p[tip] - p[base]) + d]
    return np.array(out) @ r.model_rotation.T + r.model_center


def converged_angles(r, adjustments, kp, steps=150):
    r.mano_adjustments = adjustments
    r.clean()
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(steps):
            q, _ = r.retarget(kp, {})
    return np.asarray(q)


def report(r, title, adjustments, poses):
    print(f"\n{title}: robot finger angles after convergence (deg), target in brackets")
    for name, kp in poses.items():
        q, tgt = converged_angles(r, adjustments, kp), target_angles(r, name)
        cells = [f"{j}={q[r.tendon_names.index(j)]:4.0f} [{tgt[r.tendon_names.index(j)]:.0f}]"
                 for f in FINGERS for j in (f"{f}_mcp", f"{f}_pip")]
        err = np.mean([abs(q[r.tendon_names.index(j)] - tgt[r.tendon_names.index(j)])
                       for f in FINGERS for j in (f"{f}_mcp", f"{f}_pip")])
        print(f"  {name:5s} mean |error| {err:4.1f} deg: " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand", default="baby", choices=["baby", "v2"])
    ap.add_argument("--poses", nargs="+", default=list(POSES), choices=list(POSES))
    ap.add_argument("--from-json", help="refit from saved poses instead of recording")
    ap.add_argument("--dry-run", action="store_true", help="fit and report, but do not write the YAML")
    args = ap.parse_args()

    p = paths(args.hand)
    old = yaml.safe_load(p["adjust"].read_text())
    if args.from_json:
        poses = {k: np.array(v) for k, v in json.loads(Path(args.from_json).read_text()).items()}
    else:
        poses = record(args.poses)
        out = Path.home() / ".cache" / "rwr_retarget_calib" / f"{args.hand}_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({k: v.tolist() for k, v in poses.items()}))
        print(f"\nposes saved to {out} (refit with --from-json)")

    r = build_retargeter(p, copy.deepcopy(old))
    base = copy.deepcopy(old)
    for f in ["thumb"] + FINGERS:
        base[f] = {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}

    locals_ = {n: retarget_utils.normalize_points_to_hands_local(kp)[0] for n, kp in poses.items()}
    knuckles = robot_knuckles(r)
    targets = {n: robot_points(r, target_angles(r, n), knuckles) for n in poses}

    def residuals(theta):
        res = [(human_points(r, locals_[n], theta) - targets[n]).ravel() for n in poses]
        return np.concatenate(res + [ROT_REG * theta[3:6], SHIFT_REG * theta[13:25]])

    a = old.get("all", {})
    theta0 = np.concatenate([a.get("translation", [0, 0, 0]), a.get("rotation", [0, 0, 0]), a.get("scale", [1, 1, 1]),
                             [1.0] * 4, [0.0] * 12])
    lo = np.array([-0.05] * 3 + [-0.6] * 3 + [0.2] * 3 + [0.6] * 4 + [-0.02] * 12)
    hi = np.array([0.05] * 3 + [0.6] * 3 + [1.5] * 3 + [1.6] * 4 + [0.02] * 12)
    fit = least_squares(residuals, np.clip(theta0, lo, hi), bounds=(lo, hi))
    rms = lambda th: 1000 * np.sqrt(np.mean(residuals(th)[:-15] ** 2))
    print(f"\nknuckle/fingertip mismatch (RMS): before {rms(theta0):.1f} mm -> after {rms(fit.x):.1f} mm")

    new = copy.deepcopy(base)
    new["all"] = {"translation": np.round(fit.x[:3], 4).tolist(), "rotation": np.round(fit.x[3:6], 3).tolist(),
                  "scale": np.round(fit.x[6:9], 3).tolist()}
    for f, k, d in zip(FINGERS, fit.x[9:13], fit.x[13:25].reshape(4, 3)):
        new[f]["scale"] = [round(float(k), 3)] * 3
        new[f]["translation"] = np.round(d, 4).tolist()
    print("new 'all':", new["all"])
    print("finger length factors:", {f: new[f]["scale"][0] for f in FINGERS})
    print("finger shifts (mm):", {f: np.round(np.array(new[f]["translation"]) * 1000, 1).tolist() for f in FINGERS})
    report(r, "before (current file)", old, poses)
    report(r, "after (fitted)", new, poses)

    if args.dry_run:
        return
    backup = p["adjust"].with_name(p["adjust"].name + f".bak-{datetime.now():%Y%m%d_%H%M%S}")
    shutil.copy2(p["adjust"], backup)
    header = (f"# MANO -> URDF alignment for orcahand_{args.hand} (right hand), fitted for camera (MediaPipe) teleop by\n"
              f"# src/retargeter/retargeter_calibrate_camera.py on {datetime.now():%Y-%m-%d %H:%M} from the poses "
              f"{', '.join(poses)}.\n# The previous version: {backup.name}\n")
    p["adjust"].write_text(header + yaml.safe_dump(new, sort_keys=False, default_flow_style=None))
    installed = Path(p["adjust"].as_posix().replace("/src/rwr_system/experiments/", "/install/experiments/share/experiments/"))
    print(f"\nwrote {p['adjust']} (backup {backup.name}); the running helper reloads it")
    if not installed.exists():
        print("  not installed yet: run `colcon build --symlink-install --packages-select experiments` and restart the launch")


if __name__ == "__main__":
    main()
