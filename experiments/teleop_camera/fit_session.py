#!/usr/bin/env python3
"""Fit the camera's MANO adjustments (mano_adjustment_<hand>_webcam.yaml) to a recorded session (record_session.py).

What the fit asks for (least squares on the per-maneuver median keypoints, depth-fixed with contact_depth_fix):
  - shape: in flat (flat, flat_end, flat_tilted), table, hook and fist, the adjusted knuckles and fingertips lie on the
    robot's knuckles (the MCP rotation centres) and fingertips at the known angles of that pose;
  - pinches: in pinch_<finger>, the adjusted thumb tip meets the adjusted fingertip (the robot can reach every
    fingertip with its thumb, so the retargeter can follow).
  - thumb: in the other poses (THUMB_POSES) the adjusted thumb tip lies where the robot's thumb tip can reach
    (a sampled grid of the 4 thumb joints); without this, fitting the pinches alone can move the thumb out of reach.
Parameters: 'all' (translation, rotation, scale per axis), per finger a uniform length factor and a translation, and
the same for the thumb. Small regularisation keeps them near identity unless the data needs them.

    python src/rwr_system/experiments/teleop_camera/fit_session.py teleop_sessions/<time>            # report only
    python ... teleop_sessions/<time1> teleop_sessions/<time2>     # fit on several sessions together (generalises better)
    python ... --write          # write mano_adjustment_<hand>_webcam.yaml (the old one is backed up)

Spread and the single-finger curls are not in the fit; check them with replay_session.py.
"""

import argparse
import copy
import itertools
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "src" / "retargeter"))

import replay_session as rs  # noqa: E402
from contact_depth_fix import fix_pinch_depth  # noqa: E402
from faive_system.src.retargeter.utils import retarget_utils  # noqa: E402
from retargeter_calibrate_camera import robot_knuckles, robot_tips  # noqa: E402

FINGERS = ["index", "middle", "ring", "pinky"]
ALL5 = ["thumb"] + FINGERS
ROWS = {"thumb": (2, 5), "index": (6, 9), "middle": (10, 13), "ring": (14, 17), "pinky": (18, 21)}  # (base, tip)
SHAPE_POSES = {
    "flat": {}, "flat_end": {}, "flat_tilted": {},
    "table": {f"{f}_mcp": 90.0 for f in FINGERS},
    "hook": {f"{f}_pip": 90.0 for f in FINGERS},
    "fist": {f"{f}_{j}": 90.0 for f in FINGERS for j in ("mcp", "pip")},
}
THUMB_POSES = ["flat", "flat_end", "flat_tilted", "spread", "table", "hook", "fist", "thumb_out", "thumb_across"]
W_PINCH = 1.0     # weight of a pinch residual relative to a shape residual (both in m)
W_THUMB = 1.0     # weight of the thumb tip's distance to what the robot thumb can reach, in THUMB_POSES
REG = dict(rot=0.02, shift=0.3, length=0.01)


def unpack(theta):
    t, rot, s = theta[0:3], theta[3:6], theta[6:9]
    lengths = dict(zip(ALL5, theta[9:14]))
    shifts = dict(zip(ALL5, theta[14:29].reshape(5, 3)))
    return t, rot, s, lengths, shifts


def to_adjustments(theta, base):
    t, rot, s, lengths, shifts = unpack(theta)
    adj = copy.deepcopy(base)
    adj["all"] = {"translation": np.round(t, 4).tolist(), "rotation": np.round(rot, 3).tolist(),
                  "scale": np.round(s, 3).tolist()}
    for f in ALL5:
        adj[f] = {"translation": np.round(shifts[f], 4).tolist(), "rotation": [0.0, 0.0, 0.0],
                  "scale": [round(float(lengths[f]), 3)] * 3}
    return adj


def adjusted(r, local, theta):
    """All 22 points after the adjustment theta, in the model frame (as Retargeter.adjust_mano_fingers + retarget())."""
    t, rot, s, lengths, shifts = unpack(theta)
    p = (local * s + t) @ Rotation.from_euler("xyz", rot).as_matrix().T
    out = p.copy()
    for f in ALL5:
        b, e = ROWS[f]
        out[b:e + 1] = p[b] + lengths[f] * (p[b:e + 1] - p[b]) + shifts[f]
    return out @ r.model_rotation.T + r.model_center


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--hand", default="baby")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    sessions = [(Path(s).name, *rs.load_session(s)) for s in args.sessions]
    adj0 = sessions[-1][2]["mano_adjustments_contents"]  # start from the newest session's adjustments
    r = rs.build(args.hand, adj0, sessions[-1][2]["retargeter_cfg_contents"])
    knuckles = robot_knuckles(r)
    shape, pinch, thumb = {}, {}, {}  # keys "<session>/<maneuver>"; pinch values (finger, points)
    for tag, d, meta in sessions:
        labels, mano = d["label_mano"], d["mano"]
        fixed_live = str(meta.get("camera_pinch_depth_fix")).lower() == "true"

        def median_pose(name):
            s = labels == name
            if s.sum() < 10:
                return None
            kp = np.median(mano[s], axis=0)
            return retarget_utils.normalize_points_to_hands_local(kp if fixed_live else fix_pinch_depth(kp)[0])[0]

        for name, angles in SHAPE_POSES.items():
            local = median_pose(name)
            if local is None:
                continue
            q = np.zeros(len(r.tendon_names))
            for j, a in angles.items():
                i = r.tendon_names.index(j)
                q[i] = np.clip(a, r.gc_limits_lower[i], r.gc_limits_upper[i])
            shape[f"{tag}/{name}"] = (local, np.array([p for k, t in zip(knuckles, robot_tips(r, q)) for p in (k, t)]))
        for f in FINGERS:
            local = median_pose(f"pinch_{f}")
            if local is not None:
                pinch[f"{tag}/pinch_{f}"] = (f, local)
        for name in THUMB_POSES:
            local = median_pose(name)
            if local is not None:
                thumb[f"{tag}/{name}"] = local
    ti = [r.tendon_names.index(j) for j in ("thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip")]
    grid = list(itertools.product(*[np.linspace(r.gc_limits_lower[i], r.gc_limits_upper[i], 9) for i in ti]))
    Q = np.zeros((len(grid), len(r.tendon_names)))
    Q[:, ti] = grid
    reach = rs.fingertips(r, Q)[:, 0]
    reach_tree = cKDTree(reach)
    print(f"fit on: shape {list(shape)}, pinches {list(pinch)}, thumb reach {list(thumb)}")

    def thumb_gap(p):
        return p[ROWS["thumb"][1]] - reach[reach_tree.query(p[ROWS["thumb"][1]])[1]]

    def residuals(theta):
        res = []
        for local, tgt in shape.values():
            p = adjusted(r, local, theta)
            res.append((np.array([p[ROWS[f][k]] for f in FINGERS for k in (0, 1)]) - tgt).ravel())
        for f, local in pinch.values():
            p = adjusted(r, local, theta)
            res.append(W_PINCH * (p[ROWS["thumb"][1]] - p[ROWS[f][1]]))
        for local in thumb.values():
            res.append(W_THUMB * thumb_gap(adjusted(r, local, theta)))
        _, rot, _, lengths, shifts = unpack(theta)
        res += [REG["rot"] * rot, REG["shift"] * np.ravel(list(shifts.values())),
                REG["length"] * (np.array(list(lengths.values())) - 1.0)]
        return np.concatenate(res)

    a = adj0["all"]
    theta0 = np.concatenate([a["translation"], a["rotation"], a["scale"],
                             [adj0.get(f, {}).get("scale", [1.0])[0] for f in ALL5],
                             np.ravel([adj0.get(f, {}).get("translation", [0, 0, 0]) for f in ALL5])])
    lo = np.r_[[-0.05] * 3, [-0.6] * 3, [0.15] * 3, [0.5] * 5, [-0.03] * 15]
    hi = np.r_[[0.05] * 3, [0.6] * 3, [1.5] * 3, [2.5] * 5, [0.03] * 15]
    fit = least_squares(residuals, np.clip(theta0, lo, hi), bounds=(lo, hi))

    def report(theta, title):
        print(f"\n{title}")
        for name, (local, tgt) in shape.items():
            p = adjusted(r, local, theta)
            e = np.linalg.norm(np.array([p[ROWS[f][k]] for f in FINGERS for k in (0, 1)]) - tgt, axis=1) * 1000
            print(f"  {name:28s} knuckle err {np.round(e[0::2], 1)} mm, tip err {np.round(e[1::2], 1)} mm")
        for name, (f, local) in pinch.items():
            p = adjusted(r, local, theta)
            print(f"  {name:28s} adjusted thumb tip to fingertip {np.linalg.norm(p[5] - p[ROWS[f][1]]) * 1000:5.1f} mm")
        gaps = {n: np.linalg.norm(thumb_gap(adjusted(r, l, theta))) * 1000 for n, l in thumb.items()}
        print("  thumb tip out of the robot thumb's reach (mm): " + ", ".join(f"{n} {g:.1f}" for n, g in gaps.items()))

    report(theta0, "before (the recorded session's adjustments)")
    report(fit.x, "after the fit")
    new = to_adjustments(fit.x, adj0)
    print("\nnew adjustments:", yaml.safe_dump(new, sort_keys=False, default_flow_style=None))
    out = REPO / "experiments" / "cfgs" / "retargeter" / f"mano_adjustment_orcahand_{args.hand}_webcam.yaml"
    proposal = Path(args.sessions[-1]) / "fitted_adjustments.yaml"
    proposal.write_text(yaml.safe_dump(new, sort_keys=False, default_flow_style=None))
    print(f"saved as {proposal} (try it: replay_session.py --adjustments {proposal})")
    if args.write:
        backup = out.with_name(out.name + f".bak-{datetime.now():%Y%m%d_%H%M%S}")
        shutil.copy2(out, backup)
        out.write_text(f"# fitted by experiments/teleop_camera/fit_session.py on {', '.join(t for t, _, _ in sessions)} "
                       f"({datetime.now():%Y-%m-%d %H:%M}); previous: {backup.name}\n"
                       + yaml.safe_dump(new, sort_keys=False, default_flow_style=None))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
