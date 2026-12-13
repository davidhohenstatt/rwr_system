#!/usr/bin/env python3
"""Replay a recorded camera-teleop session (record_session.py) offline through the retargeter, with other settings,
to compare mappings on the same hand data.

The replay runs like retargeter_node: one retarget() call (2 optimiser steps, warm start) per camera frame, then the
node's smoothing q = a * q_new + (1 - a) * q_old.

    python src/rwr_system/experiments/teleop_camera/replay_session.py teleop_sessions/<time>
    python ... --adjustments <mano_adjustment.yaml> --cfg <retargeter_cfgs.yaml> --pinch-fix

--pinch-fix applies contact_depth_fix to the recorded camera points. Sessions recorded from 12 Dec 19:15 on already
have it (mediapipe_node parameter pinch_depth_fix, default on; meta.json camera_pinch_depth_fix); applying it twice
only adds a little for partial contacts; leave it off for those sessions.

Prints per maneuver: thumb-to-fingertip distances (camera / robot) for the pinches, and the finger angles (median
over the held part; for the curl_* maneuvers the most curled 25 %, since the curl may come slowly).
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src" / "ingress" / "webcam"))

from faive_system.src.retargeter.retargeter import Retargeter, transform_from_anchor  # noqa: E402
from contact_depth_fix import fix_pinch_depth  # noqa: E402

FINGERS5 = ["thumb", "index", "middle", "ring", "pinky"]
TIP = {"thumb": 5, "index": 9, "middle": 13, "ring": 17, "pinky": 21}
CFG_DIR = REPO / "experiments" / "cfgs" / "retargeter"


def load_session(path):
    path = Path(path)
    d = np.load(path / "session.npz")
    meta = yaml.safe_load((path / "meta.json").read_text())
    return d, meta


def build(hand, adjustments, cfg):
    import xacro
    model = REPO / "src" / "viz" / "models" / f"orcahand_{hand}"
    urdf = xacro.process_file(str(model / f"orcahand_{hand}.urdf.xacro"), mappings={"hand_chirality": "right"}).toxml()
    with contextlib.redirect_stdout(io.StringIO()):
        return Retargeter(device="cpu", urdf_string=urdf, hand_scheme=str(model / f"scheme_orcahand_{hand}.yaml"),
                          mano_adjustments=adjustments, retargeter_cfg=cfg)


def fingertips(r, q_deg):
    """(N, 5, 3) robot fingertips in the palm frame for joint angles (N, 17) in degrees."""
    out = np.zeros((len(q_deg), 5, 3))
    with torch.no_grad():
        for i in range(0, len(q_deg), 512):
            qb = torch.tensor(np.radians(q_deg[i:i + 512]), dtype=torch.float32)
            T = r.chain.forward_kinematics(qb @ r.joint_map.T, frame_indices=r.frames_we_care_about)
            for j, f in enumerate(FINGERS5):
                out[i:i + 512, j] = transform_from_anchor(T, r.finger_to_tip[f], r.anchor_name).transform_points(
                    r.root).numpy().reshape(-1, 3)
    return out


def replay(r, mano, alpha=0.7, pinch_fix=False, calls_per_frame=1, one_euro=None, t=None, max_dz=None):
    """Commanded angles (N, 17) for each camera frame, as retargeter_node would produce them. r: a Retargeter or an
    AngleRetargeter (retarget_mode angles)."""
    if hasattr(r, "clean"):
        r.clean()
    n = len(r.tendon_names) if hasattr(r, "tendon_names") else len(r.names)
    q_smooth = np.zeros(n)
    out = np.zeros((len(mano), n))
    with contextlib.redirect_stdout(io.StringIO()):
        for i, kp in enumerate(mano):
            kp = kp.astype(np.float64)
            if pinch_fix:
                kp = (fix_pinch_depth(kp) if max_dz is None else fix_pinch_depth(kp, max_dz=max_dz))[0]
            for _ in range(calls_per_frame):
                q, _ = r.retarget(kp, {})
            if one_euro is not None:  # the node's retarget/filter one_euro, on the camera frame times t
                q_smooth = one_euro(q, t[i])
            else:
                q_smooth = alpha * np.asarray(q) + (1 - alpha) * q_smooth
            out[i] = q_smooth
    return out


def evaluate(r, mano, labels, q, pinch_fix=False):
    """{maneuver: metrics}: pinch distances (camera, robot) and finger angles."""
    tips = fingertips(r, q)
    res = {}
    names = r.tendon_names
    for m in dict.fromkeys(labels):
        if not m:
            continue
        s = labels == m
        if m.startswith("curl_"):
            f = m.split("_")[1]
            curl = q[:, names.index(f"{f}_mcp")] + q[:, names.index(f"{f}_pip")]
            s = s & (curl >= np.quantile(curl[s], 0.75))
        cam = np.array([fix_pinch_depth(k)[0] if pinch_fix else k for k in mano[s]])
        entry = {"angles": dict(zip(names, np.median(q[s], axis=0)))}
        if m.startswith("pinch_") and m != "pinch_sequence":
            f = m.split("_")[1]
            entry["cam_mm"] = float(np.median(np.linalg.norm(cam[:, TIP["thumb"]] - cam[:, TIP[f]], axis=1)) * 1000)
            entry["robot_mm"] = float(np.median(np.linalg.norm(tips[s, 0] - tips[s, FINGERS5.index(f)], axis=1)) * 1000)
        res[m] = entry
    return res


def print_report(res, names):
    print("pinches: thumb tip to fingertip (mm)       camera   robot")
    for m, e in res.items():
        if "robot_mm" in e:
            print(f"  {m:15s}                          {e['cam_mm']:7.1f} {e['robot_mm']:7.1f}")
    cols = [n for n in names if n != "wrist"]
    print("\nfinger angles (deg; curl_*: the most curled 25 %)")
    print(f"  {'maneuver':15s} " + " ".join(f"{c.replace('_', ' ')[:9]:>9s}" for c in cols))
    for m, e in res.items():
        print(f"  {m:15s} " + " ".join(f"{e['angles'][c]:9.0f}" for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--hand", default="baby")
    ap.add_argument("--adjustments", help="default: the file the session was recorded with (its copy in meta.json)")
    ap.add_argument("--cfg", help="default: the session's retargeter cfg")
    ap.add_argument("--pinch-fix", action="store_true", help="apply contact_depth_fix to the camera points")
    ap.add_argument("--alpha", type=float, default=0.7, help="the node's smoothing (retarget/joint_angle_mea)")
    ap.add_argument("--mode", choices=["fingertips", "angles"], default="fingertips",
                    help="the retargeter: fingertip-position optimisation, or joint-angle copying (AngleRetargeter)")
    ap.add_argument("--angle-mapping", help="angles mode: default cfgs/retargeter/angle_mapping_orcahand_<hand>_webcam.yaml")
    ap.add_argument("--one-euro", nargs=2, type=float, metavar=("MIN_CUTOFF", "BETA"),
                    help="smooth with the One Euro filter (retarget/filter one_euro) instead of the EMA --alpha")
    ap.add_argument("--no-pinch-assist", action="store_true", help="angles mode: pure angle copying")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="angles mode: override mapping options, e.g. thumb_refine=true")
    ap.add_argument("--max-dz", type=float, help="--pinch-fix: depth difference kept (contact_depth_fix max_dz)")
    args = ap.parse_args()

    d, meta = load_session(args.session)
    adjustments = yaml.safe_load(Path(args.adjustments).read_text()) if args.adjustments \
        else meta["mano_adjustments_contents"]
    cfg = yaml.safe_load(Path(args.cfg).read_text()) if args.cfg else meta["retargeter_cfg_contents"]
    r = build(args.hand, adjustments, cfg)
    solver = r
    if args.mode == "angles":
        from faive_system.src.retargeter.angle_retargeter import AngleRetargeter
        mapping = yaml.safe_load(Path(args.angle_mapping or CFG_DIR / f"angle_mapping_orcahand_{args.hand}_webcam.yaml")
                                 .read_text())
        if args.no_pinch_assist:
            mapping["pinch_assist"] = False
        for kv in args.set:
            k, v = kv.split("=", 1)
            mapping[k] = yaml.safe_load(v)
        solver = AngleRetargeter(r, mapping)
    one_euro = None
    if args.one_euro:
        from faive_system.src.retargeter.one_euro import OneEuroFilter
        one_euro = OneEuroFilter(*args.one_euro)
    q = replay(solver, d["mano"], args.alpha, args.pinch_fix, one_euro=one_euro, t=d["mano_t"], max_dz=args.max_dz)
    print_report(evaluate(r, d["mano"], d["label_mano"], q, args.pinch_fix), r.tendon_names)


if __name__ == "__main__":
    main()
