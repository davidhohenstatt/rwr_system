#!/usr/bin/env python3
"""Fit the joint-angle mapping (angle_mapping_orcahand_<hand>_webcam.yaml, for retarget_mode:=angles) to recorded
sessions (record_session.py).

Per joint the robot gets q = gain * (raw - offset), raw = the human angle measured by AngleRetargeter
(src/retargeter/angle_retargeter.py). From the median of each maneuver:
  - finger mcp and pip: least-squares line through (raw, target) of flat, flat_end, table (mcp 90, pip 0),
    hook (mcp 0, pip 90) and fist (mcp 90, pip 90);
  - finger abd: offset = the flat hand's value, gain 1;
  - thumb: offset and gain of its 4 joints so the robot thumb tip meets the fingertip in the pinches (robot
    fingertips from the fitted finger angles), with the flat hand's thumb as the start and regularisation to it.

    python src/rwr_system/experiments/teleop_camera/fit_angles.py teleop_sessions/<time> [<time2> ...] [--write]
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "src" / "retargeter"))

import replay_session as rs  # noqa: E402
from contact_depth_fix import fix_pinch_depth  # noqa: E402
from faive_system.src.retargeter.angle_retargeter import AngleRetargeter, FINGERS  # noqa: E402

LINE_POSES = {"flat": (0, 0), "flat_end": (0, 0), "table": (90, 0), "hook": (0, 90), "fist": (90, 90)}  # (mcp, pip)
THUMB = ["thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip"]
GAIN_RANGE = (0.5, 2.5)
REG_THUMB = 0.02  # m per (deg / 100) of thumb offset change and per unit of gain change


def session_raw(a, path):
    """(labels, raw angles per frame) of one session, with the pinch depth fix unless it was applied live."""
    d, meta = rs.load_session(path)
    fixed_live = str(meta.get("camera_pinch_depth_fix")).lower() == "true"
    raw = np.array([a.raw_angles(k if fixed_live else fix_pinch_depth(k)[0]) for k in d["mano"]])
    return d["label_mano"], raw


def held(labels, name):
    """Frames of the held part of a maneuver (the first quarter is the transition into it)."""
    idx = np.where(labels == name)[0]
    return idx[len(idx) // 4:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--hand", default="baby")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    _, meta = rs.load_session(args.sessions[-1])
    r = rs.build(args.hand, meta["mano_adjustments_contents"], meta["retargeter_cfg_contents"])
    a = AngleRetargeter(r)
    n = a.names
    data = [session_raw(a, s) for s in args.sessions]

    def medians(name):
        return [np.median(raw[held(lab, name)], axis=0) for lab, raw in data if len(held(lab, name)) >= 10]

    offset, gain = np.zeros(len(n)), np.ones(len(n))
    for f in FINGERS:
        for k, j in enumerate(("mcp", "pip")):
            i = n.index(f"{f}_{j}")
            x, y = [], []
            for pose, tgt in LINE_POSES.items():
                for m in medians(pose):
                    x.append(m[i])
                    y.append(tgt[k])
            g, c = np.polyfit(x, y, 1)  # y = g x + c = g (x - offset)
            gain[i] = float(np.clip(g, *GAIN_RANGE))
            offset[i] = float(np.mean(np.array(x) - np.array(y) / gain[i]))
        i = n.index(f"{f}_abd")
        offset[i] = float(np.median([m[i] for m in medians("flat") + medians("flat_end")]))
    flat = np.median(medians("flat") + medians("flat_end"), axis=0)

    pinches = [(f, m) for f in FINGERS for m in medians(f"pinch_{f}")]
    ti = [n.index(j) for j in THUMB]
    th0 = np.r_[np.zeros(4), np.ones(4)]  # thumb offset change from the start, thumb gains

    def mapped(raw, theta):
        off, g = offset.copy(), gain.copy()
        off[ti] = start_offset + theta[:4]
        g[ti] = theta[4:]
        return np.clip(g * (raw - off), a.lower, a.upper)

    # the start: the flat hand's thumb angles map to the robot's zero (cmc/abd: no offset, the direction table
    # already gives robot angles)
    start_offset = np.array([0.0, 0.0, flat[n.index("thumb_mcp")], flat[n.index("thumb_dip")]])

    def residuals(theta):
        q = np.array([mapped(m, theta) for _, m in pinches])
        tips = a.tips(q)
        res = [tips[k, 0] - tips[k, 1 + FINGERS.index(f)] for k, (f, _) in enumerate(pinches)]
        res.append(REG_THUMB * np.r_[theta[:4] / 100.0, theta[4:] - 1.0])
        return np.concatenate(res)

    lo = np.r_[[-40.0] * 4, [GAIN_RANGE[0]] * 4]
    hi = np.r_[[40.0] * 4, [GAIN_RANGE[1]] * 4]
    fit = least_squares(residuals, th0, bounds=(lo, hi), diff_step=1e-2)
    offset[ti] = start_offset + fit.x[:4]
    gain[ti] = fit.x[4:]

    mapping = {"pip_dip_weight": 0.0, "pinch_assist": True, "pinch_d_full": 0.010, "pinch_d_none": 0.022,
               "thumb_refine": True, "refine_reg_finger": 0.005, "refine_weight_pow": 3.0, "refine_nearest_boost": 4.0,
               "joints": {j: {"offset": round(float(offset[i]), 1), "gain": round(float(gain[i]), 3)}
                          for i, j in enumerate(n) if j != "wrist"}}
    a.set_mapping(mapping)

    print("robot angles (deg) from the median of each maneuver, all sessions")
    print(f"{'':14s}" + "".join(f"{x[:9]:>10s}" for x in n[1:]))
    names = list(dict.fromkeys(l for lab, _ in data for l in lab if l))
    for name in names:
        rows = []
        for lab, raw in data:
            idx = held(lab, name)
            if len(idx) < 10:
                continue
            q = np.clip(a.gain * (raw[idx] - a.offset), a.lower, a.upper)
            if name.startswith("curl_"):  # the curl may come slowly: its most curled 25 %
                f = name[5:]
                c = q[:, n.index(f"{f}_mcp")] + q[:, n.index(f"{f}_pip")]
                q = q[c >= np.percentile(c, 75)]
            rows.append(np.median(q, axis=0))
        if rows:
            print(f"{name:14s}" + "".join(f"{x:10.0f}" for x in np.mean(rows, axis=0)[1:]))
    print("\npinches: robot thumb tip to fingertip (mm), from the median pose")
    for f, m in pinches:
        t = a.tips(np.clip(a.gain * (m - a.offset), a.lower, a.upper))[0]
        print(f"  pinch_{f:7s} {np.linalg.norm(t[0] - t[1 + FINGERS.index(f)]) * 1000:5.1f}")

    text = yaml.safe_dump(mapping, sort_keys=False, default_flow_style=None)
    proposal = Path(args.sessions[-1]) / "fitted_angle_mapping.yaml"
    proposal.write_text(text)
    print(f"\nsaved as {proposal}")
    if args.write:
        out = REPO / "experiments" / "cfgs" / "retargeter" / f"angle_mapping_orcahand_{args.hand}_webcam.yaml"
        header = (f"# joint-angle mapping (retarget_mode:=angles), q = gain * (raw - offset) in deg; fitted by "
                  f"experiments/teleop_camera/fit_angles.py on {', '.join(Path(s).name for s in args.sessions)} "
                  f"({datetime.now():%Y-%m-%d %H:%M})")
        if out.exists():
            backup = out.with_name(out.name + f".bak-{datetime.now():%Y%m%d_%H%M%S}")
            shutil.copy2(out, backup)
            header += f"; previous: {backup.name}"
        out.write_text(header + "\n" + text)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
