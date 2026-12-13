#!/usr/bin/env python3
"""Simulated test of the camera retargeters with a synthetic human hand whose joint angles are known (synth_hand.py).

Each test pose goes through the live pipeline: the 22 points in a camera frame (with landmark noise), the pinch
depth fix (mediapipe_node), then the retargeter as retargeter_node runs it (fingertips: 4 calls of 2 optimiser steps
per 25 ms camera frame, warm-started from the previous pose; angles: 1 call) and the One Euro filter. The robot's
joint angles and fingertips (forward kinematics) are compared with the human's:
  - joints: robot finger mcp / pip / abd against the human's (single-finger curls and whole-hand poses);
  - tips: distances between every pair of fingertips, robot against human x s (s = robot / human finger length);
  - pinches: robot thumb tip to fingertip when the human pinches (contact: landmarks 7 mm apart), and when the human
    thumb is 15 / 25 / 40 mm from the fingertip (the robot should not touch then: false contacts).

The calibrations (MANO adjustments for fingertips, the angle mapping for angles) are either the deployed files
(--calib deployed) or fitted to a synthetic calibration session (--calib synthetic, default: written to --out, fitted
with fit_session.py / fit_angles.py as for a real session), so the test checks the whole procedure.

    python src/rwr_system/experiments/teleop_camera/sim_eval.py [--modes fingertips angles] [--calib synthetic]
        [--adjustments FILE] [--mapping FILE] [--cfg FILE] [--noise 0.0015 --depth-noise 0.004] [--plot]
"""

import argparse
import contextlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "src" / "ingress" / "webcam"))

import replay_session as rs  # noqa: E402
import synth_hand as sh  # noqa: E402
from contact_depth_fix import fix_pinch_depth  # noqa: E402
from faive_system.src.retargeter.retargeter import transform_from_anchor  # noqa: E402
from faive_system.src.retargeter.utils import retarget_utils  # noqa: E402
from faive_system.src.retargeter.angle_retargeter import AngleRetargeter  # noqa: E402
from faive_system.src.retargeter.one_euro import OneEuroFilter  # noqa: E402

FINGERS = sh.FINGERS
ALL5 = ["thumb"] + FINGERS
TIP = {f: sh.BASE[f] + 3 for f in ALL5}
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
CFG = REPO / "experiments" / "cfgs" / "retargeter"
FRAME_DT = 0.025
CONTACT_ROBOT = 0.004  # m: robot tips this close touch (the tip frames sit on the pads)


# test poses ------------------------------------------------------------------------------------------------------
relaxed = sh.relaxed


def test_poses(h, rng):
    """[(name, category, pose, info)]; info: pinch finger and human gap for pinch poses."""
    T = []
    rest_thumb = (0.0, 10.0, 10.0, 10.0)
    for f in FINGERS:
        for mcp, pip in [(30, 0), (60, 0), (90, 0), (0, 45), (0, 90), (45, 45), (90, 90)]:
            p = {g: sh.finger() for g in FINGERS}
            p[f] = sh.finger(0, mcp, pip)
            p["thumb"] = rest_thumb
            T.append((f"curl_{f}_{mcp}_{pip}", "curl", p, {}))
    T.append(("flat", "hand", {"thumb": rest_thumb}, {}))
    T.append(("spread", "hand", {**sh.all_fingers(spread=15), "thumb": (-10, 5, 0, 0)}, {}))
    T.append(("table", "hand", {**sh.all_fingers(mcp=90), "thumb": rest_thumb}, {}))
    T.append(("hook", "hand", {**sh.all_fingers(pip=90, dip=70), "thumb": rest_thumb}, {}))
    T.append(("half", "hand", {**sh.all_fingers(mcp=45, pip=45), "thumb": rest_thumb}, {}))
    fist = sh.all_fingers(mcp=88, pip=95, dip=60)
    T.append(("fist", "hand", h.thumb_to(fist, "middle", gap=0.03), {}))
    for f in FINGERS:
        for lvl, extra in enumerate((0, 10, 20)):
            T.append((f"pinch_{f}_{lvl}", "pinch", sh.pinch_pose(h, f, extra), {"finger": f, "gap": sh.CONTACT_GAP}))
        for gap in (0.015, 0.025, 0.040):
            T.append((f"near_{f}_{gap * 1000:.0f}", "near", sh.pinch_pose(h, f, 10, gap=gap), {"finger": f, "gap": gap}))
    T.append(("thumb_out", "thumb", {"thumb": (-12, 0, 0, 0)}, {}))
    T.append(("thumb_across", "thumb", {"thumb": (55, 25, 25, 25)}, {}))
    for k in range(40):
        p = {f: sh.finger(rng.uniform(-10, 10), rng.uniform(0, 90), rng.uniform(0, 100)) for f in FINGERS}
        p["thumb"] = (rng.uniform(-10, 50), rng.uniform(0, 60), rng.uniform(0, 50), rng.uniform(0, 60))
        T.append((f"random_{k}", "random", p, {}))
    return T


def lerp_pose(a, b, w):
    keys = set(a) | set(b)
    z = (0.0, 0.0, 0.0, 0.0)
    return {k: tuple((1 - w) * np.asarray(a.get(k, z)) + w * np.asarray(b.get(k, z))) for k in keys}


def perturb(pose, rng, deg):
    """The pose with every joint angle off by N(0, deg): MediaPipe's error is mostly a consistent hand with somewhat
    wrong angles (bone lengths stay), not independent errors per landmark."""
    if not deg:
        return pose
    out = {k: tuple(np.asarray(v, dtype=float) + rng.normal(0, deg, len(v))) for k, v in pose.items()}
    for f in ALL5:
        out.setdefault(f, tuple(rng.normal(0, deg, 4)))
    return out


def cam_rotation(rng, tilt_deg=8.0):
    return Rotation.from_rotvec(np.radians(tilt_deg) * rng.normal(size=3) / np.sqrt(3)).as_matrix()


# simulation -----------------------------------------------------------------------------------------------------
def build_solver(mode, adjustments, cfg, mapping):
    r = rs.build("baby", adjustments, cfg)
    if mode == "angles":
        return r, AngleRetargeter(r, mapping)
    return r, r


def simulate(solver, h, poses, rng, noise, depth_noise, calls, frames_move=8, frames_hold=40, one_euro=(1.0, 0.01),
             depth_fix=fix_pinch_depth, bias=0.0, depth_bias=0.0, angle_bias=0.0):
    """Run the poses one after the other (a move of frames_move, then a hold); returns per pose the commanded angles
    (median of the last 8 held frames) and the frames needed to settle (mean joint within 3 deg of that)."""
    if hasattr(solver, "clean"):
        solver.clean()
    filt = OneEuroFilter(*one_euro) if one_euro else None
    t, prev = 0.0, {}
    Q, settle, tcall, jitter = [], [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        for name, cat, pose, info in poses:
            R = cam_rotation(rng)
            # MediaPipe's error is mostly an offset that stays while the pose stays, plus a little frame noise
            off = rng.normal(0, 1, (22, 3)) * [bias, bias, depth_bias]
            seen = perturb(pose, rng, angle_bias)  # what the camera makes of the pose: a hand with other angles
            if angle_bias and "finger" in info:  # the camera sees a touch (or the gap) clearly: keep it
                seen = h.thumb_to(seen, info["finger"], gap=info["gap"])
            hist = []
            for k in range(frames_move + frames_hold):
                p = lerp_pose(prev, seen, min(1.0, (k + 1) / frames_move))
                kp = h.points(p, R, rng, noise, depth_noise) + off
                kp[0] = kp[1] + (kp[1] - kp[10])
                if depth_fix is not None:
                    kp = depth_fix(kp)[0]
                t0 = time.perf_counter()
                for _ in range(calls):
                    q, _ = solver.retarget(kp, {})
                tcall.append((time.perf_counter() - t0) / calls)
                q = np.asarray(q, dtype=float)
                if filt is not None:
                    q = filt(q, t)
                t += FRAME_DT
                hist.append(q.copy())
            hist = np.array(hist)
            final = np.median(hist[-8:], axis=0)
            sm = np.array([np.median(hist[max(0, i - 4):i + 1], axis=0) for i in range(len(hist))])
            ok = np.mean(np.abs(sm - final), axis=1) < 3.0
            jitter.append(np.mean(np.abs(np.diff(hist[-16:], axis=0))))
            k = len(ok)
            while k > 0 and ok[k - 1]:
                k -= 1
            Q.append(final)
            settle.append(k)
            prev = seen
    return np.array(Q), np.array(settle), float(np.mean(tcall) * 1000), float(np.mean(jitter))


# metrics --------------------------------------------------------------------------------------------------------
def human_tips(r, h, pose):
    """Human fingertips (5 x 3) in the robot's palm-frame orientation (before scaling)."""
    local = retarget_utils.normalize_points_to_hands_local(h.points(pose))[0]
    return local[[TIP[f] for f in ALL5]] @ r.model_rotation.T


def robot_scale(r, h):
    """Robot finger length / human finger length (knuckle to tip, straight), mean over the 4 fingers."""
    sys.path.insert(0, str(REPO / "src" / "retargeter"))
    from retargeter_calibrate_camera import robot_knuckles
    kn = robot_knuckles(r)
    tips = rs.fingertips(r, np.zeros((1, len(r.tendon_names))))[0, 1:]
    rl = np.linalg.norm(tips - kn, axis=1)
    hl = np.array([sum(h.lengths[f]) for f in FINGERS])
    return float(np.mean(rl / hl))


def pair_dists(t):
    return np.array([np.linalg.norm(t[i] - t[j]) for i, j in PAIRS])


def pair_vecs(t):
    return np.array([t[i] - t[j] for i, j in PAIRS])


def evaluate(r, h, poses, Q, s):
    """Tip pairs are compared as changes from the rest pose (robot: all joints 0, human: all joints 0, x s), since
    the robot's palm is wider for its finger length than a human's: a perfect copy of a flat hand would otherwise
    show 20-30 mm errors that only measure the hands' different shapes."""
    n = r.tendon_names
    tips = rs.fingertips(r, Q)
    r0 = rs.fingertips(r, np.zeros((1, len(n))))[0]
    h0 = human_tips(r, h, {}) * s
    rows = []
    for (name, cat, pose, info), q, rt in zip(poses, Q, tips):
        ht = human_tips(r, h, pose) * s
        e = {"name": name, "cat": cat}
        e["pair_err"] = (pair_dists(rt) - pair_dists(r0)) - (pair_dists(ht) - pair_dists(h0))
        # relative tip vectors (direction too), error per pair, also as changes from rest
        e["vec_err"] = np.linalg.norm((pair_vecs(rt) - pair_vecs(r0)) - (pair_vecs(ht) - pair_vecs(h0)), axis=1)
        e["robot_thumb_gaps"] = np.linalg.norm(rt[1:] - rt[0], axis=1)
        e["human_thumb_gaps"] = np.linalg.norm(ht[1:] - ht[0], axis=1) / s
        # the fingers (not the thumb) against the robot at the human's finger angles: Cartesian finger tracking
        qi = np.zeros(len(n))
        for f in FINGERS:
            a = pose.get(f, (0, 0, 0, 0))
            for j, v in zip(("abd", "mcp", "pip"), a[:3]):
                k = n.index(f"{f}_{j}")
                qi[k] = np.clip(v, r.gc_limits_lower[k], r.gc_limits_upper[k])
        e["finger_tip_err"] = np.linalg.norm(rt[1:] - rs.fingertips(r, qi[None])[0, 1:], axis=1)
        if cat in ("curl", "hand"):
            hj = {f: pose.get(f, (0, 0, 0, 0)) for f in FINGERS}
            e["joint_err"] = {f: (q[n.index(f"{f}_mcp")] - hj[f][1], q[n.index(f"{f}_pip")] - hj[f][2],
                                  q[n.index(f"{f}_abd")] - hj[f][0]) for f in FINGERS}
        e.update(info)
        e["q"] = q
        rows.append(e)
    return rows


def summary(rows, s):
    out = {}
    curl = [e for e in rows if e["cat"] == "curl"]
    mcp, pip = [], []
    cross = []
    for e in curl:
        f = e["name"].split("_")[1]
        mcp.append(e["joint_err"][f][0])
        pip.append(e["joint_err"][f][1])
        cross += [abs(x) for g in FINGERS if g != f for x in e["joint_err"][g][:2]]
    out["curl mcp rms"] = np.sqrt(np.mean(np.square(mcp)))
    out["curl pip rms"] = np.sqrt(np.mean(np.square(pip)))
    out["curl other fingers mean |err|"] = np.mean(cross)
    hand = [e for e in rows if e["cat"] == "hand"]
    out["hand poses mcp/pip rms"] = np.sqrt(np.mean([np.square(x[:2]) for e in hand for x in e["joint_err"].values()]))
    ft = np.array([e["finger_tip_err"] for e in rows if e["cat"] in ("curl", "hand", "random")]) * 1000
    out["finger tips vs robot at human angles mm"] = np.sqrt(np.mean(ft ** 2))
    # thumb to fingertip wherever the human thumb is within 40 mm: robot gap against s * (human gap - contact)
    hg = np.concatenate([e["human_thumb_gaps"] for e in rows])
    rg = np.concatenate([e["robot_thumb_gaps"] for e in rows])
    close = hg < 0.040
    tgt = s * np.clip(hg - sh.CONTACT_GAP, 0, None)
    out["thumb gap err rms mm (human < 40 mm)"] = np.sqrt(np.mean((rg[close] - tgt[close]) ** 2)) * 1000
    hc, rc = hg < sh.CONTACT_GAP + 0.003, rg < CONTACT_ROBOT
    out["contact recall (human touch -> robot)"] = np.mean(rc[hc])
    out["false contacts (robot touch, human >= 20 mm)"] = np.sum(rc & (hg >= 0.020))
    out["thumb-finger dist change rms mm"] = np.sqrt(np.mean((np.array([e["pair_err"][:4] for e in rows]) * 1000) ** 2))
    rnd = np.array([e["pair_err"] for e in rows if e["cat"] == "random"]) * 1000
    out["random poses pair dist change rms mm"] = np.sqrt(np.mean(rnd ** 2))
    pin = [e for e in rows if e["cat"] == "pinch"]
    g = np.array([e["robot_thumb_gaps"][FINGERS.index(e["finger"])] for e in pin]) * 1000
    out["pinch gap mm mean"] = g.mean()
    out["pinch gap mm max"] = g.max()
    out["pinch success (<4mm)"] = np.mean(g < CONTACT_ROBOT * 1000)
    wrong = [np.min(np.delete(e["robot_thumb_gaps"], FINGERS.index(e["finger"]))) < CONTACT_ROBOT for e in pin]
    out["pinch wrong-finger contact"] = np.mean(wrong)
    near = [e for e in rows if e["cat"] == "near"]
    gn = np.array([e["robot_thumb_gaps"][FINGERS.index(e["finger"])] for e in near])
    tgt = np.array([s * (e["gap"] - sh.CONTACT_GAP) for e in near])
    out["near gap err rms mm"] = np.sqrt(np.mean((gn - tgt) ** 2)) * 1000
    out["near false contact"] = np.mean(gn < CONTACT_ROBOT)
    return out


def per_finger_table(rows):
    lines = []
    for cat in ("pinch", "near"):
        for f in FINGERS:
            es = [e for e in rows if e["cat"] == cat and e["finger"] == f]
            gaps = " ".join(f"{e['robot_thumb_gaps'][FINGERS.index(f)] * 1000:5.1f}" for e in es)
            hg = " ".join(f"{e['gap'] * 1000:5.0f}" for e in es)
            lines.append(f"  {cat:5s} {f:6s} human gap {hg} -> robot gap {gaps} mm")
    for f in FINGERS:
        es = [e for e in rows if e["cat"] == "curl" and e["name"].split("_")[1] == f]
        lines.append(f"  curl  {f:6s} (mcp,pip) human->robot: " + ", ".join(
            f"{e['name'].split('_')[2]},{e['name'].split('_')[3]}->{e['joint_err'][f][0] + int(e['name'].split('_')[2]):.0f},"
            f"{e['joint_err'][f][1] + int(e['name'].split('_')[3]):.0f}" for e in es))
    for e in rows:
        if e["cat"] in ("hand", "thumb"):
            lines.append(f"  {e['name']:12s} tip pair err (mm) {np.round(e['pair_err'] * 1000, 0)}  q "
                         f"{np.round(e['q'][1:]).astype(int)}")
    return "\n".join(lines)


# synthetic calibration session ------------------------------------------------------------------------------------
CALIB_MANEUVERS = {
    "flat": lambda h: {"thumb": (0, 10, 10, 10)},
    "flat_end": lambda h: {"thumb": (0, 10, 10, 10)},
    "flat_tilted": lambda h: {"thumb": (0, 10, 10, 10)},
    "spread": lambda h: {**sh.all_fingers(spread=15), "thumb": (-10, 5, 0, 0)},
    "fist": lambda h: h.thumb_to(sh.all_fingers(mcp=90, pip=95, dip=60), "middle", gap=0.03),
    "table": lambda h: {**sh.all_fingers(mcp=90), "thumb": (0, 10, 10, 10)},
    "hook": lambda h: {**sh.all_fingers(pip=90, dip=70), "thumb": (0, 10, 10, 10)},
    **{f"pinch_{f}": (lambda f: lambda h: sh.pinch_pose(h, f, 5))(f) for f in FINGERS},
    "thumb_out": lambda h: {"thumb": (-12, 0, 0, 0)},
    "thumb_across": lambda h: {"thumb": (55, 25, 25, 25)},
}


def write_calib_session(h, out, rng, noise, depth_noise, adjustments, cfg, frames=120, bias=0.0, depth_bias=0.0,
                        angle_bias=0.0):
    out.mkdir(parents=True, exist_ok=True)
    mano, labels = [], []
    for name, make in CALIB_MANEUVERS.items():
        pose = make(h)
        R0 = Rotation.from_euler("x", 25, degrees=True).as_matrix() if name == "flat_tilted" else np.eye(3)
        off = rng.normal(0, 1, (22, 3)) * [bias, bias, depth_bias]
        pose = perturb(pose, rng, angle_bias)
        if angle_bias and name.startswith("pinch_"):
            pose = h.thumb_to(pose, name[6:])
        for k in range(frames):
            kp = h.points(pose, R0 @ cam_rotation(rng, 5.0), rng, noise, depth_noise) + off
            kp[0] = kp[1] + (kp[1] - kp[10])
            mano.append(fix_pinch_depth(kp)[0])
            labels.append(name)
    mano = np.array(mano, dtype=np.float32)
    np.savez(out / "session.npz", mano=mano, label_mano=np.array(labels), mano_t=np.arange(len(mano)) * FRAME_DT)
    meta = {"hand": "baby", "synthetic": True, "camera_pinch_depth_fix": "true",
            "mano_adjustments_contents": adjustments, "retargeter_cfg_contents": cfg}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def fit_calibrations(session):
    py = sys.executable
    for script in ("fit_session.py", "fit_angles.py"):
        res = subprocess.run([py, str(HERE.parent / script), str(session)], capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError(res.stderr[-3000:])
    return (yaml.safe_load((session / "fitted_adjustments.yaml").read_text()),
            yaml.safe_load((session / "fitted_angle_mapping.yaml").read_text()))


# plot -------------------------------------------------------------------------------------------------------------
def robot_skeleton(r, q):
    """{finger: (k, 3) points from the palm to the tip} for joint angles q (deg)."""
    chains = {"thumb": ["thumb_tp", "thumb_ap", "thumb_pp", "thumb_dp", "thumb_fingertip"],
              **{f: [f"{f}_ap", f"{f}_pp", f"{f}_fingertip_assembly", f"{f}_fingertip"] for f in FINGERS}}
    with torch.no_grad():
        T = r.chain.forward_kinematics(torch.tensor(np.radians(q), dtype=torch.float32) @ r.joint_map.T)
        return {f: np.array([transform_from_anchor(T, n, r.anchor_name).transform_points(r.root).numpy()[0]
                             for n in names]) for f, names in chains.items()}


def plot(r, h, s, poses, results, path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [p for p in poses if p[0] in names]
    col = {"thumb": "r", "index": "g", "middle": "b", "ring": "m", "pinky": "c"}
    nrow = len(results)
    fig = plt.figure(figsize=(2.6 * len(sel), 2.8 * nrow * 2))
    for m, (label, Q) in enumerate(results.items()):
        qmap = {p[0]: q for p, q in zip(poses, Q)}
        for i, (name, cat, pose, info) in enumerate(sel):
            rob = robot_skeleton(r, qmap[name])
            local = retarget_utils.normalize_points_to_hands_local(h.points(pose))[0] @ r.model_rotation.T
            # place the human so its mean knuckle matches the robot's mean knuckle
            hum = local * s
            hum += np.mean([rob[f][0] for f in FINGERS], axis=0) - np.mean([hum[sh.BASE[f]] for f in FINGERS], axis=0)
            for v, (el, az) in enumerate([(0, -90), (0, 0)]):
                ax = fig.add_subplot(nrow * 2, len(sel), (2 * m + v) * len(sel) + i + 1, projection="3d")
                for f in ALL5:
                    b = sh.BASE[f]
                    ax.plot(*hum[[b, b + 1, b + 2, b + 3]].T, ":", color=col[f], lw=1)
                    ax.plot(*rob[f].T, "-o", color=col[f], ms=2, lw=2)
                ax.view_init(el, az)
                c = np.mean([rob[f][0] for f in FINGERS], axis=0) + np.array([0, 0, 0.03])
                w = 0.06
                ax.set_xlim(c[0] - w, c[0] + w); ax.set_ylim(c[1] - w, c[1] + w); ax.set_zlim(c[2] - w, c[2] + w)
                ax.set_box_aspect((1, 1, 1)); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
                ax.set_title(f"{label}: {name}" if v == 0 else "side (palm left)", fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=80)


# main -------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["fingertips", "angles"])
    ap.add_argument("--calib", choices=["synthetic", "deployed"], default="synthetic")
    ap.add_argument("--adjustments", help="fingertips: MANO adjustments yaml (overrides --calib)")
    ap.add_argument("--mapping", help="angles: mapping yaml (overrides --calib)")
    ap.add_argument("--cfg", default=str(CFG / "retargeter_cfgs_orcahand_baby.yaml"))
    ap.add_argument("--noise", type=float, default=0.0001, help="landmark noise per frame, std (m)")
    ap.add_argument("--depth-noise", type=float, default=0.0002, help="extra depth noise per frame, std (m)")
    ap.add_argument("--angle-bias", type=float, default=5.0, help="error of every human joint angle per pose, std (deg)")
    ap.add_argument("--bias", type=float, default=0.0005, help="landmark offset per pose, std (m)")
    ap.add_argument("--depth-bias", type=float, default=0.001, help="extra depth offset per pose, std (m)")
    ap.add_argument("--calls", type=int, default=4, help="fingertips: retarget calls per camera frame")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-depth-fix", action="store_true", help="leave out mediapipe_node's pinch depth fix")
    ap.add_argument("--out", default="/tmp/sim_eval")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--only", nargs="*", help="only these categories (curl hand pinch near thumb random)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="angles: override mapping options, e.g. thumb_refine=true pinch_assist=false")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h = sh.HumanHand()
    cfg = yaml.safe_load(Path(args.cfg).read_text())
    adj = yaml.safe_load((CFG / "mano_adjustment_orcahand_baby_webcam.yaml").read_text())
    mapping = yaml.safe_load((CFG / "angle_mapping_orcahand_baby_webcam.yaml").read_text())
    if args.calib == "synthetic":
        session = write_calib_session(h, out / "calib_session", np.random.default_rng(args.seed + 1), args.noise,
                                      args.depth_noise, adj, cfg, bias=args.bias, depth_bias=args.depth_bias,
                                      angle_bias=args.angle_bias)
        adj, mapping = fit_calibrations(session)
    if args.adjustments:
        adj = yaml.safe_load(Path(args.adjustments).read_text())
    if args.mapping:
        mapping = yaml.safe_load(Path(args.mapping).read_text())
    for kv in args.set:
        k, v = kv.split("=", 1)
        mapping[k] = yaml.safe_load(v)
    (out / "adjustments_used.yaml").write_text(yaml.safe_dump(adj, sort_keys=False, default_flow_style=None))
    (out / "mapping_used.yaml").write_text(yaml.safe_dump(mapping, sort_keys=False, default_flow_style=None))

    poses = test_poses(h, np.random.default_rng(args.seed))
    if args.only:
        poses = [p for p in poses if p[1] in args.only]
    results, report = {}, {}
    for mode in args.modes:
        r, solver = build_solver(mode, adj, cfg, mapping)
        s = robot_scale(r, h)
        Q, settle, ms, jit = simulate(solver, h, poses, np.random.default_rng(args.seed + 2), args.noise, args.depth_noise,
                                 args.calls if mode == "fingertips" else 1,
                                 depth_fix=None if args.no_depth_fix else fix_pinch_depth,
                                 bias=args.bias, depth_bias=args.depth_bias, angle_bias=args.angle_bias)
        rows = evaluate(r, h, poses, Q, s)
        summ = summary(rows, s)
        summ["settle frames mean (25 ms)"] = settle.mean()
        summ["jitter in holds deg/frame"] = jit
        summ["ms per call"] = ms
        results[mode] = Q
        report[mode] = summ
        print(f"\n=== {mode} (calib {args.calib}, robot/human scale {s:.3f}) ===")
        print(per_finger_table(rows))
        np.save(out / f"Q_{mode}.npy", Q)
    print("\n=== summary ===")
    keys = list(next(iter(report.values())))
    print(f"{'':40s}" + "".join(f"{m:>14s}" for m in report))
    for k in keys:
        print(f"{k:40s}" + "".join(f"{report[m][k]:14.2f}" for m in report))
    (out / "summary.json").write_text(json.dumps({m: {k: float(v) for k, v in d.items()} for m, d in report.items()},
                                                 indent=1))
    if args.plot:
        r = rs.build("baby", adj, cfg)
        names = ["flat", "spread", "fist", "table", "hook", "half", "pinch_index_1", "pinch_middle_1",
                 "pinch_ring_1", "pinch_pinky_1", "near_ring_25", "thumb_across"]
        plot(r, h, robot_scale(r, h), poses, results, out / "poses.png", names)
        print(f"plot: {out / 'poses.png'}")


if __name__ == "__main__":
    main()
