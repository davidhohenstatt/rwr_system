#!/usr/bin/env python3
"""A synthetic human hand with known joint angles, for testing the camera retargeters offline (sim_eval.py).

The hand has the proportions MediaPipe measured for the user in a recorded session (bone lengths: median over the
session; palm: wrist, thumb CMC and the four knuckles from the flat-hand median, in the palm frame of
retarget_utils.normalize_points_to_hands_local). The joints:
  - fingers: abd (deg, + towards the thumb), mcp, pip, dip (+ = flexion towards the palm), hinges at the knuckles;
  - thumb: cmc_flex (+ = across the palm, towards the little finger), cmc_abd (+ = away from the palm plane, towards
    the palm side), mcp, ip (+ = flexion; the flexion axis turns with the cmc joints and with opposition).
points(angles) gives the 22 MANO points (forearm, wrist, thumb CMC..tip, index MCP..tip, ...) like mediapipe_node
publishes them: hand size normalised (mean wrist->MCP 0.09 m), forearm point = wrist + (wrist - middle MCP).

A pose is a dict {"index": (abd, mcp, pip, dip), ..., "thumb": (cmc_flex, cmc_abd, mcp, ip)}; missing fingers are 0.
thumb_to(pose, finger, gap) solves the thumb angles that put the thumb tip `gap` from that fingertip (a pinch).
"""

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

FINGERS = ["index", "middle", "ring", "pinky"]
BASE = {"thumb": 2, "index": 6, "middle": 10, "ring": 14, "pinky": 18}
SESSION = Path(__file__).resolve().parents[4] / "teleop_sessions" / "20261212_185207"
THUMB_LO = np.array([-15.0, -10.0, 0.0, 0.0])  # cmc_flex, cmc_abd, mcp, ip
THUMB_HI = np.array([60.0, 75.0, 70.0, 85.0])
CONTACT_GAP = 0.007  # m between MediaPipe's thumb tip and fingertip landmarks when the pads touch (real: 6-9 mm)


def _rot(axis, deg):
    return Rotation.from_rotvec(np.radians(deg) * axis / np.linalg.norm(axis)).as_matrix()


class HumanHand:
    def __init__(self, session=SESSION):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "retargeter"))
        from faive_system.src.retargeter.utils import retarget_utils
        d = np.load(Path(session) / "session.npz")
        mano, labels = d["mano"].astype(float), d["label_mano"]
        flat = retarget_utils.normalize_points_to_hands_local(np.median(mano[labels == "flat"], axis=0))[0]
        fist = retarget_utils.normalize_points_to_hands_local(np.median(mano[labels == "fist"], axis=0))[0]
        self.lengths = {f: [float(np.median(np.linalg.norm(mano[:, BASE[f] + i + 1] - mano[:, BASE[f] + i], axis=1)))
                            for i in range(3)] for f in BASE}
        self.wrist = flat[1].copy()
        self.base = {f: flat[BASE[f]].copy() for f in BASE}
        # the palm side: where the fingertips go in a fist (the frame's z sign depends on the hand's chirality)
        side = np.sign(np.mean([fist[BASE[f] + 3, 2] - fist[BASE[f], 2] for f in FINGERS]))
        self.n = np.array([0.0, 0.0, side])  # palm normal, pointing to the palm side
        self.x = np.array([1.0, 0.0, 0.0])   # towards the thumb (ring -> index knuckle)
        # straight fingers lie in the palm plane, in the direction they have in the flat hand
        self.dir = {}
        for f in FINGERS:
            v = flat[BASE[f] + 3] - flat[BASE[f]]
            v[2] = 0.0
            self.dir[f] = v / np.linalg.norm(v)
        # the thumb at rest: its metacarpal as in the flat hand, flexion (mcp/ip) across the palm, 20 deg to the palm side
        v = flat[3] - flat[2]
        self.thumb_dir = v / np.linalg.norm(v)
        self.thumb_abd_axis = np.cross(self.thumb_dir, self.n)
        self.thumb_abd_axis /= np.linalg.norm(self.thumb_abd_axis)
        self.set_thumb_model()

    def set_thumb_model(self, plane_deg=20.0, twist_abd=-0.4, twist_flex=-0.5):
        """The thumb's flexion plane at rest (plane_deg from the palm plane towards the palm side) and the opposition
        twist (deg of turn about the metacarpal per deg of cmc_abd / cmc_flex)."""
        w = self.n * np.sin(np.radians(plane_deg)) - self.x * np.cos(np.radians(plane_deg))
        self.thumb_flex_axis = np.cross(self.thumb_dir, w)
        self.thumb_flex_axis /= np.linalg.norm(self.thumb_flex_axis)
        self.twist = (twist_abd, twist_flex)

    # kinematics ---------------------------------------------------------------------------------------------------
    def finger_points(self, f, abd, mcp, pip, dip):
        d0 = self.dir[f]
        # abd: about the palm normal, + towards the thumb (+x): the axis d0 x x turns d0 towards x
        d = _rot(np.cross(d0, self.x), abd) @ d0
        flex_axis = np.cross(d, self.n)  # flexion turns d towards +n (the palm side)
        flex_axis /= np.linalg.norm(flex_axis)
        L = self.lengths[f]
        p = [self.base[f]]
        a = 0.0
        for k, ang in enumerate((mcp, pip, dip)):
            a += ang
            p.append(p[-1] + L[k] * (_rot(flex_axis, a) @ d))
        return np.array(p)

    def thumb_points(self, cmc_flex, cmc_abd, mcp, ip):
        # cmc_flex: about the palm normal, + towards the little finger (-x); cmc_abd: + towards the palm side (+n)
        ax_f = self.n if np.cross(self.n, self.thumb_dir) @ (-self.x) > 0 else -self.n
        ax_a = self.thumb_abd_axis if np.cross(self.thumb_abd_axis, self.thumb_dir) @ self.n > 0 else -self.thumb_abd_axis
        R = _rot(ax_f, cmc_flex) @ _rot(ax_a, cmc_abd)
        meta = R @ self.thumb_dir
        flex = R @ self.thumb_flex_axis
        # opposition: the thumb turns about its own axis as it abducts and crosses the palm (set_thumb_model)
        flex = _rot(meta, self.twist[0] * cmc_abd + self.twist[1] * cmc_flex) @ flex
        if np.cross(flex, meta) @ self.n < 0:
            flex = -flex
        L = self.lengths["thumb"]
        p = [self.base["thumb"]]
        p.append(p[-1] + L[0] * meta)
        p.append(p[-1] + L[1] * (_rot(flex, mcp) @ meta))
        p.append(p[-1] + L[2] * (_rot(flex, mcp + ip) @ meta))
        return np.array(p)

    def local_points(self, pose):
        """The 22 points in the palm frame (row 0 forearm, 1 wrist, ...)."""
        out = np.zeros((22, 3))
        out[1] = self.wrist
        out[2:6] = self.thumb_points(*pose.get("thumb", (0, 0, 0, 0)))
        for f in FINGERS:
            out[BASE[f]:BASE[f] + 4] = self.finger_points(f, *pose.get(f, (0, 0, 0, 0)))
        out[0] = out[1] + (out[1] - out[10])
        return out

    def points(self, pose, R_cam=None, rng=None, noise=0.0, depth_noise=0.0):
        """The 22 points as the camera node publishes them: in a camera frame (x right, y down, z depth) where the
        palm faces the camera with the fingers up, turned by R_cam; optional landmark noise (m, std) with extra noise
        on depth; hand size normalised to mean wrist->MCP 0.09 m."""
        p = self.local_points(pose)
        # palm frame -> camera, a rotation (a reflection would turn the right hand into a left one): fingers up
        # (image -y), the palm side towards the camera (-z)
        M = np.diag([1.0, -1.0, -1.0]) if self.n[2] > 0 else np.diag([-1.0, -1.0, 1.0])
        p = (p - p[1]) @ M.T
        if R_cam is not None:
            p = p @ R_cam.T
        if rng is not None and (noise or depth_noise):
            p = p + rng.normal(0, noise, p.shape) + np.c_[np.zeros((22, 2)), rng.normal(0, depth_noise, 22)]
            p[0] = p[1] + (p[1] - p[10])
        mean_meta = np.mean([np.linalg.norm(p[1] - p[BASE[f]]) for f in FINGERS])
        return (p - p[1]) * (0.09 / mean_meta)

    def tip(self, pose, f):
        p = self.local_points(pose)
        return p[BASE[f] + 3]

    def pad_point(self, pose, f, gap):
        """The point `gap` (m) in front of fingertip f, on its pad side (where the last bone flexes towards)."""
        p = self.local_points(pose)[BASE[f]:BASE[f] + 4]
        bone = p[3] - p[2]
        bone /= np.linalg.norm(bone)
        # the pad faces where the finger curls: the flexion plane's normal is the hinge axis; pad = axis x bone
        axis = np.cross(self.dir[f], self.n)
        pad = np.cross(axis, bone)
        pad -= (pad @ bone) * bone
        pad /= np.linalg.norm(pad)
        return p[3] + gap * pad

    def thumb_to(self, pose, finger, gap=CONTACT_GAP, rest=(25.0, 40.0, 25.0, 25.0), reg=1e-4):
        """pose with the thumb angles that put the thumb tip `gap` (m, landmark to landmark) in front of the
        fingertip's pad; near a natural thumb (rest) where that leaves freedom (reg: m per deg)."""
        target = self.pad_point(pose, finger, gap)
        rest = np.asarray(rest)

        def res(th):
            return np.r_[self.thumb_points(*th)[3] - target, reg * (th - rest)]

        best = None
        for start in ([20, 30, 20, 20], [40, 50, 30, 30], [10, 60, 10, 40], [50, 30, 40, 20], [55, 60, 40, 40]):
            sol = least_squares(res, np.clip(start, THUMB_LO, THUMB_HI), bounds=(THUMB_LO, THUMB_HI))
            if best is None or sol.cost < best.cost:
                best = sol
        out = dict(pose)
        out["thumb"] = tuple(np.round(best.x, 2))
        return out


def finger(abd=0.0, mcp=0.0, pip=0.0, dip=None):
    """A finger tuple; dip defaults to the natural coupling 2/3 of pip."""
    return (abd, mcp, pip, 2.0 / 3.0 * pip if dip is None else dip)


def all_fingers(abd=0.0, mcp=0.0, pip=0.0, dip=None, spread=0.0):
    """The same angles on all four fingers; spread fans them (index +spread ... pinky -spread, deg)."""
    fan = dict(zip(FINGERS, (1.0, 1 / 3, -1 / 3, -1.0)))
    return {f: finger(abd + spread * fan[f], mcp, pip, dip) for f in FINGERS}


def relaxed():
    """Fingers slightly bent, as they rest."""
    return {f: finger(0, 10, 15) for f in FINGERS}


def pinch_pose(h, f, extra=0.0, gap=CONTACT_GAP, others=None):
    """A pinch of the thumb and finger f: the finger bent just enough that the thumb reaches its tip (a person cannot
    reach a nearly straight fingertip with the thumb), plus `extra` deg at mcp and pip; the other fingers relaxed."""
    for k in range(0, 60, 5):
        p = dict(others or relaxed())
        p[f] = finger(0, 30 + k, 35 + k)
        q = h.thumb_to(p, f, gap=CONTACT_GAP)
        lp = h.local_points(q)
        if abs(np.linalg.norm(lp[5] - lp[BASE[f] + 3]) - CONTACT_GAP) < 0.0015:
            break
    p = dict(others or relaxed())
    p[f] = finger(0, min(30 + k + extra, 95), min(35 + k + extra, 100))
    return h.thumb_to(p, f, gap=gap)
