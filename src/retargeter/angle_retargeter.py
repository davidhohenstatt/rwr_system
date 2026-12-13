"""Joint-angle retargeting: measure the human's joint angles from the 22 MANO points and command them on the robot.

The alternative to Retargeter's fingertip-position optimisation (retarget/mode "angles" in retargeter_node.py). It does
not care about finger lengths, so the robot's proportions do not matter, but it does not try to make fingertips meet
(pinches close only as far as the angles say).

All angles are measured in the robot's palm frame (the human palm frame from normalize_points_to_hands_local, mapped
with the Retargeter's model_rotation), about the robot's own joint axes at its zero pose, so the signs follow the
robot's conventions without a table:
  - finger abd: sideways tilt of the proximal bone (MCP->PIP) minus that of the metacarpal (wrist->MCP), as
    asin(bone . side), side = the direction the robot's +abd moves the finger; unlike an angle in the palm plane it
    stays defined when the finger points out of the palm (table pose);
  - finger mcp: the same about the robot's mcp axis (flexion of the proximal bone against the metacarpal);
  - finger pip: angle of the middle bone (PIP->DIP) against the proximal bone about the robot's pip axis; the robot
    has no DIP (rigid fingertip after the PIP), so the human DIP is left out unless pip_dip_weight > 0;
  - thumb cmc + abd: the robot pose (on a 1 deg grid) whose thumb, straight (mcp = dip = 0), points most like the
    human thumb metacarpal (CMC->MCP);
  - thumb mcp, dip: bend between the human thumb's metacarpal and proximal bone, and proximal and distal bone.
Then per joint q = gain * (raw - offset), clipped to the limits.

Pinch assist (mapping pinch_assist: true): copied angles alone cannot close every pinch on the baby hand (with the
finger angles of a human ring/pinky pinch the robot thumb cannot reach that fingertip). When the human thumb tip comes
within pinch_d_none (m, MediaPipe's normalised hand: wrist->knuckle 0.09; default 22 mm, real pinches measure 6-9 mm,
a curling index finger often 15-30 mm) of a fingertip, the thumb and that finger blend towards a robot pose where the two tips touch, fully at pinch_d_full: of the precomputed touching poses
(finger mcp/pip on a 5 deg grid, the best thumb for each), the one closest to the copied finger angles.
 The mapping yaml (angle_mapping_<hand>_webcam.yaml,
fitted by experiments/teleop_camera/fit_angles.py) holds offset and gain per joint; missing joints use 0 and 1.
"""

import numpy as np
import torch
import yaml

from scipy.spatial import cKDTree

from faive_system.src.retargeter.retargeter import transform_from_anchor
from faive_system.src.retargeter.utils import retarget_utils

FINGERS = ["index", "middle", "ring", "pinky"]
BASE_ROW = {"thumb": 2, "index": 6, "middle": 10, "ring": 14, "pinky": 18}  # first of 4 points per finger
WRIST_ROW = 1


def _signed_angle(a, b, axis):
    """Signed angle (deg) from a to b about axis, both projected onto the plane normal to axis. Works on (..., 3)."""
    a = a - (a @ axis)[..., None] * axis
    b = b - (b @ axis)[..., None] * axis
    return np.degrees(np.arctan2(np.cross(a, b) @ axis, np.sum(a * b, axis=-1)))


def _angle(a, b):
    """Unsigned angle (deg) between a and b. Works on (..., 3)."""
    c = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


class AngleRetargeter:
    def __init__(self, retargeter, mapping=None):
        """retargeter: a Retargeter for the same hand (its kinematics, limits and palm frame are used).
        mapping: dict or yaml path with {joints: {name: {offset, gain}}, pip_dip_weight}."""
        self.r = retargeter
        self.names = list(retargeter.tendon_names)
        self.lower = np.asarray(retargeter.gc_limits_lower, dtype=float)
        self.upper = np.asarray(retargeter.gc_limits_upper, dtype=float)
        if isinstance(mapping, str):
            with open(mapping) as f:
                mapping = yaml.safe_load(f)
        self.set_mapping(mapping or {})
        self._robot_axes()
        self._thumb_table()
        self._pinch_tables()
        self._robot_finger_length()

    def set_mapping(self, mapping):
        self.mapping = mapping
        self._last = None  # the cached result is for the old mapping
        joints = mapping.get("joints") or {}
        self.offset = np.array([float((joints.get(n) or {}).get("offset", 0.0)) for n in self.names])
        self.gain = np.array([float((joints.get(n) or {}).get("gain", 1.0)) for n in self.names])
        self.pip_dip_weight = float(mapping.get("pip_dip_weight", 0.0))
        self.pinch_assist = bool(mapping.get("pinch_assist", True))
        self.pinch_d_full = float(mapping.get("pinch_d_full", 0.010))
        self.pinch_d_none = float(mapping.get("pinch_d_none", 0.022))
        # thumb refinement (replaces the pinch assist when on): see _refine
        self.thumb_refine = bool(mapping.get("thumb_refine", False))
        self.refine_d_active = float(mapping.get("refine_d_active", 0.045))
        self.refine_contact = float(mapping.get("refine_contact", 0.007))
        self.refine_reg_thumb = float(mapping.get("refine_reg_thumb", 0.004))
        self.refine_reg_finger = float(mapping.get("refine_reg_finger", 0.005))
        self.refine_iters = int(mapping.get("refine_iters", 3))
        # start the refinement from the pinch table's touching pose, blended in as the pinch assist does (the
        # robot thumb's reach to the ring / pinky tip is a narrow set that Gauss-Newton from the copy can miss)
        self.refine_init_pinch = bool(mapping.get("refine_init_pinch", True))
        # weight of a fingertip: closeness ** refine_weight_pow, times refine_nearest_boost for the nearest one (in a
        # ring / pinky pinch the neighbouring fingertip is also close; matching it too pulls the thumb off)
        self.refine_weight_pow = float(mapping.get("refine_weight_pow", 3.0))
        self.refine_nearest_boost = float(mapping.get("refine_nearest_boost", 4.0))

    # robot kinematics --------------------------------------------------------------------------------------------
    def tips(self, q_deg):
        """(N, 5, 3) robot fingertips (thumb, index, middle, ring, pinky) in the palm (model) frame; q_deg (N, 17)."""
        q_deg = np.atleast_2d(q_deg)
        r = self.r
        with torch.no_grad():
            T = r.chain.forward_kinematics(torch.tensor(np.radians(q_deg), dtype=torch.float32) @ r.joint_map.T,
                                           frame_indices=r.frames_we_care_about)
            return np.stack([transform_from_anchor(T, r.finger_to_tip[f], r.anchor_name).transform_points(r.root)
                             .numpy().reshape(-1, 3) for f in ["thumb"] + FINGERS], axis=1)

    def _robot_axes(self):
        """Each finger joint's axis at the zero pose, signed so a positive angle turns the tip about it
        (right-hand rule): from three tip positions as that joint alone moves."""
        self.axis = {}
        for k, f in enumerate(FINGERS, start=1):
            for j in ("abd", "mcp", "pip"):
                q = np.zeros((3, len(self.names)))
                q[:, self.names.index(f"{f}_{j}")] = [0.0, 15.0, 30.0]
                t = self.tips(q)[:, k]
                n = np.cross(t[1] - t[0], t[2] - t[1])
                self.axis[f"{f}_{j}"] = n / np.linalg.norm(n)

    def _thumb_table(self):
        """Robot thumb directions (straight thumb, from the centre the cmc/abd joints turn it about) on a 1 deg grid."""
        ic, ia = self.names.index("thumb_cmc"), self.names.index("thumb_abd")
        cmc = np.arange(np.ceil(self.lower[ic]), np.floor(self.upper[ic]) + 1)
        abd = np.arange(np.ceil(self.lower[ia]), np.floor(self.upper[ia]) + 1)
        C, A = np.meshgrid(cmc, abd, indexing="ij")
        q = np.zeros((C.size, len(self.names)))
        q[:, ic], q[:, ia] = C.ravel(), A.ravel()
        t = self.tips(q)[:, 0]
        # centre: the point all these tips are equally far from (least-squares sphere)
        M = np.c_[2 * t, np.ones(len(t))]
        centre = np.linalg.lstsq(M, (t ** 2).sum(1), rcond=None)[0][:3]
        d = t - centre
        self.thumb_dirs = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.thumb_grid = np.c_[C.ravel(), A.ravel()]

    def _pinch_tables(self):
        """Per finger: robot poses where the thumb tip touches its fingertip. Finger mcp/pip on a 5 deg grid (abd 0),
        the thumb (4 joints on a grid of 13 per joint) whose tip is nearest that fingertip; kept if within 4 mm."""
        ti = [self.names.index(j) for j in ("thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip")]
        grids = [np.linspace(self.lower[i], self.upper[i], 13) for i in ti]
        Q = np.zeros((13 ** 4, len(self.names)))
        Q[:, ti] = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 4)
        thumb_tips = self.tips(Q)[:, 0]
        tree = cKDTree(thumb_tips)
        self.thumb_idx = ti
        self.pinch_table = {}
        for k, f in enumerate(FINGERS, start=1):
            im, ip = self.names.index(f"{f}_mcp"), self.names.index(f"{f}_pip")
            M, P = np.meshgrid(np.arange(0, self.upper[im], 5.0), np.arange(0, self.upper[ip], 5.0), indexing="ij")
            q = np.zeros((M.size, len(self.names)))
            q[:, im], q[:, ip] = M.ravel(), P.ravel()
            gap, j = tree.query(self.tips(q)[:, k])
            ok = gap < 0.004
            self.pinch_table[f] = (np.c_[M.ravel(), P.ravel()][ok], Q[j[ok]][:, ti])

    def _robot_finger_length(self):
        """Mean knuckle-to-tip length of the straight robot fingers (the knuckle: the centre the tip turns about when
        the mcp joint moves), to scale human distances to the robot."""
        L = []
        for k, f in enumerate(FINGERS, start=1):
            q = np.zeros((4, len(self.names)))
            q[:, self.names.index(f"{f}_mcp")] = [0.0, 30.0, 60.0, 90.0]
            t = self.tips(q)[:, k]
            normal = np.linalg.svd(t - t.mean(0))[2][2]
            A = np.vstack([np.c_[2 * t, np.ones(4)], np.r_[normal, 0.0]])
            b = np.r_[(t ** 2).sum(1), normal @ t.mean(0)]
            centre = np.linalg.lstsq(A, b, rcond=None)[0][:3]
            L.append(np.linalg.norm(t[0] - centre))
        self.robot_finger_length = float(np.mean(L))

    def _refine(self, p, q):
        """Move the thumb (and a little the finger it comes close to) so that every robot thumb-tip-to-fingertip
        vector matches the human's, scaled to the robot hand (s = robot / human finger length) with the landmark
        distance of touching pads (refine_contact) counted as contact. Only fingertips within refine_d_active of the
        human thumb tip count, more the closer they are, so with no finger near the thumb this is the angle copy.
        A few Gauss-Newton steps from the copied angles, regularised to them (refine_reg_*: m per rad)."""
        ht = p[[BASE_ROW[f] + 3 for f in ["thumb"] + FINGERS]] @ self.r.model_rotation.T
        hv = ht[1:] - ht[0]
        dh = np.linalg.norm(hv, axis=1)
        wf = np.clip((self.refine_d_active - dh) / (self.refine_d_active - self.refine_contact), 0.0, 1.0)
        if not np.any(wf > 0):
            return q, 0.0
        human_len = np.mean([np.linalg.norm(np.diff(p[BASE_ROW[f]:BASE_ROW[f] + 4], axis=0), axis=1).sum() for f in FINGERS])
        s = self.robot_finger_length / human_len
        target = hv / (dh[:, None] + 1e-9) * (s * np.clip(dh - self.refine_contact, 0.0, None))[:, None]
        k = int(np.argmin(dh))
        f = FINGERS[k]
        wf = wf ** self.refine_weight_pow
        wf[k] *= self.refine_nearest_boost
        idx = list(self.thumb_idx) + [self.names.index(f"{f}_mcp"), self.names.index(f"{f}_pip")]
        reg = np.r_[[self.refine_reg_thumb] * 4, [self.refine_reg_finger / max(min(wf[k], 1.0), 1e-3)] * 2]
        x = self._pinch(p, q)[0] if self.refine_init_pinch else q.copy()
        q0 = x.copy()  # the regularisation's anchor: the start (the copy, or the touching pose blended in)
        sw = np.sqrt(wf)
        eps = 0.5  # deg
        for _ in range(self.refine_iters):
            X = np.repeat(x[None], len(idx) + 1, axis=0)
            for j, i in enumerate(idx):
                X[j + 1, i] += eps
            T = self.tips(X)
            V = T[:, 1:] - T[:, :1]                          # (1 + n, 4, 3) robot thumb -> fingertip
            r0 = ((V[0] - target) * sw[:, None]).ravel()
            J = ((V[1:] - V[:1]) * sw[None, :, None]).reshape(len(idx), -1).T / eps
            Jr = np.diag(reg * np.pi / 180.0)
            rr = reg * np.radians(x[idx] - q0[idx])
            A = np.vstack([J, Jr])
            b = np.r_[r0, rr]
            dx = -np.linalg.lstsq(A, b, rcond=None)[0]
            x[idx] = np.clip(x[idx] + np.clip(dx, -20.0, 20.0), self.lower[idx], self.upper[idx])
        return x, float(min(wf.max(), 1.0))

    def _pinch(self, p, q):
        """Blend q towards a touching pose for the finger the human thumb is pinching, if any."""
        thumb_tip = p[BASE_ROW["thumb"] + 3]
        d = [np.linalg.norm(p[BASE_ROW[f] + 3] - thumb_tip) for f in FINGERS]
        k = int(np.argmin(d))
        w = float(np.clip((self.pinch_d_none - d[k]) / (self.pinch_d_none - self.pinch_d_full), 0.0, 1.0))
        f = FINGERS[k]
        finger_q, thumb_q = self.pinch_table[f]
        if w == 0.0 or len(finger_q) == 0:
            return q, 0.0, f
        im, ip = self.names.index(f"{f}_mcp"), self.names.index(f"{f}_pip")
        j = int(np.argmin(((finger_q - q[[im, ip]]) ** 2).sum(1)))
        target = q.copy()
        target[[im, ip]] = finger_q[j]
        target[self.names.index(f"{f}_abd")] = 0.0
        target[self.thumb_idx] = thumb_q[j]
        return q + w * (target - q), w, f

    # human angles --------------------------------------------------------------------------------------------------
    def palm_points(self, joints):
        """The 22 MANO points in the robot's palm frame (rotation only, no MANO adjustments)."""
        local, _ = retarget_utils.normalize_points_to_hands_local(np.asarray(joints, dtype=float))
        return local @ self.r.model_rotation.T + self.r.model_center

    def raw_angles(self, joints):
        """The human's joint angles (deg, robot joint order; wrist 0) before offset and gain."""
        p = self.palm_points(joints)
        raw = np.zeros(len(self.names))
        for f in FINGERS:
            b = BASE_ROW[f]
            meta, prox, mid, dist = p[b] - p[WRIST_ROW], p[b + 1] - p[b], p[b + 2] - p[b + 1], p[b + 3] - p[b + 2]
            side = np.cross(self.axis[f"{f}_abd"], meta)
            side /= np.linalg.norm(side) + 1e-9
            raw[self.names.index(f"{f}_abd")] = np.degrees(
                np.arcsin(np.clip(prox @ side / (np.linalg.norm(prox) + 1e-9), -1, 1))
                - np.arcsin(np.clip(meta @ side / (np.linalg.norm(meta) + 1e-9), -1, 1)))
            raw[self.names.index(f"{f}_mcp")] = _signed_angle(meta, prox, self.axis[f"{f}_mcp"])
            pip = _signed_angle(prox, mid, self.axis[f"{f}_pip"])
            if self.pip_dip_weight:
                pip += self.pip_dip_weight * _signed_angle(mid, dist, self.axis[f"{f}_pip"])
            raw[self.names.index(f"{f}_pip")] = pip
        b = BASE_ROW["thumb"]
        meta, prox, dist = p[b + 1] - p[b], p[b + 2] - p[b + 1], p[b + 3] - p[b + 2]
        k = int(np.argmax(self.thumb_dirs @ (meta / (np.linalg.norm(meta) + 1e-9))))
        raw[self.names.index("thumb_cmc")], raw[self.names.index("thumb_abd")] = self.thumb_grid[k]
        raw[self.names.index("thumb_mcp")] = _angle(meta, prox)
        raw[self.names.index("thumb_dip")] = _angle(prox, dist)
        return raw

    def retarget(self, joints, debug_dict=None):
        """Same interface as Retargeter.retarget: (joint angles in deg, debug_dict). retargeter_node calls this every
        5 ms on the latest camera frame (25 ms apart): an unchanged input returns the previous result."""
        joints = np.asarray(joints, dtype=float)
        last = getattr(self, "_last", None)
        if last is not None and last[0].shape == joints.shape and np.array_equal(last[0], joints):
            if debug_dict is not None:
                debug_dict.update(last[2])
            return last[1].copy(), debug_dict
        q, dbg = self._retarget(joints)
        self._last = (joints.copy(), q, dbg)
        if debug_dict is not None:
            debug_dict.update(dbg)
        return q.copy(), debug_dict

    def _retarget(self, joints):
        debug_dict = {}
        q = np.clip(self.gain * (self.raw_angles(joints) - self.offset), self.lower, self.upper)
        if self.thumb_refine:
            local, _ = retarget_utils.normalize_points_to_hands_local(np.asarray(joints, dtype=float))
            q, w = self._refine(local, q)
            debug_dict["refine"] = w
        elif self.pinch_assist:
            local, _ = retarget_utils.normalize_points_to_hands_local(np.asarray(joints, dtype=float))
            q, w, f = self._pinch(local, q)
            debug_dict["pinch"] = (f, w)
        debug_dict["normalized_joint_pos"] = self.palm_points(joints)
        return q, debug_dict
