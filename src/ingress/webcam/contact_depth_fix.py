"""Fix MediaPipe's depth of the thumb in pinches.

A single camera cannot tell a thumb bent towards it from one bent away (both look the same in the image). In pinches
MediaPipe often puts the thumb tip 2-4 cm behind the palm while it touches a fingertip in front of it (measured
12 Dec: thumb tip +22..+42 mm behind the palm, the fingertip 57-73 mm closer to the camera, though both overlap in
the image within 6-9 mm). When the thumb tip and a fingertip overlap in the image plane, they touch: the thumb tip
(and, half as much, the thumb IP joint) takes the fingertip's depth, blended in smoothly between R_FULL and R_NONE.

Works on the 22 MANO points (row 0 forearm, 1 wrist, 2-5 thumb CMC/MCP/IP/tip, 9/13/17/21 fingertips) in the camera
frame of MediaPipe's world landmarks (x right, y down in the image, z depth), in metres.
"""

import numpy as np

THUMB_IP, THUMB_TIP = 4, 5
FINGER_TIPS = (9, 13, 17, 21)
R_FULL = 0.010   # image-plane distance (m) below which the thumb tip takes the fingertip's depth fully
R_NONE = 0.016   # ... above which it is left alone (real pinches overlap within 6-9 mm in the image)
MAX_DZ = 0.006   # depth difference (m) that is kept: only the part beyond it is removed
# Tuned 13 Dec with experiments/teleop_camera/sim_eval.py (synthetic hand) and the real session 20261212_185207,
# with the angle retargeter's thumb refinement: with the window 12/25 mm a thumb hovering 15-30 mm from a fingertip
# (overlapping it in the image) was made to touch (7 false contacts in the synthetic test, contact in 8 % of the real
# index curl); with 10/16 mm: 2 and 0, and the real pinches still all close (8/14 mm loses the middle and ring ones).


def fix_pinch_depth(points: np.ndarray, r_full: float = R_FULL, r_none: float = R_NONE, max_dz: float = MAX_DZ):
    """Return (corrected copy of points, weight 0..1 of the correction, index of the fingertip or None).

    Only the part of the thumb tip's depth difference to the fingertip beyond max_dz is removed: the errors this
    fixes are 2-10 cm, while a thumb hovering 1-2 cm from a fingertip has a small, real depth difference."""
    p = np.array(points, dtype=np.float64, copy=True)
    d_xy = np.linalg.norm(p[list(FINGER_TIPS), :2] - p[THUMB_TIP, :2], axis=1)
    k = int(np.argmin(d_xy))
    w = float(np.clip((r_none - d_xy[k]) / (r_none - r_full), 0.0, 1.0))
    if w > 0.0:
        dz = p[FINGER_TIPS[k], 2] - p[THUMB_TIP, 2]
        dz -= np.clip(dz, -max_dz, max_dz)
        p[THUMB_TIP, 2] += w * dz
        p[THUMB_IP, 2] += 0.5 * w * dz
    return p, w, (FINGER_TIPS[k] if w > 0.0 else None)
