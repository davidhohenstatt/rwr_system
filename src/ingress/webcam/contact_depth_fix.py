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
R_FULL = 0.012   # image-plane distance (m) below which the thumb tip takes the fingertip's depth fully
R_NONE = 0.025   # ... above which it is left alone
MAX_DZ = 0.0     # depth difference (m) that is kept (0: the thumb tip takes the fingertip's depth fully)


def fix_pinch_depth(points: np.ndarray, r_full: float = R_FULL, r_none: float = R_NONE, max_dz: float = MAX_DZ):
    """Return (corrected copy of points, weight 0..1 of the correction, index of the fingertip or None).

    With max_dz > 0 only the part of the depth difference beyond it is removed (default 0: all of it)."""
    p = np.array(points, dtype=np.float64, copy=True)
    d_xy = np.linalg.norm(p[list(FINGER_TIPS), :2] - p[THUMB_TIP, :2], axis=1)
    k = int(np.argmin(d_xy))
    w = float(np.clip((r_none - d_xy[k]) / (r_none - r_full), 0.0, 1.0))
    if w > 0.0:
        dz = p[FINGER_TIPS[k], 2] - p[THUMB_TIP, 2]
        if max_dz > 0.0:
            dz -= np.clip(dz, -max_dz, max_dz)
        p[THUMB_TIP, 2] += w * dz
        p[THUMB_IP, 2] += 0.5 * w * dz
    return p, w, (FINGER_TIPS[k] if w > 0.0 else None)
