"""Cube pose from one camera image: the Mask R-CNN keypoint detector of pose_estimation and PnP, without ROS.

The same steps as cube_detection_node.py: the network finds the cube's 8 corners, RANSAC PnP rejects wrong corners,
and an iterative refinement starts from the last pose. Runs on CUDA, on Apple's GPU (MPS) or on the CPU.

Works with the lettered cube and with a plain one. The network may label the corners of a cube whose faces look alike
differently from one frame to the next, which turns the pose by 90 or 180 degrees. With symmetric=True (default) the
corners are relabelled to the labelling of the last orientation returned before the refinement, so the orientation is
continuous as long as the cube turns less than 45 degrees between two detections.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .symmetry import relabel

HERE = Path(__file__).resolve().parent
DEFAULT_CKPT = HERE.parent / "pose_estimation/finetuned_models/maskrcnn-finetuned_lightning_new_adamw.ckpt"


def cube_corners(edge):
    """The cube's corners in its own frame, in the detector's keypoint order."""
    h = edge / 2
    return np.array([[h, h, h], [-h, h, h], [h, -h, h], [-h, -h, h],
                     [h, h, -h], [-h, h, -h], [h, -h, -h], [-h, -h, -h]], dtype=np.float32)


def pick_device(name="auto"):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def nms_on_cpu():
    """torchvision::nms has no MPS kernel. Mask R-CNN calls torchvision.ops.boxes.nms, and
    PyTorch's own CPU fallback prints a warning on every detection. Copy to the CPU here instead."""
    import torchvision.ops.boxes as box_ops

    if getattr(box_ops.nms, "_runs_on_cpu", False):
        return
    orig = box_ops.nms

    def nms(boxes, scores, iou_threshold):
        if boxes.device.type != "mps":
            return orig(boxes, scores, iou_threshold)
        return orig(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

    nms._runs_on_cpu = True
    box_ops.nms = nms


class CubePoseEstimator:
    def __init__(self, ckpt=DEFAULT_CKPT, cube_edge=0.045, device="auto", min_score=0.3, crop=None, symmetric=True,
                 model=None, gamma=1.0, clahe=0.0):
        """model: anything with get_detections() instead of the checkpoint's network (tests)."""
        # Apple Silicon: Mask R-CNN's nms has no MPS implementation, run it on the CPU. Before importing torch.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        self.torch = torch
        self.device = pick_device(device)
        if model is None:
            sys.path.insert(0, str(HERE.parent))
            from pose_estimation.maskrcnn_detection import maskrcnn_detection

            if not Path(ckpt).exists():
                raise FileNotFoundError(f"{ckpt} not found: run experiments/rl_inference/pose_estimation/download_models.sh")
            if self.device.type == "mps":
                nms_on_cpu()
            model = maskrcnn_detection.load_from_checkpoint(str(ckpt), map_location="cpu").to(self.device).eval()
        self.model = model
        self.model_points = cube_corners(cube_edge)
        self.min_score = min_score
        self.crop = crop  # (x0, y0, x1, y1) in pixels: only this part of the image goes to the network
        self.last_pose = None  # (rvec, tvec) of the last good detection, the start of the refinement
        self.misses = 0
        self.symmetric = symmetric
        # Image correction for the network only (the window and the video keep the camera image): gamma < 1 brightens
        # the dark tones, clahe > 0 (OpenCV's clip limit, 1-3) raises the local contrast of the brightness channel.
        self.lut = None if gamma == 1.0 else np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        self.clahe = cv2.createCLAHE(clipLimit=float(clahe), tileGridSize=(8, 8)) if clahe > 0 else None
        self.reference = None  # symmetric: the orientation last returned (3x3), kept while the cube is lost

    def correct(self, image_bgr):
        """The image as the network gets it: gamma, then CLAHE on the L channel of Lab (colours kept)."""
        if self.lut is not None:
            image_bgr = cv2.LUT(image_bgr, self.lut)
        if self.clahe is not None:
            lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            image_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return image_bgr

    def detect(self, image_bgr, K, dist=None):
        """(R 3x3, t 3, corner pixels 8x2, score) of the cube in the camera frame, or None."""
        torch = self.torch
        x0, y0 = 0, 0
        if self.crop is not None:
            x0, y0, x1, y1 = self.crop
            image_bgr = image_bgr[y0:y1, x0:x1]
        image_bgr = self.correct(image_bgr)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0).to(self.device)
        with torch.no_grad():
            output = self.model.get_detections([tensor])[0]
        scores = output["scores"].detach().cpu().numpy()
        if len(scores) == 0 or scores.max() < self.min_score:
            return self._miss()
        best = int(scores.argmax())
        corners = output["keypoints"][best].detach().cpu().numpy()[:, :2].astype(np.float32) + [x0, y0]
        corners = corners.astype(np.float32)
        K = np.asarray(K, dtype=np.float32)
        dist = None if dist is None else np.asarray(dist, dtype=np.float32)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(self.model_points, corners, K, dist, iterationsCount=500,
                                                     reprojectionError=3.0, confidence=0.99, flags=cv2.SOLVEPNP_AP3P)
        if not ok or inliers is None or len(inliers) < 4:
            return self._miss()
        idx = inliers.ravel()
        points = self.model_points
        if self.reference is not None:  # the corners in the labelling of the last orientation (and of last_pose)
            points, R = relabel(points, cv2.Rodrigues(rvec)[0], self.reference)
            rvec = cv2.Rodrigues(R)[0]
        guess_r, guess_t = self.last_pose if self.last_pose is not None else (rvec, tvec)
        ok, rvec2, tvec2 = cv2.solvePnP(points[idx], corners[idx], K, dist, rvec=guess_r.copy(),
                                        tvec=guess_t.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok and np.linalg.norm(tvec2 - tvec) < 0.1:  # a refinement that ran away from RANSAC's pose is not used
            rvec, tvec = rvec2, tvec2
        distance = float(np.linalg.norm(tvec))
        if not 0.05 < distance < 2.0:
            return self._miss()
        self.last_pose, self.misses = (rvec.copy(), tvec.copy()), 0
        R, _ = cv2.Rodrigues(rvec)
        if self.symmetric:
            self.reference = R
        return R, tvec.ravel().astype(float), corners, float(scores[best])

    def _miss(self):
        self.misses += 1
        if self.misses >= 5:
            self.last_pose = None
        return None
