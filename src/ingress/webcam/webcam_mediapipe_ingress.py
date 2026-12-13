"""Webcam hand tracking with MediaPipe's Hand Landmarker (the Tasks API; mediapipe >= 0.10.30 has no mp.solutions).

The model file is shared with the rock-paper-scissors game (experiments/rps/gestures.py): downloaded once to
~/.cache/rwr_rps/hand_landmarker.task.
"""

import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")
DEFAULT_MODEL = Path.home() / ".cache/rwr_rps/hand_landmarker.task"
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def model_path() -> Path:
    if not DEFAULT_MODEL.exists():
        print(f"downloading MediaPipe's hand landmarker model to {DEFAULT_MODEL}")
        DEFAULT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = DEFAULT_MODEL.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(DEFAULT_MODEL)
    return DEFAULT_MODEL


class MediaPipeTracker:
    def __init__(self, render_annotated_frame: bool = False, camera_index: int = 0):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise IOError("Cannot open webcam")
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path())),
            running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.keypoint_positions = None
        self.running = False
        self.frame: Optional[np.ndarray] = None  # Shared frame for display or publishing
        self._frame_lock = threading.Lock()
        self.render_annotated_frame = render_annotated_frame
        self.thread = threading.Thread(target=self.run_tracker, daemon=True)
        self._t0 = time.monotonic()
        self._last_ms = -1

    def start(self):
        self.running = True
        self.thread.start()

    def stop(self):
        """Ask the tracker thread to end and wait for it (at most ~2 s); the thread releases the camera and the model
        itself. A second Ctrl+C (the terminal's and ros2 launch's) does not break off the wait."""
        self.running = False
        deadline = time.monotonic() + 2.0
        while self.thread.is_alive() and time.monotonic() < deadline:
            try:
                self.thread.join(timeout=0.1)
            except KeyboardInterrupt:
                pass
        if not self.thread.is_alive() and self.thread.ident is None:  # never started: clean up here
            self._release()

    def _release(self):
        self.cap.release()
        self.landmarker.close()

    def get_keypoint_positions(self):
        return self.keypoint_positions

    def get_annotated_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the latest annotated frame if available."""
        if not self.render_annotated_frame:
            return None
        with self._frame_lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def run_tracker(self):
        while self.running and self.cap.isOpened():
            success, image = self.cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ms = max(self._last_ms + 1, int((time.monotonic() - self._t0) * 1000))  # strictly increasing
            self._last_ms = ms
            result = self.landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ms)

            right = None
            for i, handedness in enumerate(result.handedness):
                # The Tasks API labels the subject's real hand in an unmirrored camera image (the old mp.solutions API
                # assumed a mirrored selfie image and reported 'Left' for a right hand)
                if handedness[0].category_name == "Right" and i < len(result.hand_world_landmarks):
                    right = i
            self.keypoint_positions = None if right is None else np.array(
                [(lm.x, lm.y, lm.z) for lm in result.hand_world_landmarks[right]], dtype=np.float32)

            if self.render_annotated_frame:
                h, w = image.shape[:2]
                for i, landmarks in enumerate(result.hand_landmarks):
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
                    color = (0, 220, 0) if i == right else (0, 0, 220)  # green: the hand that is tracked
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(image, pts[a], pts[b], color, 2)
                    for p in pts:
                        cv2.circle(image, p, 3, (255, 255, 255), -1)
                with self._frame_lock:
                    self.frame = cv2.flip(image, 1)
        self._release()


def main():
    tracker = MediaPipeTracker(render_annotated_frame=True)
    tracker.start()
    try:
        while tracker.running:
            frame = tracker.get_annotated_frame()
            if frame is not None:
                cv2.imshow('MediaPipe Hands', frame)
                if cv2.waitKey(5) & 0xFF == 27:
                    break
            keypoint_positions = tracker.get_keypoint_positions()
            if keypoint_positions is not None:
                print(keypoint_positions[[0, 4, 8]])
            time.sleep(0.01)  # Small delay to avoid busy-waiting
    finally:
        tracker.stop()


if __name__ == "__main__":
    main()
