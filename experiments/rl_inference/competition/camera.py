"""One stand's camera process: the OAK camera, the cube detector, the cube drawn into the image, JPEG frames for the
browser and the run's video. No ROS, no window (the app's web page shows the frames).

It reuses the evaluation's building blocks (cube_eval.vision.OakCamera / MockCamera / Recorder, cube_eval.detector,
cube_eval.hud.render), so detection is exactly as in eval_policies.py and demo.py.

    ctl_q    in:  dict updates: cube_edge (m), record (path or None), record_on (bool), running, goal (mock cube)
    det_q    out: ("ready", info), ("det", time, position, quaternion xyzw, centre pixel), ("error", text)
    frame_q  out: (time, JPEG bytes) of the newest frame (the app drops older ones)
"""

import queue
import signal
import threading
import time
import traceback
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

JPEG_QUALITY = 80
FRAME_HZ = 20.0  # frames to the browser at most this often (the camera runs at 30 fps)


def run(config, ctl_q, det_q, frame_q, stop):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the app stops this process (the video must be closed properly)
    try:
        _run(config, ctl_q, det_q, frame_q, stop)
    except Exception as e:
        det_q.put(("error", f"camera: {type(e).__name__}: {e}\n{traceback.format_exc()}"))


def _offline_frame(text, w=960, h=540):
    image = np.full((h, w, 3), (29, 22, 17), np.uint8)   # the page's dark background
    cv2.putText(image, text, (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (190, 180, 177), 2, cv2.LINE_AA)
    return image


def _put(q, item):
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


GOAL_YELLOW = (57, 215, 252)   # BGR: the page's yellow
GOAL_GREEN = (126, 211, 126)


def draw_goal(frame, R, t, K, dist, edge, error_deg, tol_deg, holding, project, edges):
    """Goal task: the goal orientation as a ghost cube where the cube is (yellow; green while the hand holds at a
    reached goal), its axes in the detection's colours, and the angle still to go."""
    color = GOAL_GREEN if holding else GOAL_YELLOW
    signs = np.array([[x, y, z] for z in (1, -1) for y in (1, -1) for x in (1, -1)], dtype=float)
    corners = project(signs * edge * 0.62 @ R.T + t, K, dist)
    if corners is not None:
        for a, b in edges:
            cv2.line(frame, tuple(corners[a].astype(int)), tuple(corners[b].astype(int)), color, 1, cv2.LINE_AA)
    axes = project([t] + [t + R[:, i] * edge * 1.15 for i in range(3)], K, dist)
    if axes is not None:
        for i, c in enumerate([(0, 0, 255), (0, 200, 0), (255, 80, 0)]):
            p0, p1 = tuple(axes[0].astype(int)), tuple(axes[i + 1].astype(int))
            cv2.line(frame, p0, p1, color, 5, cv2.LINE_AA)   # a yellow (green) rim: the goal's axes, not the cube's
            cv2.line(frame, p0, p1, c, 2, cv2.LINE_AA)
            cv2.circle(frame, p1, 5, color, -1, cv2.LINE_AA)
        label = "GOAL REACHED" if holding else ("goal" if error_deg is None else f"goal {error_deg:.0f} deg")
        right = float(np.max(corners[:, 0])) if corners is not None else float(axes[0][0])
        anchor = (int(right + 12), int(axes[0][1] + 6))   # beside the ghost cube, not over it
        cv2.putText(frame, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def _run(config, ctl_q, det_q, frame_q, stop):
    from cube_eval.detector import DEFAULT_CKPT, CubePoseEstimator, cube_corners
    from cube_eval.hud import CUBE_EDGES, project, render
    from cube_eval.vision import MockCamera, OakCamera, Recorder

    cube_edge = float(config.get("cube_edge", 0.045))
    if config.get("unassigned") and not config.get("mock"):
        # two cameras: none is opened until the page chose this station's (the first found could be the other's)
        det_q.put(("error", "no camera chosen (Settings, Devices)"))
        _put(frame_q, (time.time(), cv2.imencode(".jpg", _offline_frame("Choose the camera: Settings, Devices"))[1]
                       .tobytes()))
        while not stop.wait(0.5):
            pass
        return
    if config.get("mock"):
        camera = MockCamera(rate=float(config.get("mock_rate", 1.6)))
        detector = camera
    else:
        try:
            camera = OakCamera(config.get("exposure_us", 5000), config.get("iso", 400),
                               camera_id=config.get("camera_id", ""))
        except Exception as e:
            det_q.put(("error", f"no camera ({type(e).__name__}: {e}). Is the OAK plugged in (USB 3), and is "
                                f"camera_id right? Runs without a camera have no turn count."))
            _put(frame_q, (time.time(), cv2.imencode(".jpg", _offline_frame("No camera"))[1].tobytes()))
            while not stop.wait(0.5):
                pass
            return
        detector = CubePoseEstimator(config.get("detector_ckpt") or DEFAULT_CKPT, cube_edge,
                                     config.get("device", "auto"), symmetric=config.get("symmetric_cube", True))
    K, dist = camera.K, camera.dist
    det_q.put(("ready", dict(camera.info, K=np.asarray(K).tolist(),
                             detector_device=str(getattr(detector, "device", "mock")))))

    lock = threading.Lock()
    shared = dict(image=None, image_time=0.0, image_id=0, detection=None, detection_time=None)
    detection_times = deque(maxlen=60)

    def detect_loop():
        done = 0
        while not stop.is_set():
            with lock:
                image, image_id, stamp = shared["image"], shared["image_id"], shared["image_time"]
            if image is None or image_id == done:
                time.sleep(0.003)
                continue
            done = image_id
            try:
                result = detector.detect(image, K, dist)
            except Exception as e:  # one bad frame must not end the detection
                det_q.put(("warn", f"detector: {type(e).__name__}: {e}"))
                time.sleep(0.1)
                continue
            if result is None:
                continue
            R, t, corners, _ = result
            centre = project(t, K, dist)
            pixel = (float("nan"), float("nan")) if centre is None else (float(centre[0][0]), float(centre[0][1]))
            with lock:
                shared["detection"], shared["detection_time"] = (R, t, corners), stamp
                detection_times.append(stamp)
            det_q.put(("det", stamp, np.asarray(t).tolist(), Rotation.from_matrix(R).as_quat().tolist(), pixel))

    threading.Thread(target=detect_loop, daemon=True, name="detector").start()

    status, recorder, record_path = {}, None, None
    last_frame = 0.0
    while not stop.is_set():
        try:
            while True:
                update = ctl_q.get_nowait()
                if update.get("quit"):
                    stop.set()
                status.update(update)
        except queue.Empty:
            pass
        if status.get("cube_edge") and float(status["cube_edge"]) != cube_edge:
            cube_edge = float(status["cube_edge"])
            if hasattr(detector, "model_points"):  # the real detector: PnP with the new cube
                detector.model_points = cube_corners(cube_edge)
                detector.last_pose, detector.reference = None, None
        if config.get("mock"):
            camera.status = status
        image = camera.read()
        now = time.time()
        if image is None:
            time.sleep(0.002)
            continue
        with lock:
            shared["image"], shared["image_time"] = image, now
            shared["image_id"] += 1
            detection, detection_time = shared["detection"], shared["detection_time"]
        age = None if detection_time is None else now - detection_time
        frame = render(image, {}, detection, K, dist, cube_edge, age, 0.0, panel=False)
        if status.get("goal_R") is not None and detection is not None:
            draw_goal(frame, np.asarray(status["goal_R"], dtype=float), np.asarray(detection[1], dtype=float), K, dist,
                      cube_edge, status.get("goal_err"), status.get("goal_tol"), bool(status.get("holding")),
                      project, CUBE_EDGES)

        path = status.get("record")
        if path != record_path:
            if recorder is not None:
                recorder.close()
                if not recorder.ok:
                    det_q.put(("warn", f"could not write the video {record_path}"))
            recorder = Recorder(path) if path else None
            record_path = path
        if recorder is not None:
            recorder.pause(not status.get("record_on", True))
            recorder.write(frame)

        if now - last_frame >= 1.0 / FRAME_HZ:
            last_frame = now
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                _put(frame_q, (now, jpeg.tobytes()))
    if recorder is not None:
        recorder.close()
    camera.close()
