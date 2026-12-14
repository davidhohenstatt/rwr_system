"""One stand camera (the OAK used for exteroception) in a process of its own: its live colour image as JPEG frames for
the page. No detection.

The hand's part of the image is cut out on the camera from the 4K sensor image (zoom, center) and JPEG-encoded there:
sharp (about 2100x1200 at zoom 1.8), and only the encoded frames go over USB (the stands' OAKs run on USB 2). The
focus is fixed as in the evaluations (cube_eval.vision.OakCamera); the exposure is automatic unless set.

    frame_q  out: ("frame", time, JPEG bytes) of the newest frame (older ones are dropped), ("info", dict),
                  ("error", text)
"""

import queue
import signal
import sys
import time
import traceback
from pathlib import Path

FRAME_HZ = 20.0
JPEG_QUALITY = 80

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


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


def crop(image, zoom, center):
    """The part of image around center (x, y fractions) magnified zoom times (same aspect ratio), clamped inside."""
    if not zoom or zoom <= 1.0:
        return image
    h, w = image.shape[:2]
    cw, ch = int(w / zoom), int(h / zoom)
    x0 = int(min(max(center[0] * w - cw / 2, 0), w - cw))
    y0 = int(min(max(center[1] * h - ch / 2, 0), h - ch))
    return image[y0:y0 + ch, x0:x0 + cw]


SENSOR = (3840, 2160)   # THE_4_K
MJPEG_QUALITY = 90


class OakCrop:
    """The OAK's colour camera, the region (zoom, center) of its 4K image as MJPEG made on the camera."""

    def __init__(self, camera_id="", zoom=1.0, center=(0.5, 0.5), exposure_us=0, iso=400, fps=FRAME_HZ):
        import depthai as dai
        W, H = SENSOR
        zoom = max(1.0, float(zoom or 1.0))
        cw = int(W / zoom) // 32 * 32   # the MJPEG encoder: width a multiple of 32, height of 2
        ch = int(H / zoom) // 8 * 8
        x0 = min(max(center[0] * W - cw / 2, 0), W - cw)
        y0 = min(max(center[1] * H - ch / 2, 0), H - ch)
        pipeline = dai.Pipeline()
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_4_K)
        cam.setFps(fps)
        cam.setVideoSize(cw, ch)
        cam.setSensorCrop(x0 / W, y0 / H)   # top left of the video region, as fractions of the image
        cam.initialControl.setManualFocus(130)  # as cube_eval.vision.OakCamera: sharp at the hand's distance
        if exposure_us and exposure_us > 0:
            cam.initialControl.setManualExposure(int(exposure_us), int(iso))
        enc = pipeline.create(dai.node.VideoEncoder)
        enc.setDefaultProfilePreset(fps, dai.VideoEncoderProperties.Profile.MJPEG)
        enc.setQuality(MJPEG_QUALITY)
        cam.video.link(enc.input)
        out = pipeline.createXLinkOut()
        out.setStreamName("mjpeg")
        enc.bitstream.link(out.input)
        self.device = dai.Device(pipeline, dai.DeviceInfo(camera_id)) if camera_id else dai.Device(pipeline)
        self.queue = self.device.getOutputQueue("mjpeg", maxSize=2, blocking=False)
        self.info = dict(camera=self.device.getDeviceName(), camera_id=self.device.getMxId(),
                         usb=str(self.device.getUsbSpeed()).split(".")[-1], size=f"{cw}x{ch}")

    def read_jpeg(self):
        msg = self.queue.tryGet()
        return None if msg is None else bytes(msg.getData())

    def close(self):
        self.device.close()


def run(name, camera_id, exposure_us, iso, frame_q, stop, zoom=1.0, center=(0.5, 0.5)):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the app stops this process
    sys.path.insert(0, str(REPO / "experiments/rl_inference"))
    camera = None
    try:
        try:
            camera = OakCrop(camera_id or "", zoom, center, int(exposure_us or 0), int(iso or 400))
        except Exception as e:
            _put(frame_q, ("error", f"{name}: no stand camera ({type(e).__name__}: {e}). Plugged in? In use by "
                                    f"another app? camera_id right (--list-devices)?"))
            return
        _put(frame_q, ("info", dict(camera.info)))
        while not stop.is_set():
            jpeg = camera.read_jpeg()
            if jpeg is None:
                time.sleep(0.004)
                continue
            _put(frame_q, ("frame", time.time(), jpeg))
    except Exception as e:
        _put(frame_q, ("error", f"{name} camera: {type(e).__name__}: {e}\n{traceback.format_exc()}"))
    finally:
        if camera is not None:
            try:
                camera.close()
            except Exception:
                pass


def list_cameras():
    """[(MxID, name, state)] of the OAK cameras plugged in."""
    import depthai as dai
    return [(d.getMxId(), getattr(d, "name", ""), str(d.state).split(".")[-1]) for d in dai.Device.getAllAvailableDevices()]
