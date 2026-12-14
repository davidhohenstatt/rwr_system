#!/usr/bin/env python3
"""Mirror app: the laptop camera reads your hand (MediaPipe) and the baby hand and the big ORCA v2 hand, both plugged
into this laptop, copy its pose, side by side, in a web page (the competition app's look).

    python experiments/teleop_camera/mirror_app/app.py                    # both hands, the laptop camera
    python experiments/teleop_camera/mirror_app/app.py --mock             # no hands (mock nodes); the camera
    python experiments/teleop_camera/mirror_app/app.py --mock --replay ../../teleop_sessions/20261212_185207
                                                                          # no hardware at all: a recorded session
    python experiments/teleop_camera/mirror_app/app.py --only baby        # one hand
    python experiments/teleop_camera/mirror_app/app.py --list-devices     # serial ports and cameras

Settings: experiments/cfgs/mirror_app.yaml (the serial port of each hand: REQUIRED with both plugged in).

The page opens in its own window (--no-browser: none; http://localhost:8766). Ctrl+C here stops everything with the
torque off.

Processes: this one (camera, web server), and per hand one (hand_proc.py: its own ROS domain, the hand controller,
the retargeter, the commands). The camera points go through the same steps as mediapipe_node.py (scale normalised,
forearm point added, contact_depth_fix), each hand retargets them as retargeter_node.py does (retarget mode angles:
angle_mapping_<hand>_webcam.yaml; fingertips: mano_adjustment_<hand>[_webcam].yaml) with the One Euro filter.
"""

import argparse
import json
import math
import mimetypes
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STATIC = HERE / "static"
DEFAULT_CONFIG = REPO / "experiments/cfgs/mirror_app.yaml"
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
STYLES = dict(info="", ok="32", warn="33", error="31;1", head="36;1")
LOG_KEEP = 400
POINTS_HZ = 40.0      # mediapipe_node.py's ingress rate
FRAME_HZ = 15.0       # the page's camera image

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src/ingress/webcam"))


def repo_path(value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else REPO / path


def clean(value):
    """JSON-safe: NaN and infinity -> None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    return value


# ---------------------------------------------------------------------------------------------------- camera points
def normalize_scale(keypoints):
    """mediapipe_node.py's normalize_scale: the mean wrist->knuckle length set to 0.09 (the scale jitters)."""
    wrist = keypoints[0]
    mean = np.mean([np.linalg.norm(wrist - keypoints[i]) for i in (5, 9, 13, 17)])
    return (keypoints - wrist) * (0.09 / mean) + wrist


def add_forearm(keypoints):
    """mediapipe_node.py's add_forearm_keypoint: the 21 MediaPipe points -> the 22 MANO points."""
    wrist, middle_base = keypoints[0], keypoints[9]
    return np.vstack((wrist + (wrist - middle_base), keypoints))


SKELETON = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (8, 9), (6, 10), (10, 11), (11, 12), (12, 13),
            (10, 14), (14, 15), (15, 16), (16, 17), (14, 18), (18, 19), (19, 20), (20, 21), (1, 18), (0, 1)]


def draw_points(points, size=(640, 480), note=""):
    """A drawing of the 22 points seen from the camera (x right, y down), mirrored like the camera image."""
    import cv2
    w, h = size
    img = np.full((h, w, 3), (28, 22, 18), np.uint8)
    if points is not None:
        p = points[:, :2] - points[1, :2]
        px = np.c_[w / 2 - p[:, 0] * 1800, h * 0.62 + p[:, 1] * 1800].astype(int)
        for a, b in SKELETON:
            cv2.line(img, tuple(px[a]), tuple(px[b]), (0, 215, 252), 3, cv2.LINE_AA)
        for q in px[1:]:
            cv2.circle(img, tuple(q), 5, (248, 241, 241), -1, cv2.LINE_AA)
    cv2.putText(img, note, (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 180, 177), 1, cv2.LINE_AA)
    return img


class Source:
    """The camera thread: points to the hands (shared array) and a JPEG for the page."""

    def __init__(self, app, shared, camera_index=0, replay=None, depth_fix=True, rate=1.0):
        self.app, self.shared = app, shared
        self.depth_fix, self.camera_index, self.replay, self.rate = depth_fix, camera_index, replay, rate
        self.seq = 0
        self.points_times = deque(maxlen=80)
        self.last_points_t = 0.0
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True, name="camera")

    def start(self):
        self.thread.start()

    def push(self, points):
        from contact_depth_fix import fix_pinch_depth
        points = add_forearm(normalize_scale(points)) if len(points) == 21 else points
        pinch_w = 0.0
        if self.depth_fix:
            points, pinch_w, _ = fix_pinch_depth(points)
        now = time.time()
        self.seq += 1
        with self.shared.get_lock():
            self.shared[0], self.shared[1] = float(self.seq), now
            self.shared[2:] = [float(v) for v in np.asarray(points, dtype=np.float64).ravel()]
        self.points_times.append(now)
        self.last_points_t = now
        return points, pinch_w

    def status(self):
        now = time.time()
        times = [t for t in self.points_times if now - t <= 2.0]
        return dict(source="replay" if self.replay else f"camera {self.camera_index}", error=self.error,
                    hz=round(len(times) / 2.0, 1), hand_seen=bool(now - self.last_points_t < 0.4),
                    depth_fix=self.depth_fix)

    def run(self):
        try:
            self.run_replay() if self.replay else self.run_camera()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.app.log(f"camera: {self.error}", "error")

    def run_camera(self):
        import cv2
        from webcam_mediapipe_ingress import MediaPipeTracker
        tracker = MediaPipeTracker(render_annotated_frame=True, camera_index=self.camera_index)
        tracker.start()
        self.app.log(f"camera {self.camera_index} open, MediaPipe running", "ok")
        last_kp, last_frame = None, 0.0
        try:
            while not self.app.stopping:
                kp = tracker.get_keypoint_positions()
                if kp is not None and kp is not last_kp:
                    last_kp = kp
                    self.push(np.asarray(kp, dtype=np.float64))
                now = time.time()
                if now - last_frame >= 1.0 / FRAME_HZ:
                    frame = tracker.get_annotated_frame()
                    if frame is not None:
                        last_frame = now
                        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok:
                            self.app.set_frame(jpeg.tobytes())
                if not tracker.thread.is_alive():
                    raise RuntimeError("the camera thread stopped (camera unplugged or in use?)")
                time.sleep(1.0 / POINTS_HZ / 2)
        finally:
            tracker.stop()

    def run_replay(self):
        import cv2
        path = Path(self.replay)
        d = np.load(path / "session.npz")
        mano, t = d["mano"].astype(np.float64), d["mano_t"].astype(np.float64)
        labels = d["label_mano"] if "label_mano" in d.files else np.array([""] * len(mano))
        self.app.log(f"replaying {path.name}: {len(mano)} frames, {t[-1] - t[0]:.0f} s, in a loop", "ok")
        last_frame = 0.0
        while not self.app.stopping:
            t0 = time.time()
            for i in range(len(mano)):
                if self.app.stopping:
                    return
                wait = (t[i] - t[0]) / self.rate - (time.time() - t0)
                if wait > 0:
                    time.sleep(wait)
                pts, _ = self.push(mano[i])
                now = time.time()
                if now - last_frame >= 1.0 / FRAME_HZ:
                    last_frame = now
                    note = f"replay {path.name}  {t[i] - t[0]:6.1f} s  {labels[i] or ''}"
                    ok, jpeg = cv2.imencode(".jpg", draw_points(pts, note=note), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        self.app.set_frame(jpeg.tobytes())


# ---------------------------------------------------------------------------------------------------- the app
class App:
    def __init__(self, config, args):
        self.config, self.args = config, args
        self.common = dict(config.get("common") or {})
        names = list(config.get("layout") or config["hands"].keys())
        if args.only:
            names = [n for n in names if n == args.only]
        self.names = names
        self.hands = {n: dict(config["hands"][n]) for n in names}
        self.status = {n: dict(name=n, state="starting", message="starting") for n in names}
        self.logs = deque(maxlen=LOG_KEEP)
        self.log_seq = 0
        self.lock = threading.Lock()
        self.frames, self.frame_seq = {"camera": None}, 0   # stream name -> (sequence, JPEG)
        self.extero = {}      # hand -> dict(process, queue, info, error, times)
        self.extero_stop = None
        self.frame_cond = threading.Condition()
        self.stopping = False
        self.ctx = multiprocessing.get_context("spawn")
        self.shared = self.ctx.Array("d", 2 + 66)
        self.procs, self.cmd_qs = {}, {}
        self.out_q = self.ctx.Queue()
        self.models = {}  # the 3D view's meshes, per hand (viz_model.Model)
        cam = self.common.get("camera") or {}
        self.source = Source(self, self.shared, camera_index=int(args.camera if args.camera is not None
                                                                   else cam.get("index", 0)),
                             replay=args.replay, depth_fix=bool(cam.get("depth_fix", True)), rate=args.rate)

    def log(self, text, level="info", hand=None):
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            self.log_seq += 1
            self.logs.append(dict(seq=self.log_seq, t=stamp, level=level, hand=hand, text=text))
        prefix = f"[{hand}] " if hand else ""
        line = f"{stamp} {prefix}{text}"
        if COLOR and STYLES.get(level):
            line = f"\033[{STYLES[level]}m{line}\033[0m"
        print(line, flush=True)

    def set_frame(self, jpeg, name="camera"):
        with self.frame_cond:
            self.frame_seq += 1
            self.frames[name] = (self.frame_seq, jpeg)
            self.frame_cond.notify_all()

    def start_extero(self):
        """A process per hand's stand camera (OAK): camera_id from the config; empty ids take the cameras plugged in,
        in the order depthai lists them (then the page may show them swapped: set camera_id)."""
        import extero
        cfg = self.common.get("extero") or {}
        if self.args.no_extero or cfg.get("enabled") is False:
            return
        wanted = {n: str(self.hands[n].get("camera_id") or "") for n in self.names}
        if not all(wanted.values()):
            try:
                found = [c[0] for c in extero.list_cameras()]
            except Exception as e:
                self.log(f"stand cameras: cannot list them ({type(e).__name__}: {e})", "warn")
                found = []
            free = [c for c in found if c not in wanted.values()]
            for n in self.names:
                if not wanted[n]:
                    if not free:
                        self.log(f"no stand camera left for the {n} hand", "warn", n)
                        continue
                    wanted[n] = free.pop(0)
                    if len(self.names) > 1:
                        self.log(f"stand camera {wanted[n]} (no camera_id in mirror_app.yaml: maybe the other hand's)",
                                 "warn", n)
        self.extero_stop = self.ctx.Event()
        for n, cid in wanted.items():
            if not cid:
                continue
            q = self.ctx.Queue(maxsize=3)
            p = self.ctx.Process(target=extero.run, name=f"extero-{n}", daemon=True,
                                 args=(n, cid, self.hands[n].get("exposure_us", cfg.get("exposure_us", 0)),
                                       self.hands[n].get("iso", cfg.get("iso", 400)), q, self.extero_stop,
                                       float(self.hands[n].get("camera_zoom", cfg.get("zoom", 1.0)) or 1.0),
                                       tuple(self.hands[n].get("camera_center", cfg.get("center", [0.5, 0.5])))))
            p.start()
            self.extero[n] = dict(process=p, queue=q, info=None, error=None, times=deque(maxlen=60), camera_id=cid)
            self.frames[f"extero_{n}"] = None
            threading.Thread(target=self.pump_extero, args=(n,), daemon=True, name=f"extero-{n}").start()

    def pump_extero(self, n):
        e = self.extero[n]
        while not self.stopping:
            try:
                item = e["queue"].get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            if item[0] == "frame":
                e["times"].append(item[1])
                self.set_frame(item[2], f"extero_{n}")
            elif item[0] == "info":
                e["info"] = item[1]
                self.log(f"stand camera {item[1].get('camera_id')} ({item[1].get('camera')}, USB {item[1].get('usb')}, {item[1].get('size')})",
                         "ok", n)
            elif item[0] == "error":
                e["error"] = item[1].split("\n")[0]
                self.log(item[1], "error", n)

    def extero_status(self):
        now = time.time()
        return {n: dict(error=e["error"], camera_id=e["camera_id"],
                        hz=round(len([t for t in e["times"] if now - t <= 2.0]) / 2.0, 1))
                for n, e in self.extero.items()}

    def start(self):
        import hand_proc
        mock = self.args.mock
        for n in self.names:
            q = self.ctx.Queue()
            p = self.ctx.Process(target=hand_proc.run, name=f"hand-{n}",
                                 args=(n, self.hands[n], self.common, q, self.out_q, self.shared, mock), daemon=False)
            p.start()
            self.procs[n], self.cmd_qs[n] = p, q
            self.log(f"{n}: process {p.pid}, ROS domain {self.hands[n]['ros_domain_id']}"
                     + (" (mock hand)" if mock else f", port {self.hands[n].get('port') or 'config.yaml (auto)'}"))
        threading.Thread(target=self.pump, daemon=True, name="pump").start()
        threading.Thread(target=self.load_models, daemon=True, name="models").start()
        self.source.start()
        self.start_extero()

    def load_models(self):
        """The hands' meshes for the 3D view (simplified once, then cached in ~/.cache/rwr_mirror_app/meshes)."""
        from hand_proc import HAND_CFG
        from viz_model import Model
        for n in self.names:
            try:
                m = Model(HAND_CFG[self.hands[n]["hand"]])
                for v in m.visuals:
                    m.mesh(v["id"])
                self.models[n] = m
            except Exception as e:
                self.log(f"3D model: {type(e).__name__}: {e}", "warn", n)

    def pump(self):
        while not self.stopping:
            try:
                item = self.out_q.get(timeout=0.5)
            except queue.Empty:
                for n, p in self.procs.items():
                    if not p.is_alive() and self.status[n].get("state") not in ("off", "dead"):
                        self.status[n] = dict(self.status[n], state="dead", message=f"process ended ({p.exitcode})")
                        self.log(f"the process ended (exit code {p.exitcode})", "error", n)
                continue
            except (EOFError, OSError):
                return
            if item[0] == "status":
                self.status[item[1]] = item[2]
            elif item[0] == "log":
                _, n, level, text = item
                self.log(text, level, n)

    def send(self, name, **command):
        if name in self.cmd_qs and self.procs[name].is_alive():
            self.cmd_qs[name].put(command)

    def command(self, body):
        cmd = body.get("cmd")
        target = body.get("hand", "all")
        names = self.names if target == "all" else [target]
        for n in names:
            if n not in self.names:
                raise ValueError(f"unknown hand {n}")
        if cmd in ("follow", "stop", "park", "estop", "restart_controller", "reload_mapping"):
            for n in names:
                if n not in self.procs or not self.procs[n].is_alive():
                    raise RuntimeError(f"{n}: its process is not running (see Events)")
                self.send(n, cmd=cmd)
            if cmd != "estop":
                self.log(f"{cmd} ({', '.join(names)})")
            if cmd == "estop":
                self.log(f"E-STOP ({', '.join(names)})", "warn")
        elif cmd == "set":
            settings = {k: body[k] for k in ("mode", "min_cutoff", "beta", "max_speed", "wrist_deg") if k in body}
            for n in names:
                self.send(n, cmd="set", **settings)
        elif cmd == "depth_fix":
            self.source.depth_fix = bool(body.get("on"))
            self.log(f"contact depth fix {'on' if self.source.depth_fix else 'off'}")
        else:
            raise ValueError(f"unknown command {cmd!r}")
        return dict(ok=True)

    def page_config(self):
        return dict(layout=self.names, hands={n: dict(label=self.hands[n].get("label", n), hand=self.hands[n]["hand"],
                                                       color=self.hands[n].get("color", "yellow"),
                                                       description=self.hands[n].get("description", ""))
                                               for n in self.names},
                    mock=bool(self.args.mock), replay=bool(self.args.replay),
                    extero=[n for n in self.names if f"extero_{n}" in self.frames])

    def page_state(self, log_after=0):
        with self.lock:
            logs = [e for e in self.logs if e["seq"] > log_after]
        return clean(dict(hands=self.status, camera=self.source.status(), extero=self.extero_status(), log=logs,
                          time=time.time()))

    def shutdown(self):
        if self.stopping:
            return
        self.log("shutting down: torque off on every hand", "head")
        for n in self.names:
            self.send(n, cmd="shutdown")
        deadline = time.time() + 25.0
        for n, p in self.procs.items():
            p.join(timeout=max(0.5, deadline - time.time()))
            if p.is_alive():
                self.log(f"{n}: the process did not end: terminating it", "warn")
                p.terminate()
                p.join(timeout=3.0)
        if self.extero_stop is not None:
            self.extero_stop.set()
            for e in self.extero.values():
                e["process"].join(timeout=5.0)
                if e["process"].is_alive():
                    e["process"].terminate()
        self.stopping = True
        with self.frame_cond:
            self.frame_cond.notify_all()


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send_json(self, data, code=200):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path):
            if not path.is_file():
                self.send_error(404)
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            parts = url.path.strip("/").split("/")
            try:
                if url.path in ("/", "/index.html"):
                    self.send_file(STATIC / "index.html")
                elif parts[0] == "static" and len(parts) == 2 and ".." not in parts[1]:
                    self.send_file(STATIC / parts[1])
                elif url.path == "/api/config":
                    self.send_json(app.page_config())
                elif url.path == "/api/state":
                    after = int((parse_qs(url.query).get("log_after") or ["0"])[0])
                    self.send_json(app.page_state(after))
                elif parts[0] == "api" and len(parts) == 3 and parts[1] == "model":
                    m = app.models.get(parts[2])
                    self.send_json(m.describe() if m else dict(loading=True))
                elif parts[0] == "mesh" and len(parts) == 3 and parts[1] in app.models:
                    vid = parts[2].removesuffix(".bin")
                    m = app.models[parts[1]]
                    if vid not in {v["id"] for v in m.visuals}:
                        self.send_error(404)
                        return
                    data = m.mesh(vid)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "max-age=3600")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif parts[0] == "stream" and len(parts) == 2 and parts[1].removesuffix(".mjpg") in app.frames:
                    self.stream(parts[1].removesuffix(".mjpg"))
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            if urlparse(self.path).path != "/api/cmd":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                self.send_json(clean(app.command(body)))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                app.log(f"command: {type(e).__name__}: {e}", "error")
                self.send_json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 400)

        def stream(self, name):
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = None
            while not app.stopping:
                with app.frame_cond:
                    app.frame_cond.wait_for(lambda: (app.frames[name] is not None and app.frames[name][0] != last)
                                            or app.stopping, timeout=1.0)
                    item = app.frames[name]
                if item is None or item[0] == last:
                    continue
                last = item[0]
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(item[1])).encode() + b"\r\n\r\n" + item[1] + b"\r\n")

    return Handler


# ---------------------------------------------------------------------------------------------------- start-up
def list_devices():
    by_id = Path("/dev/serial/by-id")
    print("Serial ports (hands' motor buses; put one in each hand's `port:`):")
    if by_id.is_dir() and any(by_id.iterdir()):
        for p in sorted(by_id.iterdir()):
            # an ORCA board has two: -if00 the motor bus (the one to use), -if02 its sensors
            role = "  <- motor bus: use this" if p.name.endswith("-if00") else ("  (sensors, not this)" if p.name.endswith("-if02") else "")
            print(f"  {p}  -> {os.path.realpath(p)}{role}")
    else:
        print("  none in /dev/serial/by-id")
    print("Stand cameras (OAK; each hand's camera_id):")
    try:
        import extero
        cams = extero.list_cameras()
        for cid, name, state in cams:
            print(f"  {cid}  {name}  {state}")
        if not cams:
            print("  none")
    except Exception as e:
        print(f"  cannot list them: {type(e).__name__}: {e}")
    print("Cameras (common.camera.index, or --camera N):")
    for p in sorted(Path("/dev").glob("video*")):
        name = Path(f"/sys/class/video4linux/{p.name}/name")
        print(f"  {p}  {name.read_text().strip() if name.exists() else ''}")


def open_window(url):
    for exe in ("google-chrome", "chromium", "chromium-browser"):
        path = subprocess.run(["which", exe], capture_output=True, text=True).stdout.strip()
        if path:
            return subprocess.Popen([path, f"--app={url}", "--user-data-dir=" + str(Path.home() / ".cache/rwr_mirror_app/browser"),
                                     "--no-first-run", "--no-default-browser-check", "--start-maximized",
                                     "--password-store=basic"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
    webbrowser.open(url)
    return None


def preflight(config, names, args):
    problems = []
    if args.mock:
        return problems
    ports = [config["hands"][n].get("port") or "" for n in names]
    if len(names) > 1 and not all(ports):
        problems.append("both hands plugged in need their own `port:` in experiments/cfgs/mirror_app.yaml "
                        "(--list-devices shows them): `port: auto` cannot tell the two hands apart")
    for n, port in zip(names, ports):
        if port and not Path(port).exists():
            problems.append(f"{n}: port {port} does not exist (plugged in? --list-devices)")
    if len(set(p for p in ports if p)) < len([p for p in ports if p]):
        problems.append("two hands have the same port")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--mock", action="store_true", help="no hands: the mock hand nodes (joints follow the commands)")
    ap.add_argument("--replay", help="a recorded session folder (record_session.py) instead of the camera")
    ap.add_argument("--rate", type=float, default=1.0, help="--replay speed")
    ap.add_argument("--camera", type=int, help="camera index (default: the config's)")
    ap.add_argument("--only", help="one hand (a name from the config's hands)")
    ap.add_argument("--port", type=int, help="the page's port (default: the config's http_port)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-extero", action="store_true", help="no stand cameras (OAK)")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args(argv)
    if args.list_devices:
        list_devices()
        return
    config = yaml.safe_load(Path(args.config).read_text())
    if args.only and args.only not in config["hands"]:
        ap.error(f"--only {args.only}: one of {', '.join(config['hands'])}")
    app = App(config, args)
    problems = preflight(config, app.names, args)
    if problems:
        for p in problems:
            app.log(p, "error")
        sys.exit(2)

    port = args.port or int(app.common.get("http_port", 8766))
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="http").start()
    url = f"http://localhost:{port}"
    app.log(f"page: {url}", "head")
    app.start()
    window = None if args.no_browser else open_window(url)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while not stop.is_set():
            stop.wait(0.5)
    finally:
        app.shutdown()
        server.shutdown()
        if window is not None and window.poll() is None:
            try:
                os.killpg(window.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        app.log("done", "ok")


if __name__ == "__main__":
    main()
