#!/usr/bin/env python3
"""Hand competition: the big ORCA v2 hand and the baby hand side by side, each in its stand with its camera, in a web
page (ETH design) that runs on this computer.

    python experiments/rl_inference/competition/app.py                 # both hands and cameras (competition.yaml)
    python experiments/rl_inference/competition/app.py --mock          # rehearsal without hardware
    python experiments/rl_inference/competition/app.py --only baby     # one stand
    python experiments/rl_inference/competition/app.py --list-devices  # serial ports and OAK cameras plugged in

The page opens in its own window (--fullscreen: full screen; --no-browser: none). Ctrl+C here stops everything
with the torque off and closes the window.

Four competitions (experiments/cfgs/competition.yaml, modes): both hands turn the small cube about z; each hand its own
cube about z, about x, about y. The direction (+ or -) is chosen in the page, and for each hand one of the mode's best
models, which runs with the settings it was trained with (servo ramp, current limit, action alpha, speed) unless they
are changed in the page.

Processes: this one (the web server and the competition), and per stand a station process (station.py: its own ROS
domain, the hand controller, the policy loop, the run's files) and a camera process (camera.py: OAK camera, cube
detector, video). Results: logs/competition/<session>/ (a folder per run as demo.py writes it) and competition.csv.
"""

import argparse
import csv
import json
import math
import mimetypes
import multiprocessing
import os
import shlex
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

HERE = Path(__file__).resolve().parent
RL = HERE.parent
REPO = RL.parents[1]
STATIC = HERE / "static"
DEFAULT_CONFIG = REPO / "experiments/cfgs/competition.yaml"
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
STYLES = dict(info="", ok="32", warn="33", error="31;1", head="36;1")
STATION_COLORS = dict(big="turq", baby="yellow")
LOG_KEEP = 400

sys.path.insert(0, str(RL))


def repo_path(value):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else REPO / path


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def clean(value):
    """JSON-safe: NaN and infinity -> None (the browser's JSON.parse rejects them)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    return value


def training_info(policy_path):
    try:
        return json.loads(Path(policy_path).with_suffix(".json").read_text()).get("training") or {}
    except (OSError, ValueError):
        return {}


def model_name(path):
    return Path(path).stem.removesuffix("_policy")


# ---------------------------------------------------------------------------------------------------- the catalogue
class Catalog:
    """The modes' model lists, with each model's training info, and every other policy file of a hand."""

    def __init__(self, config):
        self.config = config
        self.modes = config["modes"]
        self.stations = config["stations"]

    def trained(self, path, axis):
        info = training_info(repo_path(path))
        cr = ((info.get("commands") or {}).get("continuous_rotation") or {})
        rng = cr.get("angular_vel_range")
        top = None
        if rng:
            try:
                top = float(rng["xyz".index(axis)])
            except (TypeError, ValueError, IndexError):
                top = None
        probs = cr.get("axis_probs")
        direction = cr.get("direction")
        pose = (info.get("commands") or {}).get("object_pose")
        return dict(action_alpha=info.get("action_alpha"), speed_top=top, axis_probs=probs,
                    direction=None if direction is None else float(direction),
                    range=rng, delta=info.get("action_max_step"),
                    goal=pose is not None, goal_mode=(pose or {}).get("goal_mode"))

    def entries(self, mode, station):
        axis = self.modes[mode].get("axis") or "z"
        out = []
        for e in (self.modes[mode].get("models") or {}).get(station) or []:
            path = e["model"]
            out.append(dict(model=path, name=model_name(path), exists=repo_path(path).exists(),
                            servo_acc=e.get("servo_acc"), max_current=e.get("max_current"),
                            action_alpha=e.get("action_alpha"), speed=e.get("speed"),
                            results=e.get("results") or ({"+": e["result"], "-": e["result"]} if e.get("result")
                                                         else {}),
                            note=e.get("note", ""), curated=True, trained=self.trained(path, axis),
                            goal_mode=e.get("goal_mode"), goal_tolerance_deg=e.get("goal_tolerance_deg"),
                            goal_hold_s=e.get("goal_hold_s")))
        return out

    def others(self, station):
        names = []
        for d in self.stations[station].get("model_dirs") or []:
            folder = repo_path(d)
            if folder.is_dir():
                names += [rel(p) for p in sorted(folder.glob("*_policy.pt"))]
        return names

    def entry(self, mode, station, path):
        """The mode's entry of a model, or one with the defaults (a model from the full list)."""
        for e in self.entries(mode, station):
            if e["model"] == path:
                return e
        axis = self.modes[mode].get("axis") or "z"
        return dict(model=path, name=model_name(path), exists=repo_path(path).exists(), servo_acc=None,
                    max_current=None, action_alpha=None, speed=None, results={}, note="Not in this mode's list.",
                    curated=False, trained=self.trained(path, axis), goal_mode=None, goal_tolerance_deg=None,
                    goal_hold_s=None)


SPEC_IGNORE = ("duration", "warnings", "expected")


def same_spec(a, b):
    """Two specs run the same (the duration is sent with Start, so it may change after Prepare)."""
    if a is None or b is None:
        return False
    return {k: v for k, v in a.items() if k not in SPEC_IGNORE} == {k: v for k, v in b.items() if k not in SPEC_IGNORE}


def run_spec(catalog, common, mode, direction, station, selection, duration):
    """What a station runs: the model with its trained settings, the page's changes on top, and warnings.
    A mode with task: goals (orientation tracking) has no axis and no direction: the hand turns the cube to goal
    orientations, holds still goal_hold_s at each one reached, and its score is the goals reached."""
    m = catalog.modes[mode]
    goals_task = m.get("task", "spin") == "goals"
    axis = "z" if goals_task else m["axis"]
    entry = catalog.entry(mode, station, selection["model"])
    trained = entry["trained"]
    over = selection.get("overrides") or {}
    alpha_trained = trained["action_alpha"] if trained["action_alpha"] is not None else 0.2
    alpha = over.get("action_alpha", entry["action_alpha"] if entry["action_alpha"] is not None else alpha_trained)
    servo_acc = over["servo_acc"] if "servo_acc" in over else entry["servo_acc"]
    max_current = over["max_current"] if "max_current" in over else entry["max_current"]
    cube = m["cube"][station]
    warnings = []
    if abs(float(alpha) - float(alpha_trained)) > 1e-9:
        warnings.append(f"action alpha {float(alpha):g}, trained with {float(alpha_trained):g}")
    goal = {}
    if goals_task:
        speed = 0.0
        if not trained["goal"]:
            warnings.append("not a goal-orientation policy")
        defaults = dict(goal_mode=entry["goal_mode"] or m.get("goal_mode") or trained["goal_mode"] or "uniform",
                        goal_tolerance_deg=float(entry["goal_tolerance_deg"] if entry["goal_tolerance_deg"] is not None
                                                 else m.get("goal_tolerance_deg", 23.0)),
                        goal_hold_s=float(entry["goal_hold_s"] if entry["goal_hold_s"] is not None
                                          else m.get("goal_hold_s", 2.0)))
        goal = {k: over.get(k, v) for k, v in defaults.items()}
        goal["goal_tolerance_deg"] = float(goal["goal_tolerance_deg"])
        goal["goal_hold_s"] = max(0.0, float(goal["goal_hold_s"]))
        if goal["goal_mode"] not in ("uniform", "face90"):
            goal["goal_mode"] = defaults["goal_mode"]
        if trained["goal_mode"] and goal["goal_mode"] not in (trained["goal_mode"], entry["goal_mode"]) \
                and "goal_mode" not in over:  # a change on the page: the warning below
            warnings.append(f"{goal['goal_mode']} goals, trained with {trained['goal_mode']}")
        if entry["curated"]:
            for k, label, unit in (("goal_tolerance_deg", "goal tolerance", " deg"), ("goal_hold_s", "hold", " s")):
                if k in over and abs(goal[k] - defaults[k]) > 1e-9:
                    warnings.append(f"{label} {goal[k]:g}{unit}, tested with {defaults[k]:g}{unit}")
            if "goal_mode" in over and over["goal_mode"] != defaults["goal_mode"]:
                warnings.append(f"{goal['goal_mode']} goals, tested with {defaults['goal_mode']}")
    else:
        speed_default = entry["speed"] if entry["speed"] is not None else (trained["speed_top"] or 1.0)
        speed = abs(float(over.get("speed", speed_default)))
        if trained["goal"]:
            warnings.append("a goal-orientation policy, not a spin policy")
        if trained["direction"] == 1.0 and direction < 0:
            warnings.append(f"trained to turn +{axis} only")
        probs = trained["axis_probs"]
        if probs is not None:
            if not probs["xyz".index(axis)]:
                warnings.append(f"never trained about {axis}")
        elif axis != "z":
            warnings.append(f"trained about z only")
        tested = float(entry["speed"]) if entry["speed"] is not None else None
        if trained["speed_top"] is not None and speed > trained["speed_top"] + 1e-9 and (tested is None or speed > tested + 1e-9):
            warnings.append(f"{speed:g} rad/s is above the training range (up to {trained['speed_top']:g})")
        if entry["curated"] and "speed" in over and entry["speed"] is not None and abs(speed - float(entry["speed"])) > 1e-9:
            warnings.append(f"speed {speed:g} rad/s, tested at {float(entry['speed']):g}")
    if entry["curated"]:
        if "servo_acc" in over and over["servo_acc"] != entry["servo_acc"]:
            warnings.append(f"servo ramp {over['servo_acc'] if over['servo_acc'] is not None else 'config'}, "
                            f"tested with {entry['servo_acc'] if entry['servo_acc'] is not None else 'config'}")
        if "max_current" in over and over["max_current"] != entry["max_current"]:
            warnings.append(f"max current {over['max_current'] or 'config'}, tested with "
                            f"{entry['max_current'] or 'config'}")
    if not entry["exists"]:
        warnings.append("policy file missing")
    sign = "" if goals_task else ("+" if direction > 0 else "-")
    return dict(model=entry["model"], model_name=entry["name"], mode=mode, task="goals" if goals_task else "spin",
                axis=axis, direction=sign, speed=speed * (1 if direction > 0 else -1), action_alpha=float(alpha),
                servo_acc=None if servo_acc is None else int(servo_acc),
                max_current=None if max_current is None else int(max_current),
                cube=cube, cube_edge=float(catalog.config["cubes"][cube]), duration=float(duration),
                expected=(entry["results"] or {}).get(sign or "+", ""), warnings=warnings, **goal)


# ---------------------------------------------------------------------------------------------------- the app
class App:
    def __init__(self, config, args):
        self.config, self.args = config, args
        self.common = config.get("common") or {}
        self.catalog = Catalog(config)
        order = config.get("layout") or list(config["stations"])   # the page's stations, left to right
        order += [n for n in config["stations"] if n not in order]
        self.names = [n for n in order if n in config["stations"] and (not args.only or n in args.only)]
        self.out = repo_path(self.common.get("out", "logs/competition"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.session_dir = self.out / f"{datetime.now():%Y%m%d_%H%M%S}_competition"
        # which USB hand board and which camera each station uses: competition.yaml's port / camera_id, else the
        # last choice made on the page (devices.json); with two real hands (cameras) nothing is guessed
        self.real_hands = not (args.mock or args.mock_hand)
        self.real_cameras = not (args.mock or args.mock_camera)
        saved_devices = self.load_devices()
        config["stations"] = {n: dict(s) for n, s in config["stations"].items()}
        for n in self.names:
            st, mine = config["stations"][n], saved_devices.get(n) or {}
            if not st.get("port") and mine.get("port") and Path(mine["port"]).exists():
                st["port"] = mine["port"]
            if not st.get("camera_id") and mine.get("camera_id"):
                st["camera_id"] = mine["camera_id"]
            st["require_port"] = self.real_hands and len(self.names) > 1
            st["require_camera"] = self.real_cameras and len(self.names) > 1
        self.lock = threading.RLock()
        self.status = {n: dict(name=n, state="offline", message="not started") for n in self.names}
        self.frames = {n: None for n in self.names}
        self.frame_cond = threading.Condition()
        self.logs = deque(maxlen=LOG_KEEP)
        self.log_id = 0
        self.procs = {}
        self.queues = {}
        self.camera_swaps = set()   # stations whose camera process is being replaced (not a crash)
        self.stopping = False
        self.round = 0
        self.rounds = []          # finished rounds, newest last
        self.current = None       # the round going on: dict(round, mode, direction, stations, specs, started)
        self.countdown_t0 = None
        modes = list(self.catalog.modes)
        saved = self.load_selection()
        self.mode = saved.get("mode") if saved.get("mode") in modes else modes[0]
        # each mode its own direction; a session starts with the one in the config (the direction the mode's models
        # were tested and ranked in), changes on the page last for the session
        self.directions = {m: (1 if int(self.catalog.modes[m].get("direction", 1) or 1) > 0 else -1) for m in modes}
        self.direction = self.directions[self.mode]
        self.duration = float(self.common.get("duration_s", 60))   # each session starts at the standard length
        # Start asks for a confirmation while a motor of a hand is warmer than this (per hand, set on the page)
        self.start_temp = {n: float(config["stations"][n].get("start_temp_c", self.common.get("start_temp_c", 45)))
                           for n in self.names}
        # a session starts with each mode's first model (the config's lists are ranked, best first) and no overrides
        self.selection = {}
        self.prepared = {}        # station -> the spec it was prepared with
        for mode in modes:
            self.selection[mode] = {}
            for n in self.names:
                entries = self.catalog.entries(mode, n)
                self.selection[mode][n] = dict(model=entries[0]["model"] if entries else "", overrides={})

    # -- persistence
    def load_devices(self):
        try:
            return json.loads((self.out / "devices.json").read_text())
        except (OSError, ValueError):
            return {}

    def save_devices(self):
        try:
            (self.out / "devices.json").write_text(json.dumps(
                {n: dict(port=self.config["stations"][n].get("port") or "",
                         camera_id=self.config["stations"][n].get("camera_id") or "") for n in self.names}, indent=1))
        except OSError:
            pass

    def load_selection(self):
        try:
            return json.loads((self.out / "last_selection.json").read_text())
        except (OSError, ValueError):
            return {}

    def save_selection(self):
        try:
            (self.out / "last_selection.json").write_text(json.dumps(dict(
                mode=self.mode, direction=self.direction, directions=self.directions, duration=self.duration,
                selection=self.selection), indent=1))
        except OSError:
            pass

    # -- logs
    def log(self, text, level="info", station=None):
        stamp = datetime.now().strftime("%H:%M:%S")
        prefix = f"[{station}] " if station else ""
        lines = str(text).splitlines() or [""]
        first = f"{stamp}  {prefix}{lines[0]}"
        code = STYLES.get(level, "")
        print((f"\033[{code}m{first}\033[0m" if COLOR and code else first), flush=True)
        for extra in lines[1:]:
            print(f"          {extra}", flush=True)
        with self.lock:
            self.log_id += 1
            self.logs.append(dict(id=self.log_id, time=stamp, station=station, level=level, text=lines[0]))

    # -- processes
    def start(self):
        from competition.station import run as station_run
        ctx = multiprocessing.get_context("spawn")
        self.out_q = ctx.Queue()
        for n in self.names:
            s = self.config["stations"][n]
            cam_q, det_q, frame_q = ctx.Queue(), ctx.Queue(), ctx.Queue(maxsize=3)
            cmd_q = ctx.Queue()
            mock = dict(hand=self.args.mock or self.args.mock_hand, camera=self.args.mock or self.args.mock_camera)
            station = ctx.Process(target=station_run, args=(n, s, self.common, cmd_q, self.out_q, det_q, cam_q, mock,
                                                            os.getpid()), daemon=True, name=f"station-{n}")
            self.queues[n] = dict(cmd=cmd_q, cam=cam_q, det=det_q, frame=frame_q, cam_stop=None)
            self.procs[n] = dict(station=station)
            self.start_camera(n)
            station.start()
            threading.Thread(target=self.pump_frames, args=(n, frame_q), daemon=True, name=f"frames-{n}").start()
            self.log(f"{s.get('label', n)}: station and camera started"
                     + (" (MOCK hand)" if mock["hand"] else "") + (" (MOCK camera)" if mock["camera"] else ""),
                     station=n)
        threading.Thread(target=self.pump_status, daemon=True, name="status").start()
        threading.Thread(target=self.watch, daemon=True, name="watch").start()

    def start_camera(self, n):
        """The station's camera process, with the station's camera_id (a new one replaces the old one)."""
        from competition.camera import run as camera_run
        from cube_eval.detector import DEFAULT_CKPT
        ctx = multiprocessing.get_context("spawn")
        s, q = self.config["stations"][n], self.queues[n]
        old = self.procs[n].get("camera")
        if old is not None:
            self.camera_swaps.add(n)
            q["cam_stop"].set()
            old.join(timeout=8)
            if old.is_alive():
                old.terminate()
                old.join(timeout=2)
        mode_cube = self.catalog.modes[self.mode]["cube"][n]
        camera_id = str(s.get("camera_id") or "")
        cam_cfg = dict(mock=self.args.mock or self.args.mock_camera, camera_id=camera_id,
                       unassigned=bool(s.get("require_camera")) and not camera_id,
                       exposure_us=int(s.get("exposure_us", 5000)), iso=int(s.get("iso", 400)),
                       detector_ckpt=str(DEFAULT_CKPT), device=str(self.common.get("detector_device", "auto")),
                       cube_edge=float(self.config["cubes"][mode_cube]),
                       symmetric_cube=bool(self.common.get("symmetric_cube", True)))
        q["cam_stop"] = ctx.Event()
        camera = ctx.Process(target=camera_run, args=(cam_cfg, q["cam"], q["det"], q["frame"], q["cam_stop"]),
                             daemon=True, name=f"camera-{n}")
        self.procs[n]["camera"] = camera
        camera.start()
        self.camera_swaps.discard(n)

    def assign(self, n, body):
        """The page chose a station's hand USB (port) or camera (camera_id)."""
        if n not in self.names:
            raise ValueError(f"unknown station {n}")
        st = self.status.get(n, {}).get("state")
        if st in ("running", "armed", "paused", "cooling", "finishing") or (st == "stopped" and
                                                                             self.status[n].get("run")):
            raise ValueError("not during a run: end it first")
        s = self.config["stations"][n]
        others = [self.config["stations"][o] for o in self.names if o != n]
        if "port" in body:
            port = str(body["port"] or "")
            if port and any(o.get("port") == port for o in others):
                raise ValueError("the other hand uses this USB")
            if port and not Path(port).exists():
                raise ValueError(f"{port} is not there (unplugged?)")
            s["port"] = port
            self.send(n, cmd="set_port", port=port)
            self.log(f"hand USB: {port or 'none'}", "info", station=n)
        if "camera_id" in body:
            cid = str(body["camera_id"] or "")
            if cid and any(str(o.get("camera_id") or "") == cid for o in others):
                raise ValueError("the other hand uses this camera")
            s["camera_id"] = cid
            self.log(f"camera: {cid or 'none'}", "info", station=n)
            threading.Thread(target=self.start_camera, args=(n,), daemon=True, name=f"camera-swap-{n}").start()
        self.save_devices()

    def scan_devices(self):
        """The hand boards and OAK cameras on USB, for the page's choices."""
        return scan_devices({n: dict(port=self.config["stations"][n].get("port") or "",
                                     camera_id=str(self.config["stations"][n].get("camera_id") or ""))
                             for n in self.names},
                            own_pids=self.own_pids())

    def own_pids(self):
        pids = {os.getpid()}
        for p in self.procs.values():
            for proc in p.values():
                if proc is not None and proc.pid:
                    pids.add(proc.pid)
        try:  # the stations' hand controllers (their children)
            for entry in os.listdir("/proc"):
                if entry.isdigit():
                    try:
                        stat = open(f"/proc/{entry}/stat").read().rsplit(")", 1)[1].split()
                        if int(stat[1]) in pids:
                            pids.add(int(entry))
                    except (OSError, IndexError, ValueError):
                        pass
        except OSError:
            pass
        return pids

    def pump_frames(self, name, frame_q):
        while not self.stopping:
            try:
                item = frame_q.get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            with self.frame_cond:
                self.frames[name] = item
                self.frame_cond.notify_all()

    def pump_status(self):
        while True:
            try:
                item = self.out_q.get(timeout=0.5)
            except queue.Empty:
                if self.stopping:
                    return
                continue
            except (EOFError, OSError):
                return
            if item[0] == "status":
                _, name, status = item
                with self.lock:
                    self.status[name] = status
                    self.check_round()
            elif item[0] == "log":
                _, name, level, text = item
                self.log(text, level, station=name)

    def watch(self):
        """A station or camera process that ended on its own: say so in the page."""
        reported = set()
        while not self.stopping:
            for n, p in list(self.procs.items()):
                for kind, proc in list(p.items()):
                    if proc is None or n in self.camera_swaps:
                        continue
                    if not proc.is_alive() and (n, kind, proc.pid) not in reported and not self.stopping:
                        reported.add((n, kind, proc.pid))
                        self.log(f"the {kind} process stopped (exit code {proc.exitcode})", "error", station=n)
                        if kind == "station":
                            with self.lock:
                                self.status[n] = dict(self.status.get(n, {}), name=n, state="error",
                                                      message="station process stopped: restart the app")
            time.sleep(1.0)

    def shutdown(self):
        if self.stopping:
            return
        self.stopping = True
        self.log("Shutting down: torque off, cameras and hand controllers closing ...", "warn")
        for n, q in self.queues.items():
            try:
                q["cmd"].put(dict(cmd="shutdown"))
            except Exception:
                pass
        deadline = time.time() + 25
        for n, p in self.procs.items():
            p["station"].join(timeout=max(1.0, deadline - time.time()))
        for n, q in self.queues.items():
            try:
                q["cam"].put(dict(quit=True, record=None))
            except Exception:
                pass
        for n, p in self.procs.items():
            p["camera"].join(timeout=8)
            if self.queues[n]["cam_stop"] is not None:
                self.queues[n]["cam_stop"].set()
            for kind in ("station", "camera"):
                if p[kind].is_alive():
                    p[kind].terminate()
        # the station's last log lines
        try:
            while True:
                item = self.out_q.get(timeout=0.3)
                if item[0] == "log":
                    self.log(item[3], item[2], station=item[1])
        except (queue.Empty, EOFError, OSError):
            pass

    def send(self, name, **command):
        self.queues[name]["cmd"].put(command)

    # -- rounds
    def check_round(self):
        """With the lock: a round whose stations all finished becomes a result."""
        cur = self.current
        if cur is None or cur.get("done"):
            return
        results = {}
        for n in cur["stations"]:
            r = self.status.get(n, {}).get("result")
            if not r or r.get("round") != cur["round"]:
                if self.status.get(n, {}).get("state") in ("error", "offline"):
                    results[n] = dict(outcome="error", turns=None)
                    continue
                return
            results[n] = r
        cur["done"] = True
        goals_task = self.catalog.modes[cur["mode"]].get("task") == "goals"
        key = "goals" if goals_task else "turns"   # the score: goals reached, or turns
        scores = {n: r.get(key) for n, r in results.items() if r.get(key) is not None}
        winner = None
        if len(scores) >= 2:
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            winner = "tie" if abs(ranked[0][1] - ranked[1][1]) < (0.5 if goals_task else 0.05) else ranked[0][0]
        row = dict(round=cur["round"], time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mode=cur["mode"],
                   direction=cur["direction"], winner=winner, results=results,
                   specs={n: cur["specs"][n] for n in cur["stations"]})
        self.rounds.append(row)
        def score(r):
            if goals_task:
                g = r.get("goals")
                return "- goals" if g is None else f"{g} goal{'' if g == 1 else 's'}"
            return f"{'-' if r.get('turns') is None else format(r['turns'], '+.2f')} turns"
        self.log(f"ROUND {cur['round']} over: " + ", ".join(f"{n} {score(r)} ({r.get('outcome')})"
                                                          for n, r in results.items())
                 + (f"; winner: {winner}" if winner else ""), "head")
        self.write_round(row)

    def write_round(self, row):
        path = self.out / "competition.csv"
        flat = dict(time=row["time"], session=self.session_dir.name, round=row["round"], mode=row["mode"],
                    axis=self.catalog.modes[row["mode"]].get("axis") or "", direction=row["direction"],
                    winner=row["winner"] or "")
        for n in self.names:
            r, s = row["results"].get(n) or {}, row["specs"].get(n) or {}
            flat.update({f"{n}_model": s.get("model_name", ""), f"{n}_turns": r.get("turns"),
                         f"{n}_goals": r.get("goals"), f"{n}_goal_tol_deg": s.get("goal_tolerance_deg"),
                         f"{n}_goal_mode": s.get("goal_mode"), f"{n}_goal_hold_s": s.get("goal_hold_s"),
                         f"{n}_outcome": r.get("outcome", ""), f"{n}_active_s": r.get("active_s"),
                         f"{n}_speed_cmd": s.get("speed"), f"{n}_alpha": s.get("action_alpha"),
                         f"{n}_servo_acc": s.get("servo_acc"), f"{n}_max_current": s.get("max_current"),
                         f"{n}_cube_mm": None if not s else round(s["cube_edge"] * 1000, 1),
                         f"{n}_run_dir": r.get("run_dir", "")})
        try:
            new = not path.exists()
            if not new:
                with open(path, newline="") as f:
                    header = next(csv.reader(f), None)
                if header != list(flat):
                    path = path.with_name(f"competition_{datetime.now():%Y%m%d_%H%M%S}.csv")
                    new = True
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(flat))
                if new:
                    w.writeheader()
                w.writerow(flat)
        except OSError as e:
            self.log(f"could not write {path}: {e}", "error")

    # -- commands from the page
    def targets(self, body):
        station = body.get("station")
        if station:
            if station not in self.names:
                raise ValueError(f"unknown station {station}")
            return [station]
        return list(self.names)

    def command(self, body):
        cmd = body.get("cmd")
        with self.lock:
            if cmd == "set_mode":
                if body["mode"] not in self.catalog.modes:
                    raise ValueError("unknown mode")
                self.mode = body["mode"]
                self.direction = self.directions[self.mode]
            elif cmd == "set_direction":
                self.direction = 1 if int(body["direction"]) > 0 else -1
                self.directions[self.mode] = self.direction
            elif cmd == "assign":
                self.assign(body["station"], body)
            elif cmd == "set_start_temp":
                n = body["station"]
                if n not in self.start_temp:
                    raise ValueError(f"unknown station {n}")
                limit = float(self.common.get("temp_limit_c", 65))
                value = float(body["value"])
                if not 20.0 <= value <= limit:
                    raise ValueError(f"start temperature: 20 to {limit:g} C (the stop limit)")
                self.start_temp[n] = value
                self.log(f"start temperature {value:g} C", "info", station=n)
            elif cmd == "set_duration":
                self.duration = max(5.0, min(600.0, float(body["duration"])))
            elif cmd == "select":
                n = body["station"]
                sel = self.selection[self.mode].setdefault(n, {})
                if "model" in body:
                    known = [e["model"] for e in self.catalog.entries(self.mode, n)] + self.catalog.others(n)
                    if body["model"] not in known:   # a bare name (e.g. from curl): its path
                        hits = [p for p in known if model_name(p) == model_name(body["model"])]
                        if not hits:
                            raise ValueError(f"unknown model {body['model']}")
                        body["model"] = hits[0]
                    if body["model"] != sel.get("model"):
                        sel["overrides"] = {}
                    sel["model"] = body["model"]
                if "overrides" in body:
                    sel["overrides"] = {k: v for k, v in (body["overrides"] or {}).items()}
            elif cmd == "prepare":
                for n in self.targets(body):
                    spec = self.spec(n)
                    self.prepared[n] = spec
                    self.send(n, cmd="prepare", spec=spec)
            elif cmd == "start":
                return self.start_round(body)
            elif cmd == "pause":
                for n in self.targets(body):
                    self.send(n, cmd="pause")
            elif cmd == "resume":
                t0 = time.time() + float(self.common.get("countdown_s", 3))
                self.countdown_t0 = t0
                for n in self.targets(body):
                    self.send(n, cmd="resume", t0=t0)
            elif cmd == "estop":
                for n in self.targets(body):
                    self.send(n, cmd="estop")
                self.log("E-STOP " + (body.get("station") or "both hands"), "error")
            elif cmd == "end":
                for n in self.targets(body):
                    self.send(n, cmd="end", outcome="stopped")
            elif cmd in ("park", "torque_off", "restart_controller"):
                for n in self.targets(body):
                    self.send(n, cmd=cmd)
            else:
                raise ValueError(f"unknown command {cmd!r}")
            self.save_selection()
        return dict(ok=True)

    def spec(self, n):
        return run_spec(self.catalog, self.common, self.mode, self.direction, n, self.selection[self.mode][n],
                        self.duration)

    def start_round(self, body):
        ready = [n for n in self.names if self.status[n].get("state") in ("ready", "finished")]
        if not ready:
            return dict(ok=False, error="No hand is prepared: press Prepare first.")
        stale = [n for n in ready if not same_spec(self.prepared.get(n), self.spec(n))]
        if stale and not body.get("force"):
            return dict(ok=False, error="The selection changed since Prepare: prepare again.", stale=stale)
        missing = [n for n in self.names if n not in ready]
        if missing and not body.get("force"):
            return dict(ok=False, confirm=f"Not ready: {', '.join(missing)}. Start the other hand alone?")
        self.round += 1
        t0 = time.time() + float(self.common.get("countdown_s", 3))
        self.countdown_t0 = t0
        self.session_dir.mkdir(parents=True, exist_ok=True)
        specs = {}
        for n in ready:
            spec = dict(self.prepared.get(n) or self.spec(n), duration=self.duration)
            specs[n] = spec
            run_dir = self.session_dir / f"{self.round:02d}_{spec['mode']}{spec['direction']}_{n}_{spec['model_name']}"
            self.send(n, cmd="start", t0=t0, round=self.round, run_dir=str(run_dir), duration=self.duration)
        m = self.catalog.modes[self.mode]
        direction = "" if m.get("task") == "goals" else ("+" if self.direction > 0 else "-")
        self.current = dict(round=self.round, mode=self.mode, direction=direction,
                            stations=ready, specs=specs, started=t0, done=False)
        self.log(f"ROUND {self.round}: {m['title']}" + (f", {direction}{m['axis']}" if direction else "") + ": "
                 + ", ".join(f"{n} {specs[n]['model_name']}" for n in ready), "head")
        return dict(ok=True, round=self.round, t0=t0)

    # -- what the page reads
    def page_config(self):
        modes = {}
        for key, m in self.catalog.modes.items():
            modes[key] = dict(title=m.get("title", key), subtitle=m.get("subtitle", ""), axis=m.get("axis"),
                              task=m.get("task", "spin"), cube=m["cube"], goal_mode=m.get("goal_mode"),
                              goal_tolerance_deg=m.get("goal_tolerance_deg"), goal_hold_s=m.get("goal_hold_s"),
                              models={n: self.catalog.entries(key, n) for n in self.names})
        stations = {}
        for n in self.names:
            s = self.config["stations"][n]
            stations[n] = dict(label=s.get("label", n), description=s.get("description", ""), hand=s["hand"],
                               color=STATION_COLORS.get(n, "blue"), others=self.catalog.others(n))
        return clean(dict(modes=modes, stations=stations, order=self.names, cubes=self.config["cubes"],
                          countdown_s=float(self.common.get("countdown_s", 3)),
                          start_temp=float(self.common.get("start_temp_c", 45)),
                          mock=bool(self.args.mock or self.args.mock_hand or self.args.mock_camera)))

    def page_state(self, log_after=0):
        with self.lock:
            specs = {}
            for n in self.names:
                try:
                    specs[n] = self.spec(n)
                except Exception as e:
                    specs[n] = dict(error=str(e))
            entries = {}
            for n in self.names:
                sel = self.selection[self.mode][n]
                entries[n] = self.catalog.entry(self.mode, n, sel["model"])
            return clean(dict(
                time=time.time(), mode=self.mode, direction=self.direction, duration=self.duration,
                start_temps=dict(self.start_temp), temp_limit=float(self.common.get("temp_limit_c", 65)),
                devices={n: dict(port=self.config["stations"][n].get("port") or "",
                                 camera_id=str(self.config["stations"][n].get("camera_id") or ""),
                                 need_port=bool(self.config["stations"][n].get("require_port")),
                                 need_camera=bool(self.config["stations"][n].get("require_camera")))
                         for n in self.names},
                selection={n: self.selection[self.mode][n] for n in self.names}, entries=entries, specs=specs,
                prepared={n: same_spec(self.prepared.get(n), specs.get(n)) for n in self.names},
                stations={n: self.status[n] for n in self.names}, round=self.round, current=self.current,
                rounds=self.rounds[-12:], countdown_t0=self.countdown_t0, session=rel(self.session_dir),
                logs=[l for l in self.logs if l["id"] > log_after][-120:]))


# ---------------------------------------------------------------------------------------------------- the window
BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
BROWSER_PROFILE = Path.home() / ".cache" / "orca_competition_browser"


def open_window(url, fullscreen=False):
    """The page in a window of its own (Chrome app mode, its own profile), so that stopping the app can close
    exactly this window and nothing else of the browser. Returns the process, or None (then the default browser)."""
    exe = next((shutil.which(b) for b in BROWSERS if shutil.which(b)), None)
    if exe is None:
        webbrowser.open(url)
        print("No Chrome/Chromium: the page opened in the default browser, which the app cannot close.")
        return None
    BROWSER_PROFILE.mkdir(parents=True, exist_ok=True)
    cmd = [exe, f"--app={url}", f"--user-data-dir={BROWSER_PROFILE}", "--no-first-run", "--no-default-browser-check",
           "--disable-session-crashed-bubble", "--hide-crash-restore-bubble", "--disable-features=Translate", "--password-store=basic",
           "--start-fullscreen" if fullscreen else "--start-maximized"]
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def close_window(proc):
    """Close the page's window: the browser processes started for it (its own process group), nothing else."""
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# ---------------------------------------------------------------------------------------------------- the server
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
                elif parts[0] == "static" and len(parts) == 2 and "/" not in parts[1] and ".." not in parts[1]:
                    self.send_file(STATIC / parts[1])
                elif url.path == "/api/config":
                    self.send_json(app.page_config())
                elif url.path == "/api/devices":
                    self.send_json(app.scan_devices())
                elif url.path == "/api/state":
                    after = int((parse_qs(url.query).get("log_after") or ["0"])[0])
                    self.send_json(app.page_state(after))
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
                app.log(f"command {self.path}: {type(e).__name__}: {e}", "error")
                self.send_json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 400)

        def stream(self, name):
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last, sent = None, 0.0
            while not app.stopping:
                with app.frame_cond:
                    app.frame_cond.wait_for(lambda: app.frames[name] is not None and app.frames[name][0] != last
                                            or app.stopping, timeout=1.0)
                    item = app.frames[name]
                # a still picture (no camera chosen) is sent again every 2 s: a closed tab then ends this thread
                if item is None or (item[0] == last and time.monotonic() - sent < 2.0):
                    continue
                last, sent = item[0], time.monotonic()
                jpeg = item[1]
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")

    return Handler


# ---------------------------------------------------------------------------------------------------- start-up
def list_devices():
    print("Serial ports (use the /dev/serial/by-id path as a station's port):")
    by_id = Path("/dev/serial/by-id")
    links = {}
    if by_id.is_dir():
        for p in sorted(by_id.iterdir()):
            links[os.path.realpath(p)] = str(p)
    try:
        import serial.tools.list_ports
        ports = [p for p in serial.tools.list_ports.comports() if p.vid is not None]
        for p in ports:
            link = links.get(os.path.realpath(p.device), p.device)
            # an ORCA controller board shows two interfaces: -if00 is the motor bus (the port to use)
            mark = "   <- motor bus: use this one" if link.endswith("-if00") and "ORCA" in link else \
                "   (the board's second interface, not the motors)" if link.endswith("-if02") and "ORCA" in link else ""
            print(f"  {link}{mark}\n      {p.device}, {p.description}, serial {p.serial_number}")
        if not ports:
            print("  none")
    except ImportError:
        for real, link in links.items():
            print(f"  {link} -> {real}")
    print("OAK cameras (use the MxID as a station's camera_id; cameras in use by a program are not listed):")
    try:
        import depthai as dai
        devices = dai.Device.getAllAvailableDevices()
        for d in devices:
            print(f"  {d.getMxId()}  {d.name}  {d.state}")
        if not devices:
            print("  none")
    except Exception as e:
        print(f"  depthai: {e}")
    print("To tell them apart: unplug one hand's USB (one camera's), run --list-devices again: what is gone is that one.")


# ---------------------------------------------------------------------------------------------------- devices
OAK_VENDOR = "03e7"


def _holders():
    """device path -> [(pid, short name)] of the processes that have it open (only the user's own are visible)."""
    held = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            fds = os.listdir(f"/proc/{entry}/fd")
        except OSError:
            continue
        name = None
        for fd in fds:
            try:
                target = os.readlink(f"/proc/{entry}/fd/{fd}")
            except OSError:
                continue
            if target.startswith("/dev/tty") or target.startswith("/dev/bus/usb/"):
                if name is None:
                    try:
                        argv = open(f"/proc/{entry}/cmdline", "rb").read().split(b"\0")
                        script = next((a.decode(errors="replace") for a in argv if a.endswith(b".py")), "")
                        name = Path(script).parent.name + "/" + Path(script).name if script else \
                            Path(argv[0].decode(errors="replace")).name
                    except OSError:
                        name = "?"
                held.setdefault(target, []).append((int(entry), name))
    return held


def scan_devices(assigned, own_pids=()):
    """Hand boards (the motor bus of each ORCA board, or another USB serial adapter) and OAK cameras.
    assigned: station -> dict(port, camera_id). A device another program holds is listed with that program."""
    held = _holders()
    own = set(own_pids)
    by_station_port = {v["port"]: n for n, v in assigned.items() if v.get("port")}
    by_station_cam = {v["camera_id"]: n for n, v in assigned.items() if v.get("camera_id")}
    hands = []
    by_id = Path("/dev/serial/by-id")
    links = {}
    if by_id.is_dir():
        for p in sorted(by_id.iterdir()):
            links[os.path.realpath(p)] = str(p)
    try:
        import serial.tools.list_ports
        ports = [p for p in serial.tools.list_ports.comports() if p.vid is not None]
    except ImportError:
        ports = []
    for p in ports:
        link = links.get(os.path.realpath(p.device), p.device)
        if "ORCA" in link and not link.endswith("-if00"):
            continue  # the board's second interface (sensors), not the motor bus
        serial_no = str(p.serial_number or "")
        others = [(pid, name) for pid, name in held.get(os.path.realpath(p.device), []) if pid not in own]
        hands.append(dict(port=link, device=p.device, serial=serial_no[:8] or p.device,
                          description=p.description or "", assigned=by_station_port.get(link),
                          busy=", ".join(f"{name} (pid {pid})" for pid, name in others) or None))
    for port, n in by_station_port.items():  # chosen, but not there now
        if not any(h["port"] == port for h in hands):
            hands.append(dict(port=port, device="", serial=Path(port).name[-14:-5] if "ORCA" in port else port,
                              description="not found (unplugged?)", assigned=n, busy=None, missing=True))
    cameras, listed = [], set()
    try:
        import depthai as dai
        for d in dai.Device.getAllAvailableDevices():
            mx = d.getMxId()
            listed.add(mx)
            cameras.append(dict(id=mx, name=str(d.name), state=str(d.state).split(".")[-1],
                                assigned=by_station_cam.get(mx), busy=None))
    except Exception as e:
        cameras.append(dict(id="", name=f"depthai: {e}", state="error", assigned=None, busy=None))
    for cid, n in by_station_cam.items():  # ours: open in this app, so not listed as available
        if cid not in listed:
            cameras.append(dict(id=cid, name="", state="in use by this app", assigned=n, busy=None))
    # OAKs on USB that nobody listed: open in another program
    on_usb = []
    for dev in Path("/sys/bus/usb/devices").glob("*"):
        try:
            if (dev / "idVendor").read_text().strip() == OAK_VENDOR:
                bus, num = int((dev / "busnum").read_text()), int((dev / "devnum").read_text())
                on_usb.append(f"/dev/bus/usb/{bus:03d}/{num:03d}")
        except (OSError, ValueError):
            pass
    elsewhere = []
    for path in on_usb:
        for pid, name in held.get(path, []):
            if pid not in own:
                elsewhere.append(f"{name} (pid {pid})")
    return dict(hands=hands, cameras=cameras, oak_on_usb=len(on_usb),
                cameras_elsewhere=sorted(set(elsewhere)))


def preflight(config, args, names):
    problems = []
    real_hands = not (args.mock or args.mock_hand)
    real_cams = not (args.mock or args.mock_camera)
    stations = config["stations"]
    # each hand's USB and camera: competition.yaml, or chosen on the page (Settings, Devices; remembered)
    if len(names) > 1 and real_hands:
        ports = [stations[n].get("port") or "" for n in names if stations[n].get("port") not in (None, "", "auto")]
        if len(set(ports)) < len(ports):
            problems.append("both stations have the same serial port in competition.yaml")
        if any(stations[n].get("port") == "auto" for n in names):
            problems.append("two hands: port 'auto' would let both controllers look for the same hand; leave it "
                            "empty and choose on the page")
    if len(names) > 1 and real_cams:
        ids = [str(stations[n].get("camera_id")) for n in names if stations[n].get("camera_id")]
        if len(set(ids)) < len(ids):
            problems.append("both stations have the same camera_id in competition.yaml")
    for mode, m in config["modes"].items():
        for n in names:
            for e in (m.get("models") or {}).get(n) or []:
                if not repo_path(e["model"]).exists():
                    print(f"  note: {mode}/{n}: {e['model']} is missing (it is shown, but cannot be prepared)")
    for n in names:
        cal = stations[n].get("calibration")
        if cal and not repo_path(cal).exists() and real_cams:
            print(f"  note: {n}: calibration {cal} is missing: models with the cube pose and x/y turn counts need it")
    return problems


def ensure_ros_env():
    """The hand controllers need the ROS workspace's environment (pixi run / pixi shell source install/setup.bash).
    Started with the bare pixi python, the app runs itself again once with that environment (same pid: bash execs)."""
    if os.environ.get("AMENT_PREFIX_PATH") or os.environ.get("COMPETITION_ROS_SOURCED"):
        return
    setup = Path(__file__).resolve().parents[5] / "install" / "setup.bash"
    if not setup.exists():
        print(f"WARNING: no ROS environment and no {setup}: real hands will not start.", flush=True)
        return
    os.environ["COMPETITION_ROS_SOURCED"] = "1"
    cmd = " ".join(shlex.quote(x) for x in [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    os.execvp("bash", ["bash", "-c", f"source {shlex.quote(str(setup))} && exec {cmd}"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--mock", action="store_true", help="No hardware: fake hands and drawn cubes.")
    p.add_argument("--mock-hand", action="store_true", help="Fake hands, real cameras.")
    p.add_argument("--mock-camera", action="store_true", help="Real hands, drawn cubes.")
    p.add_argument("--only", nargs="+", help="Only these stations (e.g. --only baby).")
    p.add_argument("--http-port", type=int, help="Web page port (default: common.http_port, 8765).")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0: the page also on other computers of the network.")
    p.add_argument("--no-browser", action="store_true",
                   help="Do not open the page's window (by default it opens, and closes when the app stops).")
    p.add_argument("--fullscreen", action="store_true", help="Open the page's window in full screen.")
    p.add_argument("--list-devices", action="store_true", help="List serial ports and OAK cameras, then exit.")
    args = p.parse_args(argv)
    if args.list_devices:
        list_devices()
        return 0
    config = yaml.safe_load(args.config.read_text())
    names = [n for n in config["stations"] if not args.only or n in args.only]
    if args.only and set(args.only) - set(config["stations"]):
        p.error(f"--only: stations are {', '.join(config['stations'])}")
    problems = preflight(config, args, names)
    if problems:
        for pr in problems:
            print(f"PROBLEM: {pr}")
        print("Nothing was started.")
        return 1
    app = App(config, args)
    port = args.http_port or int((config.get("common") or {}).get("http_port", 8765))
    try:
        server = ThreadingHTTPServer((args.host, port), make_handler(app))
    except OSError as e:
        print(f"PROBLEM: port {port} is taken ({e.strerror}): is the app already running? Or use --http-port. "
              "Nothing was started.")
        return 1
    server.daemon_threads = True
    def _terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl+C stops it also when started in the background
    window = None
    app.log(f"Hand competition: http://localhost:{port}  (session {rel(app.session_dir)})", "head")
    try:
        app.start()
        threading.Thread(target=server.serve_forever, daemon=True, name="http").start()
        if not args.no_browser:
            window = open_window(f"http://localhost:{port}", fullscreen=args.fullscreen)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        close_window(window)
        app.shutdown()
        server.shutdown()
        app.log("Done.", "ok")
    return 0


if __name__ == "__main__":
    ensure_ros_env()
    sys.exit(main())
