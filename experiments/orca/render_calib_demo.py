"""Render a calib_demo.py run as the slide's graph video: joint angle over motor angle for the index finger.

Three panels (PIP, MCP, abduction). The full-size ORCA v2 is a fixed line (its calibration's ratio); the baby
hand (TinyORCA) is drawn from the run as it happens: its trace grows while the index calibrates and sweeps, and
a dot follows the joint for the rest of the run.

With the run's camera.mp4 (the mount's OAK, recorded by calib_demo.py) the graph video starts at the camera video's
first frame and has its length, so the two start together on the slide. Also written: camera_slide.mp4 (the camera
video as H.264, which PowerPoint plays) and side_by_side.mp4 (both next to each other, to check the sync).
Without a camera video, video time 0 = `--pre` seconds before the run's sync point (the first motion after Enter):
cut your own video to start the same `--pre` seconds before that first motion.

    python render_calib_demo.py logs/calib_demo/<run>            # -> <run>/graph.mp4, graph.png (+ camera files)
    python render_calib_demo.py <run> --size 1150x930 --pre 1.0

Needs matplotlib and ffmpeg (the ros_ws pixi environment has both).
"""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

# Full-size ORCA v2 (right hand), index finger: joint ROM (deg) and calibrated ratio (motor deg per joint deg).
# From the hand's config.yaml and calibration.yaml of 10 Nov 2026 (task_1_rl/chirp_config). --ref-config and
# --ref-calibration read another pair instead.
ORCA_REFERENCE = {
    "index_pip": {"rom": (-15.0, 107.0), "ratio": 0.831},
    "index_mcp": {"rom": (-25.0, 100.0), "ratio": 0.977},
    "index_abd": {"rom": (-25.0, 30.0), "ratio": 0.844},
}
PANELS = [("index_pip", "PIP"), ("index_mcp", "MCP"), ("index_abd", "Abduction")]
TRAIL_PHASES = {"calibrate", "sweep"}
ORCA_COLOR = "#8EC5F2"
TINY_COLOR = "#E0483E"


def load_reference(config_path, calibration_path):
    cfg = yaml.safe_load(Path(config_path).read_text())
    cal = yaml.safe_load(Path(calibration_path).read_text())
    ref = {}
    for joint, _ in PANELS:
        motor = abs(int(cfg["joint_to_motor_map"][joint]))
        ref[joint] = {"rom": tuple(cfg["joint_roms"][joint]),
                      "ratio": math.degrees(cal["joint_to_motor_ratios"][motor])}
    return ref


def load_run(run_dir):
    meta = json.loads((run_dir / "meta.json").read_text())
    with open(run_dir / "samples.csv") as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["t"]) for r in rows])
    phase = np.array([r["phase"] for r in rows])
    data = {}
    for joint, _ in PANELS:
        for kind in ("joint", "motor"):
            col = f"{joint}_{kind}_deg"
            data[col] = np.array([float(r[col]) if r[col] != "" else np.nan for r in rows])
    return meta, t, phase, data


def build_figure(size_px, dpi, ref, tiny_roms, tiny_ratios):
    w, h = size_px
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="black")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    gs = fig.add_gridspec(3, 1, left=0.13, right=0.97, top=0.90, bottom=0.10, hspace=0.38)
    fig.suptitle("Index finger", color="white", fontsize=24, fontweight="bold")
    axes, artists = [], {}
    for row, (joint, label) in enumerate(PANELS):
        ax = fig.add_subplot(gs[row])
        ax.set_facecolor("black")
        for side in ax.spines.values():
            side.set_color("#777777")
        ax.tick_params(colors="white", labelsize=14)
        ax.grid(color="#3a3a3a", linewidth=0.8)
        # both hands' ranges, so neither line leaves the panel
        j_lo = min(ref[joint]["rom"][0], tiny_roms[joint][0]) - 5
        j_hi = max(ref[joint]["rom"][1], tiny_roms[joint][1]) + 5
        m_lo = min(ref[joint]["rom"][0] * ref[joint]["ratio"], tiny_roms[joint][0] * tiny_ratios[joint]) - 8
        m_hi = max(ref[joint]["rom"][1] * ref[joint]["ratio"], tiny_roms[joint][1] * tiny_ratios[joint]) + 8
        ax.set_xlim(m_lo, m_hi)
        ax.set_ylim(j_lo, j_hi)
        ax.axhline(0, color="#777777", linewidth=0.8)
        ax.axvline(0, color="#777777", linewidth=0.8)
        rom = np.array(ref[joint]["rom"])
        ax.plot(rom * ref[joint]["ratio"], rom, color=ORCA_COLOR, linewidth=3.5, solid_capstyle="round",
                label="ORCA")
        trail, = ax.plot([], [], color=TINY_COLOR, linewidth=3.5, solid_capstyle="round", label="TinyORCA")
        dot, = ax.plot([], [], "o", color=TINY_COLOR, markersize=13, markeredgecolor="white",
                       markeredgewidth=2.0, zorder=5)
        ax.text(0.02, 0.86, label, transform=ax.transAxes, color="white", fontsize=19, fontweight="bold",
                va="top")
        if row == 0:
            ax.legend(loc="lower right", frameon=False, labelcolor="white", fontsize=15, handlelength=1.6)
        axes.append(ax)
        artists[joint] = (trail, dot)
    fig.supylabel("joint angle (°)", color="white", fontsize=17, x=0.02)
    fig.supxlabel("motor angle (°)", color="white", fontsize=17, y=0.02)
    return fig, artists


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, default=None, help="Video path (default <run>/graph.mp4).")
    p.add_argument("--size", default="1200x1000", help="Video size in pixels, WxH.")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--pre", type=float, default=1.0, help="Seconds of video before the sync point.")
    p.add_argument("--end", choices=["run", "sweep"], default="run",
                   help="Stop at the end of the run (default) or once the index sweep is done.")
    p.add_argument("--ref-config", type=Path, default=None, help="Full-size hand's config.yaml for the ORCA line.")
    p.add_argument("--ref-calibration", type=Path, default=None, help="... and its calibration.yaml.")
    args = p.parse_args(argv)

    meta, t, phase, data = load_run(args.run_dir)
    ref = (load_reference(args.ref_config, args.ref_calibration) if args.ref_config and args.ref_calibration
           else ORCA_REFERENCE)
    tiny_roms = {j: tuple(meta["joint_roms"][j]) for j, _ in PANELS}
    tiny_ratios = {j: meta["index"][j]["ratio_deg_per_deg"] for j, _ in PANELS}
    sync = meta.get("sync_t") or float(t[0])
    cam = meta.get("camera") or {}
    camera_video = args.run_dir / cam.get("file", "camera.mp4")
    with_camera = cam.get("t_start") is not None and cam.get("frames") and camera_video.exists()
    if with_camera:  # exactly the camera video's span, on the same clock
        t_start = float(cam["t_start"])
        t_end = t_start + (cam["frames"] - 1) / float(cam["fps"])
        args.fps = int(round(float(cam["fps"])))
    else:
        t_start = sync - args.pre
        t_end = float(t[-1])
    if args.end == "sweep":
        t_end = min(t_end, float(t[np.isin(phase, list(TRAIL_PHASES))].max()) + 1.0)
    w, h = (int(v) for v in args.size.lower().split("x"))
    dpi = 100
    fig, artists = build_figure((w, h), dpi, ref, tiny_roms, tiny_ratios)

    on_trail = np.isin(phase, list(TRAIL_PHASES))
    after_sync = t >= sync
    out = args.out or args.run_dir / "graph.mp4"
    writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=-1,
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow"])
    n_frames = int(math.ceil((t_end - t_start) * args.fps)) + 1
    print(f"{n_frames} frames ({(t_end - t_start):.1f} s) -> {out}")
    print("phase starts (video time):")
    for name in ["stage", "calibrate", "sweep", "show", "neutral"]:
        idx = np.flatnonzero(phase == name)
        if idx.size:
            print(f"  {name:10s} {t[idx[0]] - t_start:6.1f} s")
    with writer.saving(fig, str(out), dpi=dpi):
        for k in range(n_frames):
            now = t_start + k / args.fps
            upto = int(np.searchsorted(t, now, side="right"))
            mask = on_trail[:upto]
            for joint, _ in PANELS:
                trail, dot = artists[joint]
                x = data[f"{joint}_motor_deg"][:upto]
                y = data[f"{joint}_joint_deg"][:upto]
                trail.set_data(x[mask], y[mask])
                if upto and after_sync[upto - 1]:
                    dot.set_data([x[-1]], [y[-1]])
                else:
                    dot.set_data([], [])
            writer.grab_frame(facecolor="black")
    # still for the slide's static state: full trail, no dot
    for joint, _ in PANELS:
        trail, dot = artists[joint]
        trail.set_data(data[f"{joint}_motor_deg"][on_trail], data[f"{joint}_joint_deg"][on_trail])
        dot.set_data([], [])
    fig.savefig(out.with_suffix(".png"), facecolor="black", dpi=dpi)
    print(f"wrote {out} and {out.with_suffix('.png')}")
    if with_camera:
        slide_cam = args.run_dir / "camera_slide.mp4"
        ffmpeg = ["ffmpeg", "-loglevel", "error", "-y"]
        subprocess.run(ffmpeg + ["-i", str(camera_video), "-t", f"{n_frames / args.fps:.3f}", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-an", str(slide_cam)],
                       check=True)
        side = args.run_dir / "side_by_side.mp4"
        subprocess.run(ffmpeg + ["-i", str(slide_cam), "-i", str(out), "-filter_complex",
                                 f"[0:v]scale=-2:{h}[a];[a][1:v]hstack=inputs=2", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-crf", "20", str(side)], check=True)
        print(f"wrote {slide_cam} (camera, H.264, same length as the graph) and {side} (sync check)")
    print("TinyORCA ratios (motor deg per joint deg): "
          + ", ".join(f"{j} {tiny_ratios[j]:.3f}" for j, _ in PANELS)
          + "; ORCA: " + ", ".join(f"{j} {ref[j]['ratio']:.3f}" for j, _ in PANELS))


if __name__ == "__main__":
    main()
