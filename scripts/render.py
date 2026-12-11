"""
Pictures and time lapses of the slime mould networks.

Drawn in the look of the paper's photographs: yellow tubes on a dark dish,
cities as pale dots, Tokyo larger. A tube's drawn width grows with the square
root of its conductivity, so thin tubes stay visible while they fade.

Commands
--------
    .venv/bin/python scripts/render.py timelapse STEP2_DIR FRAMES.npz OUT.mp4 --title "..."
    .venv/bin/python scripts/render.py compare STEP1_DIR STEP2_DIR OUT.png
    .venv/bin/python scripts/render.py board-load STEP3_DIR OUT.png
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from slime_mould.networks import onto_cities

DISH = "#1d2326"
TUBE = "#f2c230"
CITY = "#f4f1e8"
INK = "#e8e4d8"
MUTED = "#9aa3a6"
TOKYO = 15
FFMPEG = "/opt/homebrew/bin/ffmpeg"


def draw(ax: Any, points: np.ndarray, edges: np.ndarray, conductivity: np.ndarray, cities: np.ndarray,
         title: str = "", note: str = "", scale: float = 3.2, full: float = 1.0) -> None:
    """
    Draw one network on an axis: tubes by conductivity, then the cities.

    ``full`` is the conductivity drawn at full width; a fixed value keeps the widths comparable from frame to
    frame, so tubes are seen to thin.
    """
    ax.set_facecolor(DISH)
    strength = np.sqrt(np.clip(conductivity, 0.0, full) / full)
    shown = strength > 0.02
    segments = np.stack([points[edges[shown, 0]], points[edges[shown, 1]]], axis=1)
    ax.add_collection(LineCollection(list(segments), linewidths=0.3 + scale * strength[shown], colors=TUBE,
                                     alpha=0.95, capstyle="round"))
    sizes = np.full(len(cities), 30.0)
    sizes[TOKYO] = 95.0
    ax.scatter(cities[:, 0], cities[:, 1], s=sizes, c=CITY, edgecolors=DISH, linewidths=1.0, zorder=3)
    pad = 3.0
    ax.set_xlim(cities[:, 0].min() - pad, cities[:, 0].max() + pad)
    ax.set_ylim(cities[:, 1].max() + pad, cities[:, 1].min() - pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=6)
    if note:
        ax.text(0.0, -0.02, note, transform=ax.transAxes, color=MUTED, fontsize=8.5, va="top")


def timelapse(step2: Path, frames_file: Path, out: Path, title: str, fps: int = 15, hold: int = 45) -> None:
    """Render every frame of a run and join them into an MP4."""
    graphs = np.load(step2 / "graphs.npz")
    mesh = "mesh" in frames_file.name
    points = graphs["mesh_points"] if mesh else graphs["cities"]
    edges = graphs["mesh_edges"] if mesh else graphs["city_edges"]
    cities = graphs["cities"]
    data = np.load(frames_file)
    frames, times = data["frames"].astype(np.float64), data["t"]
    rounds = "rounds" in frames_file.name
    work = Path(tempfile.mkdtemp())
    try:
        for k, (d, t) in enumerate(zip(frames, times, strict=True)):
            fig = plt.figure(figsize=(7.2, 8.1), dpi=150, facecolor=DISH)
            ax = fig.add_axes((0.04, 0.06, 0.92, 0.82))
            clock = f"round {int(t)} of {len(times) - 1}" if rounds else f"t = {t:,.0f}"
            draw(ax, points, edges, d, cities, full=float(frames[-1].max()))
            fig.text(0.05, 0.955, title, color=INK, fontsize=13, va="top")
            fig.text(0.05, 0.915, clock, color=MUTED, fontsize=11, va="top")
            fig.text(0.05, 0.03, "Cities from Tero et al., Science 2010, Fig. 2. Tokyo is the large dot.",
                     color=MUTED, fontsize=8, va="bottom")
            fig.savefig(work / f"f{k:05d}.png", facecolor=DISH)
            plt.close(fig)
        last = len(frames) - 1
        for extra in range(hold):
            shutil.copy(work / f"f{last:05d}.png", work / f"f{last + 1 + extra:05d}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        rate = 3 if rounds else fps
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(rate), "-i", str(work / "f%05d.png"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-r", "30", str(out)], check=True)
    finally:
        shutil.rmtree(work)


def compare(step1: Path, step2: Path, out: Path) -> None:
    """One picture of six networks side by side, each with its three scores."""
    nets = json.loads((step1 / "networks.json").read_text())
    checks = json.loads((step1 / "check.json").read_text())["panels"]
    results = json.loads((step2 / "results.json").read_text())["rows"]
    graphs = np.load(step2 / "graphs.npz")
    cities = graphs["cities"]

    def row(part: str, graph: str, gamma: float, flow: float) -> dict[str, Any]:
        return next(r for r in results if r["part"] == part and r["graph"] == graph and r["gamma"] == gamma
                    and r["I0"] == flow)

    def scores(r: dict[str, Any]) -> str:
        return f"cost {r['TL_MST']:.2f}   trips {r['MD_MST']:.2f}   tolerance {r['FT']:.2f}"

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 10.2), dpi=150, facecolor=DISH)
    for key, ax, title in (("D", axes[0][0], "Tokyo rail network"), ("C", axes[0][1], "A real slime mould")):
        n = nets["networks"][key]
        pts = onto_cities(np.array(n["points"]), cities)
        edges = np.array([[int(i), int(j)] for i, j, _ in n["links"]])
        draw(ax, pts, edges, np.ones(len(edges)), cities, title, scores(
            {"TL_MST": checks[key]["TL_MST"], "MD_MST": checks[key]["MD_MST"], "FT": checks[key]["FT"]}), scale=1.0)
    panels = ((axes[0][2], "steps", "mesh", 1.15, 0.20, "Rule on an open dish, rail-like setting"),
              (axes[1][0], "steps", "mesh", 1.80, 2.00, "Rule on an open dish, typical setting"),
              (axes[1][1], "steps", "city-links", 1.80, 2.00, "Rule on city-to-city links, 30,000 steps"),
              (axes[1][2], "rounds", "city-links", 1.80, 2.00, "Rule on city-to-city links, 30 rounds"))
    for ax, part, graph, gamma, flow, title in panels:
        r = row(part, graph, gamma, flow)
        pts = graphs["mesh_points"] if graph == "mesh" else cities
        all_edges = graphs["mesh_edges"] if graph == "mesh" else graphs["city_edges"]
        kept = {tuple(k) for k in r["kept"]}
        edges = np.array([e for e in all_edges.tolist() if tuple(e) in kept])
        draw(ax, pts, edges, np.ones(len(edges)), cities, title, scores(r), scale=1.0)
    fig.text(0.02, 0.985, "Six networks connecting the same 33 cities", color=INK, fontsize=15, va="top")
    fig.text(0.02, 0.955, "Scores against the shortest possible network: cost and trip length as multiples of it "
             "(lower is better), tolerance the chance every city stays connected after one link fails.",
             color=MUTED, fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.04, wspace=0.05, hspace=0.18)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=DISH)
    plt.close(fig)


def board_load(step3: Path, out: Path) -> None:
    """Chart how long a board read took, round by round, as marks piled up on the board."""
    results = json.loads((step3 / "results.json").read_text())
    rows = results["rows"]
    rounds = [r["round"] for r in rows]
    median = [r["read_ms_median"] for r in rows]
    worst = [r["read_ms_max"] for r in rows]
    marks = np.cumsum([r["world_marks"] + r["city_marks"] for r in rows])
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150, facecolor=DISH)
    ax.set_facecolor(DISH)
    ax.plot(rounds, median, color=TUBE, linewidth=2.0)
    ax.plot(rounds, worst, color=TUBE, linewidth=1.0, alpha=0.45, linestyle="--")
    ax.text(rounds[-1] + 0.4, median[-1], "half of reads were faster", color=TUBE, fontsize=8.5, va="center")
    ax.text(rounds[-1] + 0.4, worst[-1], "slowest read", color=TUBE, alpha=0.7, fontsize=8.5, va="center")
    ax.set_xlim(0.5, rounds[-1] + 8)
    ax.set_xticks([1, *range(5, rounds[-1] + 1, 5)])
    ax.set_ylim(0, max(worst) * 1.1)
    ax.set_xlabel("Round", color=MUTED)
    ax.set_ylabel("Milliseconds for one read of the board", color=MUTED)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#3a4448")
    ax.grid(axis="y", color="#3a4448", linewidth=0.6)
    fig.text(0.02, 0.97, "Reading the board slows as it fills", color=INK, fontsize=13, va="top")
    mid = len(rows) // 2
    fig.text(0.02, 0.91, f"{results['agents']} agents, {results['rounds']} rounds, one private Marcus kernel; "
             "each read returns one round's marks.", color=MUTED, fontsize=9, va="top")
    fig.text(0.02, 0.865, f"Marks on the board: {marks[0]:,} after round {rounds[0]}, {marks[mid]:,} after round "
             f"{rounds[mid]}, {marks[-1]:,} after round {rounds[-1]}.", color=MUTED, fontsize=9, va="top")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.78, bottom=0.12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=DISH)
    plt.close(fig)


def main() -> int:
    """Dispatch the three commands."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("timelapse")
    t.add_argument("step2", type=Path)
    t.add_argument("frames", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--title", default="")
    c = sub.add_parser("compare")
    c.add_argument("step1", type=Path)
    c.add_argument("step2", type=Path)
    c.add_argument("out", type=Path)
    b = sub.add_parser("board-load")
    b.add_argument("step3", type=Path)
    b.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "timelapse":
        timelapse(args.step2, args.frames, args.out, args.title)
    elif args.command == "compare":
        compare(args.step1, args.step2, args.out)
    else:
        board_load(args.step3, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
