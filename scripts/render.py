"""
Pictures and time lapses of the slime mould networks, on a real map of the Kanto region.

Drawn in the look of the paper's photographs: yellow tubes on a dark dish,
cities as pale dots, Tokyo larger, over the real coastline (Natural Earth,
public domain). The paper's drawing is placed on the map by the fit in
:mod:`slime_mould.geo`.

A tube's drawn width follows its radius. Conductivity grows with the fourth
power of a tube's radius (Hagen-Poiseuille flow), so the width is the fourth
root of the conductivity, over the run's thickest surviving tube.

Commands
--------
    .venv/bin/python scripts/render.py timelapse STEP2_DIR FRAMES.npz OUT.mp4 --coast COAST.shp --title "..."
    .venv/bin/python scripts/render.py compare STEP1_DIR STEP2_DIR OUT.png --coast COAST.shp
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
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from slime_mould.geo import ANCHORS, coastline, fit, plane
from slime_mould.networks import onto_cities

DISH = "#1d2326"
TUBE = "#f2c230"
CITY = "#f4f1e8"
INK = "#e8e4d8"
MUTED = "#9aa3a6"
COAST = "#4f7486"
TOKYO = 15
FFMPEG = "/opt/homebrew/bin/ffmpeg"
#: Cities named on the maps: a few spread over the region.
NAMED = (15, 0, 16, 7, 28, 24, 3, 12)


class MapFrame:
    """
    The drawing placed on the map: projects the paper's coordinates and holds the coastline.

    Parameters
    ----------
    cities : array of float
        The cities in the paper's drawing coordinates.
    coast : Path
        Natural Earth's ``ne_10m_coastline.shp``.
    """

    def __init__(self, cities: np.ndarray, coast: Path) -> None:
        self.geo = fit(cities)
        self.cities = self.project(cities)
        self.coast = [plane(piece) for piece in coastline(coast)]

    def project(self, points: np.ndarray) -> np.ndarray:
        """Return drawing coordinates in the map plane."""
        return plane(self.geo.lonlat(points))


def draw(ax: Any, frame: MapFrame, points: np.ndarray, edges: np.ndarray, conductivity: np.ndarray,
         title: str = "", note: str = "", scale: float = 3.2, full: float = 1.0, names: bool = True) -> None:
    """
    Draw one network on the map: coastline, tubes by radius, then the cities.

    Parameters
    ----------
    points : array of float
        The network's points in the paper's drawing coordinates.
    conductivity : array of float
        Each tube's conductivity; drawn width is ``(conductivity / full) ** 0.25``.
    full : float
        The conductivity drawn at full width.
    """
    ax.set_facecolor(DISH)
    for piece in frame.coast:
        ax.plot(piece[:, 0], piece[:, 1], color=COAST, linewidth=0.8, zorder=1)
    radius = (np.clip(conductivity, 0.0, full) / full) ** 0.25
    shown = radius > 0.12
    projected = frame.project(points)
    segments = np.stack([projected[edges[shown, 0]], projected[edges[shown, 1]]], axis=1)
    ax.add_collection(LineCollection(list(segments), linewidths=0.2 + scale * radius[shown], colors=TUBE,
                                     alpha=0.95, capstyle="round", zorder=2))
    c = frame.cities
    sizes = np.full(len(c), 30.0)
    sizes[TOKYO] = 95.0
    ax.scatter(c[:, 0], c[:, 1], s=sizes, c=CITY, edgecolors=DISH, linewidths=1.0, zorder=3)
    if names:
        for i in NAMED:
            ax.annotate(ANCHORS[i][0], (c[i, 0], c[i, 1]), textcoords="offset points", xytext=(5, 4),
                        color=INK, fontsize=7.5, zorder=4,
                        path_effects=[patheffects.withStroke(linewidth=2.6, foreground=DISH)])
    pad = 0.07
    ax.set_xlim(c[:, 0].min() - pad, c[:, 0].max() + pad * 2.2)
    ax.set_ylim(c[:, 1].min() - pad, c[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=6)
    if note:
        ax.text(0.0, -0.02, note, transform=ax.transAxes, color=MUTED, fontsize=8.5, va="top")


def thickness_key(fig: Any, x: float, y: float, scale: float) -> None:
    """Draw a one-row key under the map: what a thick, a thinner and a fading tube look like."""
    for k, (radius, label) in enumerate(((1.0, "thickest tube"), (0.5, "half its radius, 1/16 of its flow"),
                                         (0.25, "nearly gone"))):
        xx = x + k * 0.31
        fig.add_artist(Line2D([xx, xx + 0.04], [y, y], color=TUBE, linewidth=0.2 + scale * radius,
                              solid_capstyle="round", transform=fig.transFigure))
        fig.text(xx + 0.05, y, label, color=MUTED, fontsize=8, va="center")


def timelapse(step2: Path, frames_file: Path, out: Path, title: str, coast: Path, fps: int = 15,
              hold: int = 45) -> None:
    """Render every frame of a run on the map and join them into an MP4."""
    graphs = np.load(step2 / "graphs.npz")
    mesh = "mesh" in frames_file.name
    points = graphs["mesh_points"] if mesh else graphs["cities"]
    edges = graphs["mesh_edges"] if mesh else graphs["city_edges"]
    frame = MapFrame(graphs["cities"], coast)
    data = np.load(frames_file)
    frames, times = data["frames"].astype(np.float64), data["t"]
    rounds = "rounds" in frames_file.name
    full = float(frames[-1].max())
    work = Path(tempfile.mkdtemp())
    try:
        for k, (d, t) in enumerate(zip(frames, times, strict=True)):
            fig = plt.figure(figsize=(7.2, 8.1), dpi=150, facecolor=DISH)
            ax = fig.add_axes((0.03, 0.11, 0.94, 0.77))
            clock = f"round {int(t)} of {len(times) - 1}" if rounds else f"t = {t:,.0f}"
            draw(ax, frame, points, edges, d, full=full)
            fig.text(0.05, 0.955, title, color=INK, fontsize=13, va="top")
            fig.text(0.05, 0.915, clock, color=MUTED, fontsize=11, va="top")
            thickness_key(fig, 0.05, 0.075, 3.2)
            fig.text(0.05, 0.025, "Cities from Tero et al., Science 2010, Fig. 2, placed on the map by a fit to 18 "
                     "recognised cities. Coastline: Natural Earth.", color=MUTED, fontsize=7.5, va="bottom")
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


def compare(step1: Path, step2: Path, out: Path, coast: Path) -> None:
    """One picture of six networks side by side on the map, each with its three scores."""
    nets = json.loads((step1 / "networks.json").read_text())
    checks = json.loads((step1 / "check.json").read_text())["panels"]
    loaded = json.loads((step2 / "results.json").read_text())
    results = loaded["rows"]
    dish = "the land" if loaded.get("dish") == "land only" else "an open dish"
    links = "city-to-city links over land" if loaded.get("dish") == "land only" else "city-to-city links"
    graphs = np.load(step2 / "graphs.npz")
    cities = graphs["cities"]
    frame = MapFrame(cities, coast)

    def row(part: str, graph: str, gamma: float, flow: float) -> dict[str, Any]:
        return next(r for r in results if r["part"] == part and r["graph"] == graph and r["gamma"] == gamma
                    and r["I0"] == flow)

    def scores(r: dict[str, Any]) -> str:
        return f"cost {r['TL_MST']:.2f}   trips {r['MD_MST']:.2f}   tolerance {r['FT']:.2f}"

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 10.6), dpi=150, facecolor=DISH)
    for key, ax, title in (("D", axes[0][0], "Tokyo rail network"), ("C", axes[0][1], "A real slime mould")):
        n = nets["networks"][key]
        pts = onto_cities(np.array(n["points"]), cities)
        edges = np.array([[int(i), int(j)] for i, j, _ in n["links"]])
        draw(ax, frame, pts, edges, np.full(len(edges), 0.06), title, scores(
            {"TL_MST": checks[key]["TL_MST"], "MD_MST": checks[key]["MD_MST"], "FT": checks[key]["FT"]})
             + "\nDrawn at one width: the paper gives no thicknesses.", scale=2.4, names=key == "D")
    panels = ((axes[0][2], "mesh", "steps", 1.15, 0.20, f"Rule on {dish}, rail-like setting"),
              (axes[1][0], "mesh", "steps", 1.80, 2.00, f"Rule on {dish}, typical setting"),
              (axes[1][1], "city-links", "steps", 1.80, 2.00, f"Rule on {links}, 30,000 steps"),
              (axes[1][2], "rounds", "rounds", 1.80, 2.00, f"Rule on {links}, 30 rounds"))
    for ax, kind, part, gamma, flow, title in panels:
        graph = "mesh" if kind == "mesh" else "city-links"
        r = row(part, graph, gamma, flow)
        pts = graphs["mesh_points"] if graph == "mesh" else cities
        edges = graphs["mesh_edges"] if graph == "mesh" else graphs["city_edges"]
        final = np.load(step2 / f"frames-{kind}-g{gamma:.2f}-i{flow:.2f}.npz")["frames"][-1].astype(np.float64)
        kept = {tuple(k) for k in r["kept"]}
        alive = np.array([tuple(e) in kept for e in edges.tolist()])
        draw(ax, frame, pts, edges[alive], final[alive], title, scores(r) + "\nWidth follows each tube's radius.",
             scale=2.4, full=float(final[alive].max()), names=False)
    fig.text(0.02, 0.985, "Six networks connecting the same 33 cities around Tokyo", color=INK, fontsize=15,
             va="top")
    fig.text(0.02, 0.957, "Scores against the shortest possible network: cost and trip length as multiples of it "
             "(lower is better), tolerance the chance every city stays connected after one link fails.",
             color=MUTED, fontsize=9.5, va="top")
    fig.text(0.02, 0.008, "Cities from Tero et al., Science 2010, Fig. 2, placed on the map by a fit to 18 recognised "
             "cities (median miss 1.9 km). Coastline: Natural Earth.", color=MUTED, fontsize=8, va="bottom")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.05, wspace=0.04, hspace=0.2)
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
    t.add_argument("--coast", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("step1", type=Path)
    c.add_argument("step2", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--coast", type=Path, required=True)
    b = sub.add_parser("board-load")
    b.add_argument("step3", type=Path)
    b.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "timelapse":
        timelapse(args.step2, args.frames, args.out, args.title, args.coast)
    elif args.command == "compare":
        compare(args.step1, args.step2, args.out, args.coast)
    else:
        board_load(args.step3, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
