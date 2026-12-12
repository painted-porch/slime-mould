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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from slime_mould.chain import CANDIDATES, FAR, PLACES, place_branches
from slime_mould.geo import ANCHORS, coastline, fit, plane
from slime_mould.networks import city_network, mst_pairs, onto_cities

DISH = "#1d2326"
TUBE = "#f2c230"
CITY = "#f4f1e8"
INK = "#e8e4d8"
MUTED = "#9aa3a6"
COAST = "#4f7486"
CUT = "#e8705a"
WATER_LABEL = "#5f8aa0"
TOKYO = 15
FFMPEG = "/opt/homebrew/bin/ffmpeg"
#: Cities named on the maps: a few spread over the region.
NAMED = (15, 0, 16, 7, 28, 24, 3, 12)
#: Tube colour by thickness: one hue (the slime mould's yellow), dim amber for a thin tube receding toward the
#: dark dish, bright pale yellow for the thickest; width follows thickness too, so colour is never the only cue.
THICKNESS_COLOURS = LinearSegmentedColormap.from_list(
    "thickness", ["#5a4314", "#8c6516", "#c48d1e", "#eab62c", "#ffe58a"])
#: Water named on the maps, by longitude and latitude.
WATER = (("Tokyo Bay", 139.83, 35.47), ("Sagami Bay", 139.33, 35.16), ("Pacific Ocean", 140.55, 35.02))
STROKE = [patheffects.withStroke(linewidth=2.6, foreground=DISH)]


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
        self.raw_cities = cities
        self.cities = self.project(cities)
        self.coast = [plane(piece) for piece in coastline(coast)]

    def project(self, points: np.ndarray) -> np.ndarray:
        """Return drawing coordinates in the map plane."""
        return plane(self.geo.lonlat(points))


def draw(ax: Any, frame: MapFrame, points: np.ndarray, edges: np.ndarray, conductivity: np.ndarray,
         title: str = "", note: str = "", scale: float = 3.2, full: float = 1.0, names: bool = True,
         geography: bool = True, food: int = TOKYO, empty: tuple[int, ...] = (), new_food: int | None = None) -> None:
    """
    Draw one network on the map: coastline and water names, tubes by thickness, then the cities.

    A city left with no visible tube is ringed, because it is cut off from food.

    Parameters
    ----------
    points : array of float
        The network's points in the paper's drawing coordinates.
    conductivity : array of float
        Each tube's conductivity; its drawn radius is ``(conductivity / full) ** 0.25``, which sets both the
        line's width and its colour.
    full : float
        The conductivity drawn thickest.
    geography : bool
        Name the water and draw a 50 km scale bar.
    food : int
        The city with the most food, drawn as the large dot (Tokyo, until the food moves).
    empty : tuple of int
        Places with no food (the chain task's route), drawn as small hollow dots and never ringed.
    new_food : int or None
        The chain task's new food source, labelled; ringed as "not reached" while no tube joins it.
    """
    ax.set_facecolor(DISH)
    for piece in frame.coast:
        ax.plot(piece[:, 0], piece[:, 1], color=COAST, linewidth=0.8, zorder=1)
    if geography:
        for name, lon, lat in WATER:
            where = plane(np.array([[lon, lat]]))[0]
            ax.text(where[0], where[1], name, color=WATER_LABEL, fontsize=7.5, style="italic", ha="center",
                    va="center", zorder=1)
    radius = (np.clip(conductivity, 0.0, full) / full) ** 0.25
    shown = radius > 0.12
    projected = frame.project(points)
    segments = np.stack([projected[edges[shown, 0]], projected[edges[shown, 1]]], axis=1)
    order = np.argsort(radius[shown])
    ax.add_collection(LineCollection([segments[i] for i in order], linewidths=0.3 + scale * radius[shown][order],
                                     colors=THICKNESS_COLOURS(radius[shown][order]), capstyle="round", zorder=2))
    c = frame.cities
    fed = np.array([i for i in range(len(c)) if i not in empty])
    sizes = np.full(len(c), 30.0)
    sizes[food] = 95.0
    ax.scatter(c[fed, 0], c[fed, 1], s=sizes[fed], c=CITY, edgecolors=DISH, linewidths=1.0, zorder=3)
    if empty:
        hollow = list(empty)
        ax.scatter(c[hollow, 0], c[hollow, 1], s=22, facecolors=DISH, edgecolors=CITY, linewidths=1.0, zorder=3)
    lonely = [i for i in cut_off(len(c), edges, shown) if i not in empty]
    if lonely:
        ax.scatter(c[lonely, 0], c[lonely, 1], s=260, facecolors="none", edgecolors=CUT, linewidths=1.6, zorder=3)
        for i in lonely:
            ax.annotate("not reached" if i == new_food else "cut off", (c[i, 0], c[i, 1]), textcoords="offset points",
                        xytext=(12, -12) if i == new_food else (9, -12), color=CUT, fontsize=7.5, zorder=4, path_effects=STROKE)
    if new_food is not None:
        ax.annotate("new food", (c[new_food, 0], c[new_food, 1]), textcoords="offset points", xytext=(12, 2),
                    color=INK, fontsize=7.5, zorder=4, path_effects=STROKE)
    if names:
        for i in NAMED:
            ax.annotate(ANCHORS[i][0], (c[i, 0], c[i, 1]), textcoords="offset points", xytext=(5, 4),
                        color=INK, fontsize=7.5, zorder=4, path_effects=STROKE)
    pad = 0.07
    x0, x1 = c[:, 0].min() - pad, c[:, 0].max() + pad * 2.2
    y0, y1 = c[:, 1].min() - pad, c[:, 1].max() + pad
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    if geography:
        bar = 50.0 / 111.2
        bx, by = x0 + 0.03, y0 + 0.035
        ax.plot([bx, bx + bar], [by, by], color=INK, linewidth=1.6, solid_capstyle="butt", zorder=4)
        ax.text(bx + bar / 2, by + 0.02, "50 km", color=INK, fontsize=7.5, ha="center", va="bottom", zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=6)
    if note:
        ax.text(0.0, -0.02, note, transform=ax.transAxes, color=MUTED, fontsize=8.5, va="top")


def cut_off(cities: int, edges: np.ndarray, shown: np.ndarray) -> list[int]:
    """Return the cities that touch no visible tube."""
    touched = set(edges[shown].ravel().tolist())
    return [i for i in range(cities) if i not in touched]


def how_to_read(fig: Any, left: float, bottom: float, width: float, scale: float, empty: bool = False) -> None:
    """
    Draw the key under the map: what a dot is, what a line is, and a bar from thin to thick tubes.

    The bar samples the same colours and widths the map uses, so the key reads the map directly. With ``empty``
    it also explains the hollow dot of a place with no food.
    """
    if empty:
        fig.add_artist(Line2D([left + 0.006], [bottom + 0.004], marker="o", markersize=4.5, color=DISH,
                              markeredgecolor=CITY, linestyle="none", transform=fig.transFigure))
        fig.text(left + 0.02, bottom + 0.004, "an empty place with no food", color=MUTED, fontsize=8, va="center")
    fig.text(left, bottom + 0.052, "How to read this map", color=INK, fontsize=9, fontweight="bold", va="center")
    fig.add_artist(Line2D([left + 0.006], [bottom + 0.026], marker="o", markersize=5.5, color=CITY,
                          markeredgecolor=DISH, linestyle="none", transform=fig.transFigure))
    fig.text(left + 0.02, bottom + 0.026, "a city with food (the large dot has the most)", color=MUTED, fontsize=8,
             va="center")
    bar_left, bar_width = left + 0.48, width - 0.48
    steps = 24
    for k in range(steps):
        r = 0.25 + 0.75 * k / (steps - 1)
        x = bar_left + bar_width * k / steps
        fig.add_artist(Line2D([x, x + bar_width / steps], [bottom + 0.026, bottom + 0.026],
                              color=THICKNESS_COLOURS(r), linewidth=0.3 + scale * r, solid_capstyle="butt",
                              transform=fig.transFigure))
    fig.text(bar_left, bottom + 0.004, "thin tube, about to vanish", color=MUTED, fontsize=7.5, va="center")
    fig.text(bar_left + bar_width, bottom + 0.004, "thick, busy tube", color=MUTED, fontsize=7.5, va="center",
             ha="right")
    fig.text(bar_left, bottom + 0.052, "a tube carrying food between cities", color=MUTED, fontsize=8,
             va="center")


def frame_counts(frame: MapFrame, points: np.ndarray, edges: np.ndarray, conductivity: np.ndarray,
                 full: float, mst_length: float) -> tuple[int, float]:
    """Return how many tubes are visible and their total length as a multiple of the shortest network."""
    radius = (np.clip(conductivity, 0.0, full) / full) ** 0.25
    shown = radius > 0.12
    lengths = np.linalg.norm(points[edges[shown, 0]] - points[edges[shown, 1]], axis=1)
    return int(shown.sum()), float(lengths.sum() / mst_length)


def timelapse(step2: Path, frames_file: Path, out: Path, title: str, coast: Path, subtitle: str = "",
              fps: int = 15, hold: int = 45, food_moves: tuple[int, int] | None = None,
              food_branch: int | None = None) -> None:
    """
    Render every frame of a run on the map, with an explanation a stranger can follow, and join them into an MP4.

    Each frame carries a headline, one sentence on what is happening, live counts (the round or time, the tubes
    left, and their total length against the shortest network linking every city), the map with its water named
    and a scale bar, and a key.

    ``food_moves`` is (round, city): from that round on the large dot is that city, and the counts say so.
    ``food_branch`` (1 to 3) draws the branch task (M-0237): the nine new places north of city 23 and their nine
    tubes, which are the last nine in the frames, with the food at that branch's far place, and says each frame
    whether the food is joined.
    """
    graphs = np.load(step2 / "graphs.npz")
    mesh = "mesh" in frames_file.name
    points = graphs["mesh_points"] if mesh else graphs["cities"]
    edges = graphs["mesh_edges"] if mesh else graphs["city_edges"]
    frame = MapFrame(graphs["cities"], coast)
    mst_length = city_network(graphs["cities"], mst_pairs(graphs["cities"])).total_length()
    chain = food_branch is not None
    empty: tuple[int, ...] = ()
    new_food = None
    if food_branch is not None:
        points = np.vstack([points, place_branches(graphs["cities"])])
        edges = np.vstack([edges, np.array(CANDIDATES)])
        frame.cities = frame.project(points)
        new_food = FAR[food_branch - 1]
        empty = tuple(p for p in PLACES if p != new_food)
    data = np.load(frames_file)
    frames, times = data["frames"].astype(np.float64), data["t"]
    rounds = "rounds" in frames_file.name
    full = float(frames[-1].max())
    total = len(edges)
    work = Path(tempfile.mkdtemp())
    try:
        for k, (d, t) in enumerate(zip(frames, times, strict=True)):
            fig = plt.figure(figsize=(7.2, 8.8), dpi=150, facecolor=DISH)
            ax = fig.add_axes((0.03, 0.135, 0.94, 0.69))
            moved_to = food_moves[1] if food_moves is not None and int(t) >= food_moves[0] else None
            draw(ax, frame, points, edges, d, full=full, food=TOKYO if moved_to is None else moved_to,
                 empty=empty, new_food=new_food)
            if food_branch is not None:
                new = d[-len(CANDIDATES):] > 0
                mine = slice(3 * (food_branch - 1), 3 * food_branch)
                others = int(new.sum() - new[mine].sum())
                status = (f"The new food is joined along branch {food_branch}: food flows to it." if bool(new[mine].all())
                          else f"The new food is not reached: {int(new[mine].sum())} of its branch's 3 tubes are "
                               f"built.")
                status += f" Tubes built on the other two branches: {others}."
                fig.text(0.05, 0.836, status, color=INK, fontsize=8.5, va="center")
            alive, ratio = frame_counts(frame, points, edges, d, full, mst_length)
            clock = f"Round {int(t)} of {len(times) - 1}" if rounds else f"Time {t:,.0f}"
            if moved_to is not None and food_moves is not None:
                fig.text(0.05, 0.836, f"Most of the food is now at {ANCHORS[moved_to][0]} (moved at round "
                         f"{food_moves[0]}; the cities were not told).", color=INK, fontsize=8.5, va="center")
            fig.text(0.05, 0.965, title, color=INK, fontsize=13.5, fontweight="bold", va="top")
            if subtitle:
                fig.text(0.05, 0.928, subtitle, color=MUTED, fontsize=9, va="top", wrap=True)
            fig.text(0.05, 0.858, f"{clock}   ·   {alive:,} of {total:,} tubes left   ·   total length {ratio:.1f} × "
                     f"the shortest possible network", color=INK, fontsize=9, va="center")
            how_to_read(fig, 0.05, 0.05, 0.9, 3.2, empty=chain)
            fig.text(0.05, 0.015, "Cities from Tero et al., Science 2010, Fig. 2, placed on the map by a fit to 18 "
                     "recognised cities. Coastline: Natural Earth.", color=MUTED, fontsize=6.8, va="bottom")
            if chain:
                fig.text(0.05, 0.002, "The nine northern places are invented for this task.", color=MUTED,
                         fontsize=6.8, va="bottom")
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
    t.add_argument("--subtitle", default="")
    t.add_argument("--food-moves", nargs=2, type=int, metavar=("ROUND", "CITY"), default=None)
    t.add_argument("--food-branch", type=int, choices=(1, 2, 3), default=None,
                   help="the branch task: draw the nine new places, the food on this branch")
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
        timelapse(args.step2, args.frames, args.out, args.title, args.coast, args.subtitle,
                  food_moves=tuple(args.food_moves) if args.food_moves else None, food_branch=args.food_branch)
    elif args.command == "compare":
        compare(args.step1, args.step2, args.out, args.coast)
    else:
        board_load(args.step3, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
