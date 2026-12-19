"""
Print figures of the animated maps: chosen runs side by side at one round, drawn at true print size.

The figure is drawn at its printed size, so a font size in points is the size on paper. It reads the same run data
as the page (``anim_data.gather()``, cached by ``render_wide.py``) and writes a PNG and, beside it, a vector PDF.
The look is light for print: dark amber tubes on white, the thickest darkest, a few named cities, no water names,
no credit line (the caption carries it: cities from Tero et al. 2010; coastline Natural Earth).

Usage, from the repository root::

    .venv/bin/python site/render_print.py ai-local rule --heads "33 AI agents" "The slime mold's rule" \\
        --round 30 --width-cm 6.5 --height-cm 3.7 --px 3600 --out FIGURE.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

CACHE = Path.home() / "marcus-experiments/slime-mould/wide/maps.json"
#: Thin tubes pale, thick tubes dark, so thickness reads in grey as well as in colour.
TUBES = LinearSegmentedColormap.from_list("print", ["#e3c27a", "#c98a1c", "#8a5200", "#4a2a00"])
#: The cities named, with where each label sits from its dot (points right, points up, alignment).
NAMES = {15: ("Tokyo", -2.0, 2.0, "right"), 3: ("Chiba", 2.0, -1.0, "left"), 24: ("Mito", -2.5, -2.5, "right"),
         28: ("Takasaki", 1.5, -6.5, "left"), 0: ("Odawara", 0.0, -7.0, "left"), 7: ("Tateyama", 2.0, 0.5, "left")}


def draw(ax: Any, data: dict[str, Any], run: str, round_: int, head: str, pt: float, line: float) -> int:
    """Draw one run's network at one round on ``ax``; return how many tubes are alive."""
    r = data["runs"][run]
    points = np.array(r["points"])
    row = r["rounds"][min(round_, len(r["rounds"]) - 1)]
    w = np.array(row["w"]) / 255.0
    alive = w > 0
    for piece in data["coast"]:
        p = np.array(piece).reshape(-1, 2)
        ax.plot(p[:, 0], p[:, 1], color="#9fb3bd", linewidth=0.35 * line, zorder=1)
    tubes = np.array(r["tubes"])[alive]
    order = np.argsort(w[alive])
    segs = [[points[a], points[b]] for a, b in tubes[order]]
    widths = (0.45 + 1.6 * w[alive][order]) * line
    ax.add_collection(LineCollection(segs, linewidths=widths, colors=TUBES(w[alive][order]), capstyle="round", zorder=2))
    sizes = np.full(len(points), 1.6 * line)
    sizes[r["rounds"][0]["food"]] = 3.2 * line
    ax.scatter(points[:, 0], points[:, 1], s=sizes ** 2, c="#1d2326", edgecolors="white", linewidths=0.3 * line, zorder=3)
    halo = [patheffects.withStroke(linewidth=1.6, foreground="white")]
    for i, (name, dx, dy, align) in NAMES.items():
        x, y = points[i]
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=pt, color="#1d2326",
                    ha=align, zorder=4, path_effects=halo)
    xs, ys = points[:, 0], points[:, 1]
    ax.set_xlim(xs.min() - 0.05, xs.max() + 0.13)
    ax.set_ylim(ys.min() - 0.08, ys.max() + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    # One short heading above the map; at print size a tube count beside it would not fit, so the caption carries it.
    ax.text(0.0, 1.02, head, transform=ax.transAxes, fontsize=pt, color="#1d2326", ha="left", va="bottom",
            fontweight="bold")
    return int(alive.sum())


def main() -> int:
    """Write the figure as PNG and PDF."""
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--heads", nargs="+", required=True)
    parser.add_argument("--round", type=int, default=30)
    parser.add_argument("--width-cm", type=float, default=6.5)
    parser.add_argument("--height-cm", type=float, default=3.7)
    parser.add_argument("--px", type=int, default=3600, help="width of the PNG in pixels")
    parser.add_argument("--pt", type=float, default=7.0, help="text size on paper, in points")
    parser.add_argument("--line", type=float, default=1.0, help="scale for tube widths")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.cache.read_text())
    width_in, height_in = args.width_cm / 2.54, args.height_cm / 2.54
    fig, axes = plt.subplots(1, len(args.runs), figsize=(width_in, height_in), facecolor="white")
    axes = np.atleast_1d(axes)
    for ax, run, head in zip(axes, args.runs, args.heads, strict=True):
        draw(ax, data, run, args.round, head, args.pt, args.line)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.90, wspace=0.06)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.px / width_in, facecolor="white")
    fig.savefig(args.out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(args.out, args.out.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
