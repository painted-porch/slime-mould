"""
Step 1: read the city positions and four networks out of Tero et al. (2010), Fig. 2, panels C to F.

Panels C to F of the paper's Fig. 2 are drawn as vectors: every city is a
small filled circle and every tube or track a straight line or a chain of
them. This script reads those shapes from the PDF the reader supplies, so the
positions and links are exact copies of the drawing, not readings by eye:

- C: a slime mould network (illuminated arena).
- D: the Tokyo-area rail network.
- E: the minimum spanning tree of the cities.
- F: that tree with cross-links added.

How it works: the circles are grouped into the four panels by the panel
letters, each of which sits at its panel's top; each line segment goes to the panel whose
circles span its midpoint. Within a panel, a segment end within 1 point of a
circle's centre joins that city, and ends within 0.3 points of each other are
one point. Chains of points where exactly two segments meet are bends and are
merged into one link whose length is the chain's length; points where three
or more meet are junctions. The panels are the same map drawn at slightly
different positions and sizes, so each panel's cities are matched one to one
to panel E's after fitting a shift and a scale.

The PDF is not part of this repository, and neither is what this script
writes: run it on your own copy of the paper.

Usage
-----
    .venv/bin/python scripts/step1_extract_networks.py PAPER.pdf OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from slime_mould.networks import Network, city_network, delaunay_pairs, mst_pairs, score

PANELS = ("C", "D", "E", "F")
NAMES = {"C": "slime mould (illuminated)", "D": "rail", "E": "minimum spanning tree",
         "F": "spanning tree with cross-links"}
SNAP_TO_CITY = 1.0
SNAP_TOGETHER = 0.3


Shapes = tuple[list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]], dict[str, float]]


def read_shapes(pdf: Path) -> Shapes:
    """Return the circles' centres, the line segments, and the panel letters' tops in Fig. 2 C to F."""
    import pymupdf

    page = pymupdf.open(pdf)[1]  # type: ignore[no-untyped-call]
    floor = 0.53 * page.rect.height
    centres: list[tuple[float, float]] = []
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for shape in page.get_drawings():
        if shape["rect"].y0 <= floor:
            continue
        kinds = {item[0] for item in shape["items"]}
        if kinds == {"c"}:
            r = shape["rect"]
            centres.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        else:
            segments += [((it[1].x, it[1].y), (it[2].x, it[2].y)) for it in shape["items"] if it[0] == "l"]
    left = min(x for x, _ in centres) - 20
    words = page.get_text("words")  # type: ignore[no-untyped-call]
    letters = {w[4]: float(w[1]) for w in words
               if w[4] in PANELS and w[1] > floor - 10 and w[0] > left}
    if sorted(letters) != list(PANELS):
        raise SystemExit(f"could not find the panel letters C to F, found {sorted(letters)}")
    return centres, segments, letters


def split_panels(centres: list[tuple[float, float]], letters: dict[str, float]) -> list[list[tuple[float, float]]]:
    """Group the circles into the four panels, top to bottom, cutting at the top of each panel's letter."""
    cuts = [letters[k] for k in PANELS[1:]]
    groups: list[list[tuple[float, float]]] = [[] for _ in PANELS]
    for c in centres:
        groups[sum(c[1] >= cut for cut in cuts)].append(c)
    return groups


def panel_network(dots: list[tuple[float, float]],
                  segments: list[tuple[tuple[float, float], tuple[float, float]]]) -> tuple[Network, dict[str, Any]]:
    """Build one panel's network: cities, junctions, and links with bends merged."""
    points: list[tuple[float, float]] = list(dots)
    city_count = len(dots)

    def point_of(p: tuple[float, float]) -> int:
        best = min(range(city_count), key=lambda j: math.dist(p, points[j]))
        if math.dist(p, points[best]) <= SNAP_TO_CITY:
            return best
        for j in range(city_count, len(points)):
            if math.dist(p, points[j]) <= SNAP_TOGETHER:
                return j
        points.append(p)
        return len(points) - 1

    neighbours: dict[int, set[int]] = defaultdict(set)
    for a, b in segments:
        i, j = point_of(a), point_of(b)
        if i != j:
            neighbours[i].add(j)
            neighbours[j].add(i)
    keep = {p for p in neighbours if p < city_count or len(neighbours[p]) != 2}
    links: set[tuple[int, int, float]] = set()
    for start in keep:
        for first in neighbours[start]:
            previous, here, length = start, first, math.dist(points[start], points[first])
            while here not in keep:
                nxt = next(q for q in neighbours[here] if q != previous)
                length += math.dist(points[here], points[nxt])
                previous, here = here, nxt
            if start < here:
                links.add((start, here, round(length, 6)))
    used = sorted(keep | set(range(city_count)))
    index = {p: k for k, p in enumerate(used)}
    network = Network(np.array([points[p] for p in used]), tuple(range(city_count)),
                      tuple(sorted((index[i], index[j], length) for i, j, length in links)))
    loose = [p for p in keep if p >= city_count and len(neighbours[p]) == 1]
    unlinked = [c for c in range(city_count) if c not in neighbours]
    return network, {"cities": city_count, "junctions": len(used) - city_count, "links": len(network.links),
                     "dangling_ends": len(loose), "cities_without_links": len(unlinked)}


def align(reference: list[tuple[float, float]], other: list[tuple[float, float]]) -> tuple[list[int], float]:
    """
    Match each reference city to a city of another panel, allowing the panel its own position and size.

    Both sets are centred and scaled to unit spread, paired one to one at least total distance, and then the
    other panel's shift and scale onto the reference are fitted by least squares over the pairs.

    Returns
    -------
    tuple
        For each reference city, the index of its match in ``other``; and the largest distance between a
        reference city and its fitted match, in the reference's units.
    """
    from scipy.optimize import linear_sum_assignment

    ref, oth = np.array(reference), np.array(other)

    def unit(a: np.ndarray) -> np.ndarray:
        centred = a - a.mean(axis=0)
        out: np.ndarray = centred / np.sqrt((centred ** 2).sum(axis=1).mean())
        return out

    cost = np.linalg.norm(unit(ref)[:, None, :] - unit(oth)[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    order = [int(c) for _, c in sorted(zip(rows, cols, strict=True))]
    matched = oth[order]
    design = np.column_stack([matched.reshape(-1), np.tile([1.0, 0.0], len(ref)), np.tile([0.0, 1.0], len(ref))])
    (scale, dx, dy), *_ = np.linalg.lstsq(design, ref.reshape(-1), rcond=None)
    fitted = matched * scale + [dx, dy]
    return order, float(np.linalg.norm(fitted - ref, axis=1).max())


def main() -> int:
    """Extract, check against the paper's reported values, and write the networks and the check."""
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    centres, segments, letters = read_shapes(args.pdf)
    groups = split_panels(centres, letters)
    if [len(g) for g in groups] != [len(groups[0])] * 4:
        raise SystemExit(f"the panels hold different numbers of cities: {[len(g) for g in groups]}")
    spans = [(min(y for _, y in g) - 2.0, max(y for _, y in g) + 2.0) for g in groups]
    by_panel: list[list[tuple[tuple[float, float], tuple[float, float]]]] = [[] for _ in groups]
    for a, b in segments:
        mid = (a[1] + b[1]) / 2
        k = min(range(4), key=lambda q: 0.0 if spans[q][0] <= mid <= spans[q][1]
                else min(abs(mid - spans[q][0]), abs(mid - spans[q][1])))
        by_panel[k].append((a, b))
    reference = groups[PANELS.index("E")]
    cities = np.array(reference)
    out: dict[str, Any] = {"source": "Tero et al. 2010, Science 327:439, Fig. 2 C-F, read from the PDF's vectors",
                           "units": "PDF points; only ratios are used", "cities": cities.round(4).tolist(),
                           "networks": {}}
    report: dict[str, Any] = {"panels": {}}
    for key, dots, segs in zip(PANELS, groups, by_panel, strict=True):
        order, worst = align(reference, dots)
        network, counts = panel_network([dots[j] for j in order], segs)
        counts["worst_city_mismatch_after_shift"] = round(worst, 4)
        counts["segments"] = len(segs)
        out["networks"][key] = {"name": NAMES[key], "points": network.points.round(4).tolist(),
                                "links": [list(link) for link in network.links]}
        own_cities = network.points[list(network.cities)]
        s = score(network, own_cities) if network.connects_all_cities() else None
        report["panels"][key] = {"name": NAMES[key], **counts,
                                 "connects_all_cities": network.connects_all_cities(),
                                 "TL_MST": None if s is None else round(s.tl_mst, 3),
                                 "MD_MST": None if s is None else round(s.md_mst, 3),
                                 "FT": None if s is None else round(s.ft, 3)}
    drawn_mst = {(min(i, j), max(i, j)) for i, j, _ in out["networks"]["E"]["links"]}
    report["drawn_E_equals_computed_mst"] = drawn_mst == set(mst_pairs(cities))
    report["drawn_E_minus_computed"] = sorted(drawn_mst - set(mst_pairs(cities)))
    report["computed_minus_drawn_E"] = sorted(set(mst_pairs(cities)) - drawn_mst)
    delaunay = city_network(cities, delaunay_pairs(cities))
    report["delaunay_TL_MST"] = round(score(delaunay, cities).tl_mst, 3)
    report["paper"] = {"rail_TL_MST": "about 1.8", "rail_MD_MST": 0.85,
                       "rail_share_of_single_faults_that_disconnect": 0.04, "delaunay_TL_MST": "about 4.6",
                       "slime_mould_TL_MST_mean_sd_n": [1.75, 0.30, 21], "slime_mould_MD_MST_mean_sd": [0.85, 0.04],
                       "illuminated_slime_mould_share_disconnecting_mean_sd": [0.14, 0.04]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "networks.json").write_text(json.dumps(out, indent=1))
    (args.out / "check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
