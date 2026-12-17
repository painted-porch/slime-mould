"""
The data behind the story page's animated maps, read from each run's record of every round.

A run keeps every tube's conductivity after each round (``frames-*.npz``). From those this module rebuilds, round by
round, what a viewer needs to see a network form: each tube's drawn width, the food flowing through it, the
network's total cost, which cities are cut off, and, for the branch task, whether the new food is joined. Flows and
costs are recomputed with the same network and food weights the run used, so the moving dots on the page are the
flows the world posted on the board.

Every map shares one drawing plane (longitude shrunk by the cosine of the latitude, and latitude); :func:`coast`
returns the coastline once for the whole page.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))

import step4_ai_cities as s
import step6_chain as c6

from slime_mould.ai_rounds import material_price, network_cost
from slime_mould.chain import CANDIDATES, FAR, PLACES
from slime_mould.geo import ANCHORS, coastline, fit, plane

RUNS = Path.home() / "marcus-experiments/slime-mould"
STEP1 = RUNS / "step1"
COAST = RUNS / "geo/natural-earth-10m-coastline/ne_10m_coastline.shp"
#: The cities named on the maps, as in the time lapses.
NAMED = (15, 0, 16, 7, 28, 24, 3, 12)
TOKYO, TAKASAKI = 15, 28
#: Water named on the maps, by longitude and latitude.
WATER = (("Tokyo Bay", 139.83, 35.47), ("Sagami Bay", 139.33, 35.16), ("Pacific Ocean", 140.55, 35.02))


def _byte(x: np.ndarray) -> list[int]:
    """Values in 0..1 as whole numbers 0..255, the page's compact form."""
    return [int(v) for v in np.round(np.clip(x, 0.0, 1.0) * 255)]


def _unreached(n: int, edges: np.ndarray, alive: np.ndarray, home: int) -> list[int]:
    """Return the places not joined to ``home`` by living tubes."""
    e = edges[alive]
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return [i for i in range(n) if labels[i] != labels[home]]


def _simplify(piece: np.ndarray, tol: float) -> np.ndarray:
    """Drop coastline points closer than ``tol`` to the last kept one; the drawing needs no finer detail."""
    kept = [piece[0]]
    for p in piece[1:]:
        if np.linalg.norm(p - kept[-1]) >= tol:
            kept.append(p)
    kept.append(piece[-1])
    return np.array(kept)


def coast() -> list[list[float]]:
    """The coastline in the drawing plane, simplified, each piece as a flat list x0, y0, x1, y1, ..."""
    out = []
    for piece in coastline(COAST):
        p = _simplify(plane(piece), 0.004)
        if len(p) >= 2:
            out.append([round(float(v), 4) for v in p.ravel()])
    return out


def water() -> list[dict[str, Any]]:
    """The water names and where they sit in the drawing plane."""
    out = []
    for name, lon, lat in WATER:
        x, y = plane(np.array([[lon, lat]]))[0]
        out.append({"name": name, "x": round(float(x), 4), "y": round(float(y), 4)})
    return out


def _frames(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(next(folder.glob("frames-*.npz")))
    return data["frames"].astype(np.float64), data["t"]


def city_run(folder: Path, shift: tuple[int, int, float] | None = None, costed: bool = True) -> dict[str, Any]:
    """
    One run on the 33 cities: every round's tube widths, flows, total cost and cut-off cities.

    Parameters
    ----------
    folder : Path
        The run's folder, holding ``frames-*.npz``.
    shift : tuple or None
        (round, city, weight): from that round on, most of the food is at that city (the moving-food task).
    costed : bool
        Count the cost each round. Off for the rule's own run, whose conductivities are not on the agents'
        thickness scale, so the agents' cost would misprice it.
    """
    cities, links, lengths = s.setup(STEP1, COAST)
    edges = np.array(links, dtype=np.int64)
    length_km = np.array([lengths[link] for link in links])
    frames, t = _frames(folder)
    net = s.network(cities, links)
    _, _, square0 = net.expected_all()
    price = material_price(square0)
    base = net.weights.copy()
    moved = np.ones(len(cities))
    if shift is not None:
        moved[shift[1]] = shift[2]
    moved /= moved.sum()
    full = float(frames[-1].max())
    rounds, flows = [], []
    for frame, r in zip(frames, t, strict=True):
        after = shift is not None and int(r) >= shift[0]
        net.weights = moved if after else base
        net.conductivity = frame.copy()
        alive = frame > 0
        _, flow, _ = net.expected_all()
        flows.append(np.where(alive, flow, 0.0))
        lost = _unreached(len(cities), edges, alive, TOKYO)
        cost = None if lost or not costed else round(network_cost(net, alive, length_km, price)["total"])
        radius = np.where(alive, (np.clip(frame, 0.0, full) / full) ** 0.25, 0.0)
        rounds.append({"w": _byte(radius), "cost": cost, "cut": lost,
                       "food": shift[1] if after and shift is not None else TOKYO})
    top = max(float(f.max()) for f in flows)
    for row, flow in zip(rounds, flows, strict=True):
        row["f"] = _byte(np.sqrt(flow / top))
    where = plane(fit(cities).lonlat(cities))
    return {"points": [[round(float(x), 4), round(float(y), 4)] for x, y in where], "tubes": edges.tolist(),
            "names": {str(i): ANCHORS[i][0] for i in NAMED}, "rounds": rounds, "empty": [], "newFood": None,
            "shift": list(shift[:2]) if shift else None, "costed": costed}


def branch_run(folder: Path, food_branch: int) -> dict[str, Any]:
    """
    One run of the branch task: the 33 cities plus nine new places north of city 23, food at one far place.

    ``food_branch`` is 1, 2 or 3, as the run's record names it. Each round says whether the food is joined and how
    many tubes are built on the two branches without food.
    """
    points, links, _ = c6.world(STEP1, COAST)
    edges = np.array(links, dtype=np.int64)
    frames, _ = _frames(folder)
    far = FAR[food_branch - 1]
    net = c6.chain_network(points, links, food_branch - 1, 1.0)
    full = float(frames[-1][: len(links) - len(CANDIDATES)].max())
    new = slice(len(links) - len(CANDIDATES), len(links))
    mine = set(range(3 * (food_branch - 1), 3 * food_branch))
    rounds, flows = [], []
    for frame in frames:
        net.conductivity = frame.copy()
        alive = frame > 0
        _, flow, _ = net.expected_all()
        flows.append(np.where(alive, flow, 0.0))
        built = alive[new]
        lost = [i for i in _unreached(len(points), edges, alive, TOKYO) if i < 33]
        radius = np.where(alive, (np.clip(frame, 0.0, full) / full) ** 0.25, 0.0)
        rounds.append({"w": _byte(radius), "cost": None, "cut": lost, "food": TOKYO,
                       "joined": bool(all(built[k] for k in mine)),
                       "waste": int(sum(1 for k in range(len(CANDIDATES)) if built[k] and k not in mine))})
    top = max(float(f.max()) for f in flows)
    for row, flow in zip(rounds, flows, strict=True):
        row["f"] = _byte(np.sqrt(flow / top))
    where = plane(fit(points[:33]).lonlat(points))
    return {"points": [[round(float(x), 4), round(float(y), 4)] for x, y in where], "tubes": edges.tolist(),
            "names": {str(i): ANCHORS[i][0] for i in NAMED}, "rounds": rounds,
            "empty": [p for p in PLACES if p != far], "newFood": far, "shift": None, "branch": True,
            "foodTubes": [len(links) - len(CANDIDATES) + k for k in sorted(mine)],
            "costed": False}


def board(folder: Path) -> dict[str, Any]:
    """
    Every message one run's agents read off the board, and every reply they wrote back, word for word.

    Each row is [place, round, what it read, what it wrote back, whether the reply was usable], from the run's
    ``calls.jsonl``. The story page loads these files only when a reader scrolls to a map that shows them.
    """
    import json

    rows = []
    for line in (folder / "calls.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "city" not in r or r.get("asked") is None:
            continue
        rows.append([int(r["city"]), int(r["round"]), r["asked"], r.get("answer") or "", bool(r.get("ok"))])
    rows.sort(key=lambda row: (row[1], row[0]))
    return {"rows": rows}


#: The runs whose agents' messages the story page shows, by the name the page uses.
BOARDS = {"ai-local": RUNS / "step4-rerun/local", "ai-shuffled": RUNS / "step4-rerun/shuffled",
          "branch-smoke": RUNS / "step6-branch/smoke-blind"}


def gather() -> dict[str, Any]:
    """Every animated run the story page shows, by name."""
    shift = (15, TAKASAKI, 20.0)
    return {
        "coast": coast(), "water": water(), "cityNames": {str(i): v[0] for i, v in ANCHORS.items()},
        "runs": {
            "ai-local": city_run(RUNS / "step4-rerun/local"),
            "rule": city_run(RUNS / "step3-land", costed=False),
            "ai-shuffled": city_run(RUNS / "step4-rerun/shuffled"),
            "planner": city_run(RUNS / "step5/default-planner-on"),
            "batch-kept": city_run(RUNS / "moving-batch/mixed-1", shift),
            "batch-lost": city_run(RUNS / "moving-batch/mixed-2", shift),
            "branch-relay": branch_run(RUNS / "branch-free/kernel-relay-f2", 2),
            "branch-smoke": branch_run(RUNS / "step6-branch/smoke-blind", 2),
        },
    }
