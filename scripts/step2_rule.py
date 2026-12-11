"""
Step 2: the slime mould's rule on the 33 cities, against the paper's own simulations, and in large rounds.

Three parts, all free:

1. The 17 distinct settings of the paper's Figs. S1 and S2 (gamma 1.80 with
   I0 from 0.20 to 3.00; I0 0.20 with gamma from 0.70 to 1.80; S1A and S2I
   share gamma 1.80 and I0 0.20, printed as 1.05, 0.00, 0.97 and 1.01, 0.00,
   1.01, and the first is used here), and the paper's typical setting of its
   Fig. 4 (gamma 1.80, I0 2.00), each run for 30,000
   steps (t = 3,000 at dt = 0.1) on two starting networks: a fine random mesh
   over the cities' convex hull (600 extra points), as the paper used, and the
   88 links between neighbouring cities (their Delaunay triangulation), which
   the agents will use. Each final network is scored and set beside the
   scores the paper printed under its own simulated network.
2. The rounds test: on the city links, 30 rounds in which every tube moves
   toward its exact expected response over all source-sink pairs, against
   30,000 small steps, at every setting.
3. Frames for the time lapses: 300 frames, spaced evenly in log time, of two mesh runs (the paper's
   typical setting, gamma 1.80 and I0 2.00, and the rail-like one, gamma 1.15
   and I0 0.20), the same for the two on the city links, and every round of
   the rounds runs.

Tokyo (city 15, the most connected stop on the rail map, at the region's
centre) counts as seven food sources, as in the paper; one seed throughout.

With ``--coast``, the dish is cut to the land, as the paper's arena was: the
mesh's points fall only on land, and tubes (mesh or city-to-city) that cross
water are left out.

Usage
-----
    .venv/bin/python scripts/step2_rule.py STEP1_DIR OUT_DIR [--coast COAST.shp]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from slime_mould.geo import Land, fit
from slime_mould.mesh import land_links, random_mesh
from slime_mould.networks import delaunay_pairs, score
from slime_mould.tero import TeroNetwork, TeroParams

TOKYO = 15
TOKYO_WEIGHT = 7.0
#: (gamma, I0) -> the paper's printed (TL_MST, FT, MD_MST); None where it printed dashes.
PAPER: dict[tuple[float, float], tuple[float, float, float] | None] = {
    (1.80, 0.20): (1.05, 0.00, 0.97), (1.80, 0.40): (1.00, 0.00, 1.00), (1.80, 0.60): (1.04, 0.21, 0.99),
    (1.80, 0.80): (1.11, 0.38, 0.99), (1.80, 1.00): (1.12, 0.39, 0.96), (1.80, 1.20): (1.11, 0.38, 0.95),
    (1.80, 1.40): (1.22, 0.63, 0.96), (1.80, 2.20): (1.39, 0.92, 0.87), (1.80, 3.00): (1.56, 0.97, 0.85),
    (0.70, 0.20): None, (1.15, 0.20): (1.68, 0.96, 0.83), (1.25, 0.20): (1.45, 0.92, 0.86),
    (1.35, 0.20): (1.32, 0.89, 0.90), (1.45, 0.20): (1.23, 0.75, 0.95), (1.55, 0.20): (1.16, 0.57, 0.96),
    (1.65, 0.20): (1.05, 0.19, 1.00), (1.75, 0.20): (1.04, 0.18, 0.98),
    # The paper's typical setting (its Fig. 4); no scores printed beside it, only, in the text, a
    # benefit-to-cost ratio FT / TL_MST of about 0.7 at a transport efficiency of 0.85.
    (1.80, 2.00): None}
SHOWCASE = ((1.80, 2.00), (1.15, 0.20))
STEPS = 30_000
#: Steps at which a time-lapse frame is taken: 300 frames spaced evenly in log time, so the early thinning,
#: where nearly all the change happens, gets most of them.
FRAME_STEPS = sorted({int(x) for x in np.rint(np.geomspace(10, STEPS, 300))})
#: The time lapse shows each tube's conductivity averaged over about this many recent steps: short enough to
#: follow the thinning, long enough that a tube to an outlying city does not flicker between its uses.
FRAME_MEMORY = 100
ROUNDS = 30
ROUND_DT = 20.0
THRESHOLD = 1e-3
MESH_POINTS = 600


def scores_of(net: TeroNetwork, cities: np.ndarray) -> dict[str, Any]:
    """Return the surviving network's size and scores, or why it cannot be scored."""
    network = net.network(THRESHOLD, len(cities))
    row: dict[str, Any] = {"links": len(network.links), "junctions": len(network.points) - len(cities),
                           "connects_all_cities": network.connects_all_cities()}
    if row["connects_all_cities"]:
        s = score(network, cities)
        row.update({"TL_MST": round(s.tl_mst, 3), "MD_MST": round(s.md_mst, 3), "FT": round(s.ft, 3)})
    row["kept"] = sorted([int(a), int(b)] for (a, b), d in zip(net.edges, net.average, strict=True) if d > THRESHOLD)
    return row


def main() -> int:
    """Run the three parts and write the results and the frames."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coast", type=Path, default=None,
                        help="cut the dish to the land by this coastline (Natural Earth ne_10m_coastline.shp)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cities = np.array(json.loads((args.step1 / "networks.json").read_text())["cities"])
    weights = [TOKYO_WEIGHT if i == TOKYO else 1.0 for i in range(len(cities))]
    land = Land.from_coastline(args.coast, fit(cities), cities) if args.coast is not None else None
    mesh_points, mesh_edges = random_mesh(cities, MESH_POINTS, np.random.default_rng(1), land)
    city_edges = np.array(delaunay_pairs(cities) if land is None else land_links(cities, land), dtype=np.int64)
    graphs = {"mesh": (mesh_points, mesh_edges), "city-links": (cities, city_edges)}
    np.savez_compressed(args.out / "graphs.npz", mesh_points=mesh_points, mesh_edges=mesh_edges, cities=cities,
                        city_edges=city_edges)
    rows: list[dict[str, Any]] = []
    for (gamma, flow), paper in PAPER.items():
        for graph, (points, edges) in graphs.items():
            begun = time.time()
            net = TeroNetwork(points, edges, list(range(len(cities))), weights, TeroParams(gamma, flow, 0.1),
                              np.random.default_rng(2))
            showcase = (gamma, flow) in SHOWCASE
            frames, times = [], []
            shown = net.conductivity.copy()
            wanted = set(FRAME_STEPS)
            for k in range(1, STEPS + 1):
                net.step()
                if showcase:
                    shown += (net.conductivity - shown) / FRAME_MEMORY
                    if k in wanted:
                        frames.append(shown.astype(np.float16))
                        times.append(round(net.t, 1))
            if showcase:
                np.savez_compressed(args.out / f"frames-{graph}-g{gamma:.2f}-i{flow:.2f}.npz",
                                    frames=np.array(frames), t=np.array(times))
            row = {"part": "steps", "graph": graph, "gamma": gamma, "I0": flow, "steps": STEPS, "dt": 0.1,
                   **scores_of(net, cities),
                   "paper": None if paper is None else dict(zip(("TL_MST", "FT", "MD_MST"), paper, strict=True)),
                   "seconds": round(time.time() - begun, 1)}
            rows.append(row)
            print(f"{graph:10s} gamma {gamma:.2f} I0 {flow:.2f}: links {row['links']:4d} "
                  f"TL {row.get('TL_MST')} MD {row.get('MD_MST')} FT {row.get('FT')} paper {paper} "
                  f"({row['seconds']} s)", flush=True)
        net = TeroNetwork(cities, city_edges, list(range(len(cities))), weights, TeroParams(gamma, flow, 0.1),
                          np.random.default_rng(2))
        round_frames = [net.average.astype(np.float16)]
        for _ in range(ROUNDS):
            net.round(ROUND_DT)
            round_frames.append(net.average.astype(np.float16))
        if (gamma, flow) in SHOWCASE:
            np.savez_compressed(args.out / f"frames-rounds-g{gamma:.2f}-i{flow:.2f}.npz", frames=np.array(round_frames),
                                t=np.arange(ROUNDS + 1))
        steps_row = next(r for r in rows if r["graph"] == "city-links" and r["gamma"] == gamma and r["I0"] == flow)
        row = {"part": "rounds", "graph": "city-links", "gamma": gamma, "I0": flow, "rounds": ROUNDS,
               "round_dt": ROUND_DT, **scores_of(net, cities)}
        row["shared_links_with_steps"] = len({tuple(k) for k in row["kept"]} & {tuple(k) for k in steps_row["kept"]})
        row["links_in_either"] = len({tuple(k) for k in row["kept"]} | {tuple(k) for k in steps_row["kept"]})
        rows.append(row)
        print(f"rounds     gamma {gamma:.2f} I0 {flow:.2f}: links {row['links']:4d} TL {row.get('TL_MST')} "
              f"MD {row.get('MD_MST')} FT {row.get('FT')}; shared with steps {row['shared_links_with_steps']} "
              f"of {row['links_in_either']}", flush=True)
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    (args.out / "results.json").write_text(json.dumps(
        {"slime_mould": code, "dish": "open" if land is None else "land only", "tokyo": TOKYO, "tokyo_weight": TOKYO_WEIGHT, "mesh_points": MESH_POINTS,
         "threshold": THRESHOLD, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
