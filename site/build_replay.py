"""
Build the replay page from step 1's networks and step 2's recorded runs.

The page shows four runs of the slime mould's rule frame by frame, the rail
network as an overlay, and the finished networks' scores beside the rail
network's and the real slime mould's. Each frame stores every tube's drawn
width as one byte: the square root of its conductivity over the run's first
frame's largest, as in the time lapses.

Usage
-----
    .venv/bin/python site/build_replay.py STEP1_DIR STEP2_DIR OUT.html
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
TOKYO = 15
RUNS = (
    ("mesh", 1.15, 0.20, "Open dish, rail-like setting", "steps"),
    ("mesh", 1.80, 2.00, "Open dish, typical setting", "steps"),
    ("city-links", 1.80, 2.00, "City-to-city links, small steps", "steps"),
    ("rounds", 1.80, 2.00, "City-to-city links, 30 rounds (what agents will do)", "rounds"),
)


def fit_onto(own: np.ndarray, cities: np.ndarray) -> tuple[float, float, float]:
    """Return the shift and scale that best map a panel's own city positions onto the canonical ones."""
    a = np.column_stack([own.reshape(-1), np.tile([1.0, 0.0], len(own)), np.tile([0.0, 1.0], len(own))])
    (s, dx, dy), *_ = np.linalg.lstsq(a, cities.reshape(-1), rcond=None)
    return float(s), float(dx), float(dy)


def main() -> int:
    """Write the page."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("step2", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    nets = json.loads((args.step1 / "networks.json").read_text())
    checks = json.loads((args.step1 / "check.json").read_text())["panels"]
    rows = json.loads((args.step2 / "results.json").read_text())["rows"]
    graphs = np.load(args.step2 / "graphs.npz")
    cities = graphs["cities"]
    rail = nets["networks"]["D"]
    rail_points = np.array(rail["points"])
    s, dx, dy = fit_onto(rail_points[: len(cities)], cities)
    data: dict[str, Any] = {
        "cities": cities.round(3).tolist(), "tokyo": TOKYO,
        "graphs": {"mesh": {"points": graphs["mesh_points"].round(3).tolist(), "edges": graphs["mesh_edges"].tolist()},
                   "city-links": {"points": cities.round(3).tolist(), "edges": graphs["city_edges"].tolist()}},
        "rail": {"points": (rail_points * s + [dx, dy]).round(3).tolist(),
                 "links": [[int(i), int(j)] for i, j, _ in rail["links"]]},
        "runs": [], "scores": []}
    data["scores"].append({"name": "Tokyo rail network", "TL": checks["D"]["TL_MST"], "MD": checks["D"]["MD_MST"],
                           "FT": checks["D"]["FT"]})
    data["scores"].append({"name": "A real slime mould (one dish)", "TL": checks["C"]["TL_MST"],
                           "MD": checks["C"]["MD_MST"], "FT": checks["C"]["FT"]})
    for index, (kind, gamma, flow, name, part) in enumerate(RUNS):
        frames_file = args.step2 / f"frames-{kind}-g{gamma:.2f}-i{flow:.2f}.npz"
        loaded = np.load(frames_file)
        frames = loaded["frames"].astype(np.float64)
        full = float(frames[0].max())
        widths = np.rint(255 * np.sqrt(np.clip(frames, 0, full) / full)).astype(np.uint8)
        graph = "mesh" if kind == "mesh" else "city-links"
        data["runs"].append({"name": f"{name} (gamma {gamma:.2f}, I0 {flow:.2f})", "short": name, "graph": graph,
                             "rounds": part == "rounds", "t": [round(float(t), 1) for t in loaded["t"]],
                             "frames": base64.b64encode(widths.tobytes()).decode()})
        row = next(r for r in rows if r["part"] == part and r["graph"] == graph and r["gamma"] == gamma
                   and r["I0"] == flow)
        if row.get("connects_all_cities"):
            data["scores"].append({"name": name, "TL": row["TL_MST"], "MD": row["MD_MST"], "FT": row["FT"],
                                   "run": index})
    page = (HERE / "replay_template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"{args.out}: {len(page) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
