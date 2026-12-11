"""
Build the replay page from step 1's networks and step 2's recorded runs.

The page shows four runs of the slime mould's rule frame by frame, the rail
network as an overlay, and the finished networks' scores beside the rail
network's and the real slime mould's. Each frame stores every tube's drawn
width as one byte: its radius, the fourth root of its conductivity over the run's last
frame's largest, as in the time lapses, so the surviving tubes are drawn full width.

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

from slime_mould.geo import ANCHORS, coastline, fit, plane
from slime_mould.networks import onto_cities

HERE = Path(__file__).resolve().parent
TOKYO = 15
RUNS = (
    ("mesh", 1.15, 0.20, "{dish}, rail-like setting", "steps"),
    ("mesh", 1.80, 2.00, "{dish}, typical setting", "steps"),
    ("city-links", 1.80, 2.00, "City-to-city links, small steps", "steps"),
    ("rounds", 1.80, 2.00, "City-to-city links, 30 rounds (what agents will do)", "rounds"),
)


def write_artifact(template: str, data: dict[str, Any], folder: Path) -> None:
    """
    Write the page as a Claude artifact: no skeleton tags (the host adds its own), the side gutter in the host's
    safe-area form, and the run data beside the page as ``data.json``, fetched when the page starts.
    """
    page = template.replace("__DATA__", 'await (await fetch("data.json")).json()')
    for tag in ("<!doctype html>\n", '<html lang="en">\n', "<head>\n", '<meta charset="utf-8">\n',
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n', "</head>\n", "<body>\n",
                "</body>\n", "</html>\n"):
        if tag not in page:
            raise SystemExit(f"the template no longer holds {tag!r}; update write_artifact")
        page = page.replace(tag, "", 1)
    page = page.replace('<link rel="icon" href="data:,">\n',
                        '<meta name="claude:viewport-fit-sides" content="cover">\n', 1)
    old = "main { max-width: 1120px; margin: 0 auto; padding: 24px 16px 40px; }"
    if old not in page:
        raise SystemExit("the template's main rule changed; update write_artifact")
    page = page.replace(old, "main { max-width: 1120px; margin: 0 auto; padding-block: 24px 40px; "
                             "padding-left: max(16px, env(safe-area-inset-left, 0px)); "
                             "padding-right: max(16px, env(safe-area-inset-right, 0px)); }")
    page = page.replace(":root {\n", ":root {\n  color-scheme: dark;\n", 1)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "page.html").write_text(page)
    (folder / "data.json").write_text(json.dumps(data, separators=(",", ":")))


def main() -> int:
    """Write the page."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("step2", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coast", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, default=None,
                        help="also write an artifact version here: the page without its skeleton tags, and data.json")
    parser.add_argument("--ai", type=Path, default=None,
                        help="a step 4 rerun folder; its local, shuffled and ablation colonies are added")
    args = parser.parse_args()
    nets = json.loads((args.step1 / "networks.json").read_text())
    checks = json.loads((args.step1 / "check.json").read_text())["panels"]
    loaded = json.loads((args.step2 / "results.json").read_text())
    rows = loaded["rows"]
    dish = "Land only" if loaded.get("dish") == "land only" else "Open dish"
    graphs = np.load(args.step2 / "graphs.npz")
    raw_cities = graphs["cities"]
    geo = fit(raw_cities)

    def project(points: np.ndarray) -> np.ndarray:
        return plane(geo.lonlat(points))

    cities = project(raw_cities)
    rail = nets["networks"]["D"]
    rail_points = project(onto_cities(np.array(rail["points"]), raw_cities))
    data: dict[str, Any] = {
        "cities": cities.round(5).tolist(), "tokyo": TOKYO,
        "graphs": {"mesh": {"points": project(graphs["mesh_points"]).round(5).tolist(),
                            "edges": graphs["mesh_edges"].tolist()},
                   "city-links": {"points": cities.round(5).tolist(), "edges": graphs["city_edges"].tolist()}},
        "coast": [piece.round(4).tolist() for piece in (plane(p) for p in coastline(args.coast))],
        "names": {str(i): ANCHORS[i][0] for i in (15, 0, 16, 7, 28, 24, 3, 12)},
        "water": [[name, *plane(np.array([[lon, lat]]))[0].round(5).tolist()]
                  for name, lon, lat in (("Tokyo Bay", 139.83, 35.47), ("Sagami Bay", 139.33, 35.16),
                                         ("Pacific Ocean", 140.55, 35.02))],
        "rail": {"points": rail_points.round(5).tolist(),
                 "links": [[int(i), int(j)] for i, j, _ in rail["links"]]},
        "runs": [], "scores": []}
    data["scores"].append({"name": "Tokyo rail network", "TL": checks["D"]["TL_MST"], "MD": checks["D"]["MD_MST"],
                           "FT": checks["D"]["FT"]})
    data["scores"].append({"name": "A real slime mould (one dish)", "TL": checks["C"]["TL_MST"],
                           "MD": checks["C"]["MD_MST"], "FT": checks["C"]["FT"]})
    for index, (kind, gamma, flow, pattern, part) in enumerate(RUNS):
        name = pattern.format(dish=dish)
        frames_file = args.step2 / f"frames-{kind}-g{gamma:.2f}-i{flow:.2f}.npz"
        loaded = np.load(frames_file)
        frames = loaded["frames"].astype(np.float64)
        full = float(frames[-1].max())
        widths = np.rint(255 * (np.clip(frames, 0, full) / full) ** 0.25).astype(np.uint8)
        graph = "mesh" if kind == "mesh" else "city-links"
        data["runs"].append({"name": name, "short": f"gamma {gamma:.2f}, I0 {flow:.2f}", "graph": graph,
                             "rounds": part == "rounds", "t": [round(float(t), 1) for t in loaded["t"]],
                             "frames": base64.b64encode(widths.tobytes()).decode()})
        row = next(r for r in rows if r["part"] == part and r["graph"] == graph and r["gamma"] == gamma
                   and r["I0"] == flow)
        if row.get("connects_all_cities"):
            data["scores"].append({"name": name, "TL": row["TL_MST"], "MD": row["MD_MST"], "FT": row["FT"],
                                   "run": index})
    if args.ai is not None:
        for colony, name in (("local", "AI cities, true flows"), ("shuffled", "AI cities, scrambled flows (control)"),
                             ("ablation", "AI cities, never told it is a slime mould (control)")):
            loaded_frames = np.load(args.ai / colony / "frames-ai-rounds.npz")
            frames = loaded_frames["frames"].astype(np.float64)
            full = float(frames[-1].max()) or 1.0
            widths = np.rint(255 * (np.clip(frames, 0, full) / full) ** 0.25).astype(np.uint8)
            index = len(data["runs"])
            if colony == "local":
                data["first"] = index
            data["runs"].append({"name": name, "short": "33 Haiku agents, 30 rounds", "graph": "city-links",
                                 "rounds": True, "t": [int(t) for t in loaded_frames["t"]],
                                 "frames": base64.b64encode(widths.tobytes()).decode()})
            final = json.loads((args.ai / colony / "results.json").read_text())["final"]
            if final.get("connects_all_cities"):
                data["scores"].append({"name": name, "TL": final["TL_MST"], "MD": final["MD_MST"], "FT": final["FT"],
                                       "run": index})
            else:
                data["scores"].append({"name": name + ": a city cut off", "TL": None, "MD": None, "FT": None,
                                       "run": index})
    template = (HERE / "replay_template.html").read_text()
    page = template.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    if args.artifact is not None:
        write_artifact(template, data, args.artifact)
    print(f"{args.out}: {len(page) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
