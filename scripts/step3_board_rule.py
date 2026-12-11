"""
Step 3: the slime mould's rule in 30 rounds through a real Marcus board (free; no AI).

A private Marcus kernel is started for this run alone (its own port and data
directory, every provider key removed), seeded with one card, and the world
and all 33 city agents register with it on their own sessions. The network is
the 88 tubes between neighbouring cities at the paper's typical setting
(gamma 1.80, I0 2.00), Tokyo weighted 7, rounds of step size 20, one seed:
exactly the rounds of step 2. With ``--coast``, only the tubes that stay on
land are kept, as in step 2's land-only dish.

What it checks: after every round the conductivities equal those of the same
round played in memory, bit for bit; the two cities of every tube agree; the
kernel made no model calls. What it measures: board calls, marks on the
board, and how read times grow as the board fills.

Usage
-----
    .venv/bin/python scripts/step3_board_rule.py STEP1_DIR OUT_DIR \\
        --checkout ~/dev/marcus-worktrees/honeybee-kernel-pin \\
        --server-python ~/opt/anaconda3/envs/pm-agent/bin/python3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from marcus_toolkit import seed, server
from marcus_toolkit.client import MarcusMCPClient

from slime_mould.board import LinkBoard
from slime_mould.board_rounds import BoardRounds, RuleBrain, in_memory_rounds
from slime_mould.geo import Land, fit
from slime_mould.mesh import land_links
from slime_mould.networks import delaunay_pairs, score
from slime_mould.tero import TeroNetwork, TeroParams

TOKYO, TOKYO_WEIGHT = 15, 7.0
GAMMA, FLOW, ROUNDS, ROUND_DT, SEED, THRESHOLD = 1.80, 2.00, 30, 20.0, 2, 1e-3
TASK_TYPE = "foraging"
REGISTRATION: dict[str, dict[str, Any]] = {TASK_TYPE: {"evidence_schema": {"type": "object"},
                                                       "requires_source_tree": False}}


def network(cities: np.ndarray, land: Land | None = None) -> TeroNetwork:
    """The city-to-city tube network at the run's settings, freshly seeded; only tubes on land if ``land``."""
    weights = [TOKYO_WEIGHT if i == TOKYO else 1.0 for i in range(len(cities))]
    pairs = delaunay_pairs(cities) if land is None else land_links(cities, land)
    return TeroNetwork(cities, np.array(pairs, dtype=np.int64), list(range(len(cities))), weights,
                       TeroParams(GAMMA, FLOW, 0.1), np.random.default_rng(SEED))


def stow_logs(checkout: Path, run_dir: Path, since: float) -> None:
    """Move every log file the kernel wrote into its checkout since a time into the run's folder."""
    source = checkout / "logs"
    if not source.is_dir():
        return
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.stat().st_mtime >= since:
            target = run_dir / "kernel-logs" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), target)


def main() -> int:
    """Run the rounds on a private kernel and compare them with the rounds in memory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--server-python", required=True)
    parser.add_argument("--coast", type=Path, default=None,
                        help="keep only tubes on land, by this coastline (Natural Earth ne_10m_coastline.shp)")
    args = parser.parse_args()
    for key in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(key)
    args.out.mkdir(parents=True, exist_ok=False)
    cities = np.array(json.loads((args.step1 / "networks.json").read_text())["cities"])
    land = Land.from_coastline(args.coast, fit(cities), cities) if args.coast is not None else None
    expected = in_memory_rounds(network(cities, land), ROUNDS, ROUND_DT)
    port = server.free_port()
    data_dir = args.out / "data"
    config = args.out / "config_marcus.json"
    server.write_config(config, port=port, project_name="slime-mould-rule", sqlite_db_path=data_dir / "kanban.db")
    srv = server.ServerUnderTest(args.checkout, data_dir, config, port, args.out / "server.log",
                                 python=args.server_python)
    calls: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    frames = [network(cities, land).conductivity.copy()]
    begun = time.time()
    try:
        srv.start(wait_seconds=120)
        admin = MarcusMCPClient(srv.url, timeout=300)
        if not admin.connect():
            raise SystemExit(f"could not connect: {admin.last_error}")
        seeded = seed.seed_project(
            admin, name="slime-mould-rule",
            description="A slime mould connecting 33 cities around Tokyo with tubes.",
            tasks=[{"name": "Connect the food sources", "description": "Grow tubes that carry the flow.",
                    "task_type": TASK_TYPE}],
            project_root=args.out / "project-root", task_type_registrations=REGISTRATION)

        def session(agent: str, role: str) -> LinkBoard:
            client = MarcusMCPClient(srv.url, timeout=300)
            if not client.connect():
                raise SystemExit(f"{agent} could not connect: {client.last_error}")
            def log(call: dict[str, Any]) -> None:
                calls.append({**call, "agent": agent})

            b = LinkBoard(client, seeded.project_id, log=log)
            b.register(agent, role)
            return b

        world = session("world", "world")
        city_boards = [session(f"city-{c:02d}", "city") for c in range(len(cities))]
        rounds = BoardRounds(network(cities, land), world, city_boards, RuleBrain(ROUND_DT))
        try:
            for r in range(1, ROUNDS + 1):
                first = len(calls)
                started = time.perf_counter()
                record = rounds.play_round(r)
                mine = calls[first:]
                reads = [c["ms"] for c in mine if c["tool"] == "query_project_history"]
                record.update({"identical_to_memory": rounds.net.conductivity.tolist() == expected[r - 1].tolist(),
                               "calls": len(mine), "failed_calls": sum(not c["ok"] for c in mine),
                               "read_ms_median": round(statistics.median(reads), 1), "read_ms_max": max(reads),
                               "seconds": round(time.perf_counter() - started, 2)})
                rows.append(record)
                frames.append(rounds.net.conductivity.copy())
                print(f"round {r:2d}: identical {record['identical_to_memory']}, calls {record['calls']}, "
                      f"read median {record['read_ms_median']} ms (max {record['read_ms_max']}), "
                      f"{record['seconds']} s", flush=True)
        finally:
            rounds.close()
        model_calls = srv.model_calls()
        final = rounds.net
    finally:
        srv.stop()
        stow_logs(args.checkout, args.out, since=begun)
        (args.out / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
    np.savez_compressed(args.out / "frames-board-rounds.npz", frames=np.array(frames, dtype=np.float16),
                        t=np.arange(ROUNDS + 1))
    network_out = final.network(THRESHOLD, len(cities))
    s = score(network_out, cities) if network_out.connects_all_cities() else None
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    kernel = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                            cwd=args.checkout).stdout.strip()
    summary = {"slime_mould": code, "kernel": kernel, "dish": "open" if land is None else "land only",
               "tubes": len(rounds.links), "gamma": GAMMA, "I0": FLOW, "rounds": ROUNDS,
               "round_dt": ROUND_DT, "seed": SEED, "agents": len(cities) + 1,
               "identical_rounds": sum(r["identical_to_memory"] for r in rows),
               "largest_disagreement": max(r["largest_disagreement"] for r in rows),
               "board_calls": len(calls), "failed_calls": sum(not c["ok"] for c in calls),
               "marks_posted": sum(r["world_marks"] + r["city_marks"] for r in rows),
               "model_calls_in_server_log": model_calls, "wall_seconds": round(time.time() - begun, 1),
               "final_links": len(network_out.links),
               "final_scores": None if s is None else {"TL_MST": round(s.tl_mst, 3), "MD_MST": round(s.md_mst, 3),
                                                       "FT": round(s.ft, 3)},
               "rows": rows}
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
