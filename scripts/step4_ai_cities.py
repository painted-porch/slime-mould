"""
Step 4: AI cities choosing tube thickness through a real Marcus board, on the land-only city links.

A private Marcus kernel per colony (own port and data directory, every provider key removed from its
environment), seeded with one card; the world and 33 city agents register on their own sessions. The colony is
played by :class:`slime_mould.ai_rounds.AIRounds`. Starting thicknesses are those of steps 2 and 3 (seed 2), and the
flows are the paper's typical setting (gamma 1.80, I0 2.00, Tokyo weighted 7).

Brains: ``scripted`` (free stand-in) or ``model`` (priced per call, a stop line per colony).
Views: ``local``, ``whole``, ``ablation``, ``voting``; with ``--shuffled`` the flows shown are permuted across tubes
(the shuffled-flow null); with ``--cut-round R`` the thickest living tube is cut at the start of round R.

``--smoke N``: no kernel; N real calls of each view on round 1, priced against the plan's estimates (M-0164).

Usage
-----
    .venv/bin/python scripts/step4_ai_cities.py STEP1_DIR OUT_DIR --view local --brain scripted \\
        --coast COAST.shp --checkout KERNEL --server-python PYTHON
    .venv/bin/python scripts/step4_ai_cities.py STEP1_DIR OUT_DIR --smoke 20 --model claude-haiku-5-5 \\
        --prices 0.10,0.50 --cap-usd 0.25 --coast COAST.shp
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from marcus_toolkit import seed, server
from marcus_toolkit.client import MarcusMCPClient

from slime_mould.ai_rounds import AIRounds, Colony, material_price, network_cost, tube_costs
from slime_mould.board import Link, LinkBoard, TubeReading
from slime_mould.cities import (
    GOALS,
    VIEWS,
    Budget,
    MixedCities,
    ModelCity,
    NoisyCity,
    ScriptedCity,
    city_prompt,
    provider_client,
)
from slime_mould.geo import KM_PER_DEGREE, Land, fit, plane
from slime_mould.memory_kernel import MemoryKernel
from slime_mould.mesh import land_links
from slime_mould.networks import Network, score
from slime_mould.tero import TeroNetwork, TeroParams

TOKYO, TOKYO_WEIGHT, GAMMA, FLOW, SEED = 15, 7.0, 1.80, 2.00, 2
TASK_TYPE = "foraging"
REGISTRATION: dict[str, dict[str, Any]] = {TASK_TYPE: {"evidence_schema": {"type": "object"},
                                                       "requires_source_tree": False}}
#: Plan estimates (M-0164): input and output tokens of one call, by view and model; the redesign (M-0173) adds the
#: cost paragraph and two numbers per tube, about 150 tokens, and the whole map about 900 more.
TOKENS = {"local": 1050, "whole": 3800, "ablation": 1050, "voting": 950}
OUTPUT = {"claude-haiku-5-5": 500, "claude-sonnet-5-5": 300}


def setup(step1: Path, coast: Path) -> tuple[np.ndarray, list[Link], dict[Link, float]]:
    """The cities, the land links, and each link's length in kilometres."""
    cities = np.array(json.loads((step1 / "networks.json").read_text())["cities"])
    geo = fit(cities)
    links = land_links(cities, Land.from_coastline(coast, geo, cities))
    where = plane(geo.lonlat(cities))
    lengths = {link: float(np.linalg.norm(where[link[0]] - where[link[1]]) * KM_PER_DEGREE) for link in links}
    return cities, links, lengths


def network(cities: np.ndarray, links: list[Link]) -> TeroNetwork:
    """The tube network at the run's settings, freshly seeded."""
    weights = [TOKYO_WEIGHT if i == TOKYO else 1.0 for i in range(len(cities))]
    return TeroNetwork(cities, np.array(links, dtype=np.int64), list(range(len(cities))), weights,
                       TeroParams(GAMMA, FLOW, 0.1), np.random.default_rng(SEED))


def final_scores(net: TeroNetwork, alive: np.ndarray, cities: np.ndarray, links: list[Link]) -> dict[str, Any]:
    """The surviving network's size and three scores (None when it leaves a city cut off)."""
    lengths = np.linalg.norm(cities[net.edges[:, 0]] - cities[net.edges[:, 1]], axis=1)
    kept = [(links[k][0], links[k][1], float(lengths[k])) for k in np.flatnonzero(alive)]
    n = Network(cities, tuple(range(len(cities))), tuple(kept))
    out: dict[str, Any] = {"links": len(kept), "connects_all_cities": n.connects_all_cities()}
    if out["connects_all_cities"]:
        s = score(n, cities)
        out.update({"TL_MST": round(s.tl_mst, 3), "MD_MST": round(s.md_mst, 3), "FT": round(s.ft, 3)})
    return out


def smoke(args: argparse.Namespace, cities: np.ndarray, links: list[Link], lengths: dict[Link, float]) -> int:
    """Real calls of each view on round 1, no kernel; price them against the plan."""
    prices = tuple(float(x) for x in args.prices.split(","))
    client = provider_client()
    for key in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(key)
    args.out.mkdir(parents=True, exist_ok=False)
    net = network(cities, links)
    _, flow, square = net.expected_all()
    length_km = np.array([lengths[link] for link in links])
    material, work = tube_costs(net.conductivity, length_km, square, material_price(square))
    tubes = {link: TubeReading(float(net.conductivity[k]), 0.0, float(flow[k]), material=float(material[k]),
                               work=float(work[k])) for k, link in enumerate(links)}
    budget = Budget(args.cap_usd)
    kinds: dict[str, Any] = {}
    records = []
    for view in VIEWS:
        brain = ModelCity(client, args.model, view, budget, (prices[0], prices[1]), args.max_tokens, args.thinking)
        for c in range(args.smoke):
            city = c % len(cities)
            own = sorted(link for link in tubes if city in link)
            brain.decide(city_prompt(view, city, 1, 30, tubes, lengths), view, city, own, tubes, lengths, 1)
        rows = brain.records
        records += [{**r, "view": view} for r in rows]
        usd = [r.get("usd", 0.0) for r in rows]
        estimate = (TOKENS[view] * prices[0] + OUTPUT.get(args.model, 500) * prices[1]) / 1e6
        mean = float(np.mean(usd)) if usd else 0.0
        kinds[view] = {"calls": len(rows), "with_problems": sum(not r.get("ok") for r in rows),
                       "mean_usd": round(mean, 6), "estimate_usd": round(estimate, 6),
                       "within_1_5x": mean <= 1.5 * estimate,
                       "mean_input_tokens": round(float(np.mean([r.get("input_tokens", 0) + r.get("cache_write_tokens", 0)
                                                                 + r.get("cache_read_tokens", 0) for r in rows])), 1),
                       "mean_output_tokens": round(float(np.mean([r.get("output_tokens", 0) for r in rows])), 1)}
    (args.out / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    out = {"model": args.model, "price_usd_per_mtok": list(prices), "bill": budget.summary(), "kinds": kinds}
    (args.out / "smoke.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def in_memory(args: argparse.Namespace, cities: np.ndarray, links: list[Link], lengths: dict[Link, float],
              decider: Any, colony: Colony) -> int:
    """Play a free colony on a board kept in memory, through the same round code, and write its results."""
    kernel = MemoryKernel()
    world = kernel.board("world", "world")
    boards = [kernel.board(f"city-{c:02d}", "city") for c in range(len(cities))]
    net = network(cities, links)
    rounds = AIRounds(net, world, boards, decider, colony, lengths, np.random.default_rng([SEED, 99]), workers=4)
    result = rounds.run()
    np.savez_compressed(args.out / "frames-ai-rounds.npz", frames=np.array(result.frames, dtype=np.float16),
                        t=np.arange(len(result.frames)))
    length_km = np.array([lengths[link] for link in links])
    noise = ({"scatter": args.scatter, "rescue": args.rescue, "kill": args.kill, "noise_seed": args.noise_seed}
             if args.brain == "noisy" else None)
    summary = {"brain": args.brain, "noise": noise, "mixed": args.mixed, "board": "memory", "view": args.view,
               "shuffled_flow": args.shuffled,
               "cut_round": args.cut_round, "goal": args.goal, "shift_round": args.shift_round,
               "material_price": rounds.price, "rounds_played": len(result.rounds), "stopped": result.stopped,
               "cost": network_cost(net, rounds.alive, length_km, rounds.price),
               "final": final_scores(net, rounds.alive, cities, links), "rounds": result.rounds}
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rounds"}, indent=1))
    return 0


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
    """Run one colony on a private kernel, or a smoke."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coast", type=Path, required=True)
    parser.add_argument("--view", choices=VIEWS, default="local")
    parser.add_argument("--shuffled", action="store_true")
    parser.add_argument("--cut-round", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--brain", choices=("scripted", "noisy", "model"), default="scripted",
                        help="noisy = the stand-in with the AI cities' measured habits (NoisyCity)")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--prices", default="0.10,0.50")
    parser.add_argument("--cap-usd", type=float, default=1.0)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking", choices=("default", "disabled"), default="default")
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--server-python")
    parser.add_argument("--goal", choices=GOALS, default="default")
    parser.add_argument("--shift-round", type=int, default=None, help="the round at whose start the food moves")
    parser.add_argument("--shift-to", type=int, default=28, help="the city the food moves to (28 is Takasaki)")
    parser.add_argument("--shift-weight", type=float, default=20.0,
                        help="the food weight that city takes; Tokyo drops to 1 (Tokyo's old weight was 7)")
    parser.add_argument("--mixed", type=float, default=None,
                        help="share of cities decided by the model; the rest by the stand-in")
    parser.add_argument("--scatter", type=float, default=0.27, help="noisy brain: spread of log(choice / stand-in)")
    parser.add_argument("--rescue", type=float, default=0.72, help="noisy brain: chance of keeping a dying tube")
    parser.add_argument("--kill", type=float, default=0.005, help="noisy brain: chance of killing a kept tube")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--memory", action="store_true",
                        help="play on a board kept in memory instead of a Marcus kernel (free baselines only)")
    args = parser.parse_args()
    cities, links, lengths = setup(args.step1, args.coast)
    if args.smoke:
        return smoke(args, cities, links, lengths)
    if not args.memory and (args.checkout is None or args.server_python is None):
        raise SystemExit("a colony needs --checkout and --server-python, or --memory")
    if args.memory and args.brain == "model":
        raise SystemExit("--memory is for free baselines; a model colony plays on a real kernel")
    prices = tuple(float(x) for x in args.prices.split(","))
    client = provider_client() if args.brain == "model" else None
    for key in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(key)
    args.out.mkdir(parents=True, exist_ok=False)
    budget = Budget(args.cap_usd) if args.brain == "model" else None
    decider: Any = (ModelCity(client, args.model, args.view, budget, (prices[0], prices[1]), args.max_tokens,
                              args.thinking, args.goal) if budget is not None else ScriptedCity())
    if args.brain == "noisy":
        decider = NoisyCity(args.scatter, args.rescue, args.kill, args.noise_seed)
    ai_cities: list[int] = []
    if args.mixed is not None:
        pick = np.random.default_rng([SEED, 7]).permutation(len(cities))
        ai_cities = sorted(int(c) for c in pick[: round(args.mixed * len(cities))])
        decider = MixedCities(decider, ScriptedCity(), set(ai_cities))
    shift_weights = None
    if args.shift_round is not None:
        shift_weights = [1.0] * len(cities)
        shift_weights[args.shift_to] = args.shift_weight
    colony = Colony(args.view, shuffled_flow=args.shuffled, cut_round=args.cut_round, rounds=args.rounds,
                    shift_round=args.shift_round, shift_weights=shift_weights)
    if args.memory:
        return in_memory(args, cities, links, lengths, decider, colony)
    port = server.free_port()
    data_dir, config = args.out / "data", args.out / "config_marcus.json"
    server.write_config(config, port=port, project_name="slime-mould-ai", sqlite_db_path=data_dir / "kanban.db")
    srv = server.ServerUnderTest(args.checkout, data_dir, config, port, args.out / "server.log",
                                 python=args.server_python)
    calls: list[dict[str, Any]] = []
    begun = time.time()
    progress = (args.out / "rounds.jsonl").open("w")
    try:
        srv.start(wait_seconds=120)
        admin = MarcusMCPClient(srv.url, timeout=300)
        if not admin.connect():
            raise SystemExit(f"could not connect: {admin.last_error}")
        seeded = seed.seed_project(
            admin, name="slime-mould-ai", description="A slime mould connecting 33 cities around Tokyo with tubes.",
            tasks=[{"name": "Connect the food sources", "description": "Grow tubes that carry the flow.",
                    "task_type": TASK_TYPE}],
            project_root=args.out / "project-root", task_type_registrations=REGISTRATION)

        def session(agent: str, role: str) -> LinkBoard:
            client_ = MarcusMCPClient(srv.url, timeout=300)
            if not client_.connect():
                raise SystemExit(f"{agent} could not connect: {client_.last_error}")

            def log(call: dict[str, Any]) -> None:
                calls.append({**call, "agent": agent})

            b = LinkBoard(client_, seeded.project_id, log=log)
            b.register(agent, role)
            return b

        world = session("world", "world")
        boards = [session(f"city-{c:02d}", "city") for c in range(len(cities))]
        net = network(cities, links)
        rounds = AIRounds(net, world, boards, decider, colony, lengths, np.random.default_rng([SEED, 99]))

        def keep(record: dict[str, Any]) -> None:
            progress.write(json.dumps(record) + "\n")
            progress.flush()
            spent = budget.summary()["spent_usd"] if budget else 0.0
            print(f"round {record['round']:2d}: living {record['living_before']} -> {record['living_after']}, "
                  f"changed {record['tubes_changed']}, disagreement {record['largest_disagreement']}, "
                  f"answers with problems {record['answers_with_problems']}, spent ${spent:.3f}"
                  + (f", cut {record['cut']}" if "cut" in record else ""), flush=True)

        result = rounds.run(keep)
        model_calls = srv.model_calls()
    finally:
        progress.close()
        srv.stop()
        stow_logs(args.checkout, args.out, since=begun)
        (args.out / "board-calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
        brain = decider.ai if isinstance(decider, MixedCities) else decider
        if isinstance(brain, ModelCity):
            (args.out / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in brain.records))
    np.savez_compressed(args.out / "frames-ai-rounds.npz", frames=np.array(result.frames, dtype=np.float16),
                        t=np.arange(len(result.frames)))
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    length_km = np.array([lengths[link] for link in links])
    summary = {"slime_mould": code, "brain": args.brain, "model": args.model if budget else None,
               "view": args.view, "shuffled_flow": args.shuffled, "cut_round": args.cut_round,
               "goal": args.goal, "shift_round": args.shift_round, "shift_to": args.shift_to,
               "shift_weight": args.shift_weight, "mixed_ai_cities": ai_cities,
               "cost": network_cost(net, rounds.alive, length_km, rounds.price),
               "material_price": rounds.price, "max_tokens": args.max_tokens, "thinking": args.thinking,
               "rounds_played": len(result.rounds), "stopped": result.stopped,
               "bill": budget.summary() if budget else None, "board_calls": len(calls),
               "failed_board_calls": sum(not c["ok"] for c in calls), "kernel_model_calls": model_calls,
               "wall_seconds": round(time.time() - begun, 1), "final": final_scores(net, rounds.alive, cities, links),
               "rounds": result.rounds}
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rounds"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
