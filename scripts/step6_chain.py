"""
Step 6 (M-0228): the chain task. New food north of city 23 that only a chain of four new tubes can reach.

The 33 old cities follow the stand-in rule. The four new places (33, 34, 35 empty, 36 the new food) are decided
by the brain under test, and see the route through one of three views (``blind``, ``own``, ``next``; see
:mod:`slime_mould.chain`). Flow is worked out only between food sources that built tubes join.

Brains: ``scripted`` (the rule, so the route is never built), ``gambler`` (independent builders: the chance
baseline), ``model`` (priced per call, a stop line per colony). ``--force-route T`` starts the route built at
thickness T, to check that a complete route is worth keeping under the rule.

Usage
-----
    .venv/bin/python scripts/step6_chain.py STEP1_DIR OUT_DIR --coast COAST.shp --memory --brain scripted
    .venv/bin/python scripts/step6_chain.py STEP1_DIR OUT_DIR --coast COAST.shp --memory --brain gambler \\
        --chance 0.3 --level 2 --gamble-seed 4
    .venv/bin/python scripts/step6_chain.py STEP1_DIR OUT_DIR --coast COAST.shp --brain model --view next \\
        --checkout KERNEL --server-python PYTHON --model claude-haiku-5-5 --prices 0.10,0.50 --cap-usd 0.30
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import step4_ai_cities as s
from marcus_toolkit import seed, server
from marcus_toolkit.client import MarcusMCPClient
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from slime_mould.ai_rounds import AIRounds, Colony, network_cost
from slime_mould.board import Link, LinkBoard, TubeReading
from slime_mould.chain import FOOD, PLACES, ROUTE, VIEWS, ChainView, GamblerCity, extend, route_state
from slime_mould.cities import Budget, MixedCities, ModelCity, ScriptedCity, provider_client
from slime_mould.memory_kernel import MemoryKernel
from slime_mould.tero import TeroNetwork, TeroParams

OLD = 33


def world(step1: Path, coast: Path) -> tuple[np.ndarray, list[Link], dict[Link, float]]:
    """Every place's position, every link (the 75 land links then the route) and each link's length in km."""
    cities, links, lengths = s.setup(step1, coast)
    return extend(cities, links, lengths)


def chain_network(points: np.ndarray, links: list[Link], food_weight: float) -> TeroNetwork:
    """The network: old tubes as in earlier tasks (seed 2), the route unbuilt, Tokyo weight 7."""
    food = [*range(OLD), FOOD]
    weights = [s.TOKYO_WEIGHT if i == s.TOKYO else 1.0 for i in range(OLD)] + [food_weight]
    net = TeroNetwork(points, np.array(links, dtype=np.int64), food, weights, TeroParams(s.GAMMA, s.FLOW, 0.1),
                      np.random.default_rng(s.SEED))
    net.conductivity[len(links) - len(ROUTE):] = 0.0
    net.average = net.conductivity.copy()
    net.connected_only = True
    return net


def force_route(net: TeroNetwork, links: list[Link], force: float) -> None:
    """Start the route built at thickness ``force`` (after the material price is set from the unbuilt route)."""
    net.conductivity[len(links) - len(ROUTE):] = force / 10.0
    net.average = net.conductivity.copy()


def joined(points: np.ndarray, links: list[Link], built: np.ndarray) -> dict[str, bool]:
    """Whether the old cities are all joined, and whether the new food is joined to them, by built tubes."""
    n = len(points)
    edges = np.array(links)[built]
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return {"old_cities_joined": bool(len(set(label[:OLD])) == 1), "food_joined": bool(label[FOOD] == label[0])}


def brain(args: argparse.Namespace, budget: Budget | None) -> Any:
    """The decider for the new places, the rule for the rest."""
    if args.brain == "model":
        if budget is None:
            raise ValueError("a model brain needs a stop line")
        client = provider_client()
        for key in [k for k in os.environ if k.endswith("_API_KEY")]:
            os.environ.pop(key)
        prices = tuple(float(x) for x in args.prices.split(","))
        ai: Any = ModelCity(client, args.model, "local", budget, (prices[0], prices[1]), args.max_tokens,
                            args.thinking, "chain")
    elif args.brain == "gambler":
        ai = GamblerCity(args.chance, args.level, args.gamble_seed)
    else:
        ai = ScriptedCity()
    return MixedCities(ai, ScriptedCity(), set(PLACES))


def play(args: argparse.Namespace, points: np.ndarray, links: list[Link], lengths: dict[Link, float],
         decider: Any, world_board: LinkBoard, boards: list[LinkBoard],
         on_round: Any = None) -> tuple[AIRounds, Any, list[dict[str, Any]]]:
    """Play the colony and return the rounds, the result, and the route's state after each round."""
    net = chain_network(points, links, args.food_weight)
    colony = Colony("local", rounds=args.rounds, still_rounds=args.rounds + 1, regrow=frozenset(ROUTE))
    view = ChainView(args.view, price=1.0)
    reads: list[dict[Link, TubeReading]] = []

    def remember(round_: int, tubes: dict[Link, TubeReading]) -> None:
        view.remember(tubes)
        reads.append({link: tubes[link] for link in ROUTE if link in tubes})

    rounds = AIRounds(net, world_board, boards, decider, colony, lengths, np.random.default_rng([s.SEED, 99]),
                      workers=8, prompter=view.prompt, on_read=remember)
    view.price = rounds.price
    if args.force_route:
        force_route(net, links, args.force_route)
    states: list[dict[str, Any]] = []

    def each(record: dict[str, Any]) -> None:
        state = route_state(net.conductivity, links)
        state["round"] = record["round"]
        r = reads[-1] if reads else {}
        state["choices"] = {f"{a}-{b}": {str(c): round(10 * v, 3) for c, v in r[(a, b)].cities.items()}
                            for a, b in ROUTE if (a, b) in r}
        states.append(state)
        if on_round is not None:
            on_round(record, state)

    result = rounds.run(each)
    return rounds, result, states


def summarise(args: argparse.Namespace, rounds: AIRounds, result: Any, states: list[dict[str, Any]],
              points: np.ndarray, links: list[Link], lengths: dict[Link, float]) -> dict[str, Any]:
    """The run's record: route state each round, when it was first complete, whether the food is joined at the end."""
    built = rounds.alive & (rounds.net.conductivity > 0)
    first = next((x["round"] for x in states if x["complete"]), None)
    length_km = np.array([lengths[link] for link in links])
    return {"task": "chain", "brain": args.brain, "view": args.view, "food_weight": args.food_weight,
            "force_route": args.force_route, "chance": args.chance if args.brain == "gambler" else None,
            "level": args.level if args.brain == "gambler" else None,
            "gamble_seed": args.gamble_seed if args.brain == "gambler" else None,
            "rounds_played": len(result.rounds), "stopped": result.stopped, "material_price": rounds.price,
            "first_complete_round": first, "complete_at_end": bool(states[-1]["complete"]) if states else False,
            "rounds_complete": sum(x["complete"] for x in states),
            **joined(points, links, built), "tubes_built": int(built.sum()),
            "cost": network_cost(rounds.net, built, length_km, rounds.price), "route": states,
            "rounds": result.rounds}


def save(out: Path, result: Any, summary: dict[str, Any]) -> None:
    """Write the frames and the record."""
    np.savez_compressed(out / "frames-ai-rounds.npz", frames=np.array(result.frames, dtype=np.float16),
                        t=np.arange(len(result.frames)))
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("route", "rounds")}, indent=1))


def main() -> int:
    """Run one chain colony on a board in memory (free brains) or on a private Marcus kernel."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coast", type=Path, required=True)
    parser.add_argument("--view", choices=VIEWS, default="own")
    parser.add_argument("--brain", choices=("scripted", "gambler", "model"), default="scripted")
    parser.add_argument("--food-weight", type=float, default=1.0,
                        help="the new food's weight; 1, the least that keeps a complete route under the rule (M-0228)")
    parser.add_argument("--force-route", type=float, default=0.0, help="start the route built at this thickness")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--chance", type=float, default=0.3)
    parser.add_argument("--level", type=float, default=2.0)
    parser.add_argument("--gamble-seed", type=int, default=0)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--prices", default="0.10,0.50")
    parser.add_argument("--cap-usd", type=float, default=0.30)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking", choices=("default", "disabled"), default="default")
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--server-python")
    parser.add_argument("--memory", action="store_true", help="a board in memory (free brains only)")
    args = parser.parse_args()
    if args.memory and args.brain == "model":
        raise SystemExit("--memory is for free brains; a model colony plays on a real kernel")
    if not args.memory and (args.checkout is None or args.server_python is None):
        raise SystemExit("a kernel colony needs --checkout and --server-python")
    points, links, lengths = world(args.step1, args.coast)
    budget = Budget(args.cap_usd) if args.brain == "model" else None
    decider = brain(args, budget)
    args.out.mkdir(parents=True, exist_ok=False)
    n = len(points)
    if args.memory:
        kernel = MemoryKernel()
        rounds, result, states = play(args, points, links, lengths, decider, kernel.board("world", "world"),
                                      [kernel.board(f"city-{c:02d}", "city") for c in range(n)])
        save(args.out, result, summarise(args, rounds, result, states, points, links, lengths))
        return 0
    port = server.free_port()
    data_dir, config = args.out / "data", args.out / "config_marcus.json"
    server.write_config(config, port=port, project_name="slime-mould-chain", sqlite_db_path=data_dir / "kanban.db")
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
            admin, name="slime-mould-chain", description="A slime mould reaching new food through a chain of tubes.",
            tasks=[{"name": "Connect the food sources", "description": "Grow tubes that carry the flow.",
                    "task_type": s.TASK_TYPE}],
            project_root=args.out / "project-root", task_type_registrations=s.REGISTRATION)

        def session(agent: str, role: str) -> LinkBoard:
            client_ = MarcusMCPClient(srv.url, timeout=300)
            if not client_.connect():
                raise SystemExit(f"{agent} could not connect: {client_.last_error}")

            def log(call: dict[str, Any]) -> None:
                calls.append({**call, "agent": agent})

            b = LinkBoard(client_, seeded.project_id, log=log)
            b.register(agent, role)
            return b

        def keep(record: dict[str, Any], state: dict[str, Any]) -> None:
            progress.write(json.dumps({**record, "route": state}) + "\n")
            progress.flush()
            spent = budget.summary()["spent_usd"] if budget else 0.0
            print(f"round {record['round']:2d}: route built {state['built']}, complete {state['complete']}, "
                  f"spent ${spent:.3f}", flush=True)

        rounds, result, states = play(args, points, links, lengths, decider, session("world", "world"),
                                      [session(f"city-{c:02d}", "city") for c in range(n)], keep)
        model_calls = srv.model_calls()
    finally:
        progress.close()
        srv.stop()
        s.stow_logs(args.checkout, args.out, since=begun)
        (args.out / "board-calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
        if isinstance(decider.ai, ModelCity):
            (args.out / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in decider.ai.records))
    summary = summarise(args, rounds, result, states, points, links, lengths)
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    summary.update({"slime_mould": code, "model": args.model if budget else None, "max_tokens": args.max_tokens,
                    "thinking": args.thinking, "bill": budget.summary() if budget else None,
                    "board_calls": len(calls), "failed_board_calls": sum(not c["ok"] for c in calls),
                    "kernel_model_calls": model_calls, "wall_seconds": round(time.time() - begun, 1)})
    save(args.out, result, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
