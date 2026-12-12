"""
Step 6 (M-0237): the branch task. New food at the far end of one of three branches north of city 23, which only
that far place knows about.

The 33 old cities follow the stand-in rule. The nine new places are decided by the brain under test, and see their
tubes through one of two views (``blind``, ``see``; see :mod:`slime_mould.chain`). A tube between two new places is
built only while both ask for it; a tube from city 23 is set by the branch's first place alone. Flow is worked out
only between food sources that built tubes join.

Brains: ``scripted`` (the rule, so nothing is ever asked for), ``askall`` (every inner place asks for every tube:
thinking alike with no board), ``onebranch`` (only branch 1's places ask: the best guess), ``relay`` (a place asks
once the place beyond it has: needs the see view), ``gambler`` (independent askers: the chance baseline), ``model``
(priced per call, a stop line per colony). ``--force-branch T`` starts the food's branch built at thickness T, to
check that a joined branch is worth keeping under the rule.

Usage
-----
    .venv/bin/python scripts/step6_chain.py STEP1_DIR OUT_DIR --coast COAST.shp --memory --brain relay \\
        --view see --food-branch 2
    .venv/bin/python scripts/step6_chain.py STEP1_DIR OUT_DIR --coast COAST.shp --memory --brain gambler \\
        --chance 0.3 --gamble-seed 4 --food-branch 1
    .venv/bin/python scripts/step6_chain.py STEP1_DIR OUT_DIR --coast COAST.shp --brain model --view see \\
        --food-branch 3 --checkout KERNEL --server-python PYTHON --model claude-haiku-5-5 --prices 0.10,0.50 \\
        --cap-usd 0.20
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
from slime_mould.chain import (
    BRANCHES,
    CANDIDATES,
    FAR,
    NEEDS_BOTH,
    ONE_END,
    PLACES,
    VIEWS,
    AskBranches,
    ChainView,
    GamblerCity,
    Relay,
    branch_links,
    branch_state,
    dead_spend,
    extend,
)
from slime_mould.cities import Budget, MixedCities, ModelCity, ScriptedCity, provider_client
from slime_mould.memory_kernel import MemoryKernel
from slime_mould.tero import TeroNetwork, TeroParams

OLD = 33
BRAINS = ("scripted", "askall", "onebranch", "relay", "gambler", "model")


def world(step1: Path, coast: Path) -> tuple[np.ndarray, list[Link], dict[Link, float]]:
    """Every place's position, every link (the 75 land links then the nine new tubes) and each link's km."""
    cities, links, lengths = s.setup(step1, coast)
    return extend(cities, links, lengths)


def chain_network(points: np.ndarray, links: list[Link], food_branch: int, food_weight: float) -> TeroNetwork:
    """The network: old tubes as in earlier tasks (seed 2), the new tubes unbuilt, Tokyo weight 7, food at one end."""
    food = [*range(OLD), FAR[food_branch]]
    weights = [s.TOKYO_WEIGHT if i == s.TOKYO else 1.0 for i in range(OLD)] + [food_weight]
    net = TeroNetwork(points, np.array(links, dtype=np.int64), food, weights, TeroParams(s.GAMMA, s.FLOW, 0.1),
                      np.random.default_rng(s.SEED))
    net.conductivity[len(links) - len(CANDIDATES):] = 0.0
    net.average = net.conductivity.copy()
    net.connected_only = True
    return net


def force_branch(net: TeroNetwork, links: list[Link], food_branch: int, force: float) -> None:
    """Start the food's branch built at thickness ``force`` (after the material price is set from the unbuilt one)."""
    for link in branch_links(food_branch):
        net.conductivity[links.index(link)] = force / 10.0
    net.average = net.conductivity.copy()


def joined(points: np.ndarray, links: list[Link], built: np.ndarray, food: int) -> dict[str, bool]:
    """Whether the old cities are all joined, and whether the new food is joined to them, by built tubes."""
    n = len(points)
    edges = np.array(links)[built]
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return {"old_cities_joined": bool(len(set(label[:OLD])) == 1), "food_joined": bool(label[food] == label[0])}


def brain(args: argparse.Namespace, view: ChainView, budget: Budget | None) -> Any:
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
        ai = GamblerCity(view, args.chance, args.level, args.gamble_seed)
    elif args.brain == "askall":
        ai = AskBranches(view, args.level, tuple(range(len(BRANCHES))))
    elif args.brain == "onebranch":
        ai = AskBranches(view, args.level, (0,))
    elif args.brain == "relay":
        ai = Relay(view, args.level)
    else:
        ai = ScriptedCity()
    return MixedCities(ai, ScriptedCity(), set(PLACES))


def colony_settings(rounds: int) -> Colony:
    """The branch task's colony: the new tubes can be built again, need both ends, or one."""
    return Colony("local", rounds=rounds, still_rounds=rounds + 1, regrow=frozenset(CANDIDATES),
                  needs_both=NEEDS_BOTH, one_end=tuple(ONE_END.items()))


def play(args: argparse.Namespace, points: np.ndarray, links: list[Link], lengths: dict[Link, float],
         view: ChainView, decider: Any, world_board: LinkBoard, boards: list[LinkBoard],
         on_round: Any = None) -> tuple[AIRounds, Any, list[dict[str, Any]]]:
    """Play the colony and return the rounds, the result, and the branches' state after each round."""
    net = chain_network(points, links, view.food_branch, args.food_weight)
    reads: list[dict[Link, TubeReading]] = []

    def remember(round_: int, tubes: dict[Link, TubeReading]) -> None:
        view.remember(tubes)
        reads.append({link: tubes[link] for link in CANDIDATES if link in tubes})

    rounds = AIRounds(net, world_board, boards, decider, colony_settings(args.rounds), lengths,
                      np.random.default_rng([s.SEED, 99]), workers=12, prompter=view.prompt, on_read=remember)
    view.price = rounds.price
    if args.force_branch:
        force_branch(net, links, view.food_branch, args.force_branch)
    states: list[dict[str, Any]] = []

    def each(record: dict[str, Any]) -> None:
        state = branch_state(net.conductivity, links, view.food_branch)
        state["round"] = record["round"]
        asks = {(c, link): 10.0 * v for link, r in reads[-1].items() for c, v in r.cities.items() if c in PLACES}
        state["asks"] = {f"{a}-{b}": {str(c): round(v, 3) for (c, link), v in asks.items() if link == (a, b)}
                         for a, b in CANDIDATES}
        state["dead_spend"] = round(dead_spend(asks, view.food_branch, lengths, rounds.price), 4)
        states.append(state)
        if on_round is not None:
            on_round(record, state)

    result = rounds.run(each)
    return rounds, result, states


def first_asks(states: list[dict[str, Any]], branch: int) -> dict[str, int | None]:
    """The first round each place on a branch asked for any of its tubes (None if never)."""
    out: dict[str, int | None] = {}
    for place in BRANCHES[branch]:
        mine = [(a, b) for a, b in CANDIDATES if place in (a, b)]
        out[str(place)] = next((x["round"] for x in states
                                if any(x["asks"][f"{a}-{b}"].get(str(place), 0.0) > 0 for a, b in mine)), None)
    return out


def summarise(args: argparse.Namespace, view: ChainView, rounds: AIRounds, result: Any,
              states: list[dict[str, Any]], points: np.ndarray, links: list[Link],
              lengths: dict[Link, float]) -> dict[str, Any]:
    """The run's record: each round's state, when the food was first joined, the waste, and the reading's measures."""
    built = rounds.alive & (rounds.net.conductivity > 0)
    length_km = np.array([lengths[link] for link in links])
    k = view.food_branch
    bar = rounds.price * sum(lengths[link] for link in branch_links(0))
    waste = round(sum(x["dead_spend"] for x in states), 4)
    final = joined(points, links, built, FAR[k])
    first = first_asks(states, k)
    far, middle, start = (first[str(p)] for p in reversed(BRANCHES[k]))
    in_order = None not in (far, middle, start) and far < middle < start  # type: ignore[operator]
    return {"task": "branch", "brain": args.brain, "view": view.view, "food_branch": k + 1, "food_place": FAR[k],
            "food_weight": args.food_weight, "force_branch": args.force_branch,
            "chance": args.chance if args.brain == "gambler" else None,
            "level": args.level if args.brain != "model" else None,
            "gamble_seed": args.gamble_seed if args.brain == "gambler" else None,
            "rounds_played": len(result.rounds), "stopped": result.stopped, "material_price": rounds.price,
            "first_joined_round": next((x["round"] for x in states if x["joined"]), None),
            "rounds_joined": sum(x["joined"] for x in states), **final,
            "dead_spend": waste, "clean_bar": round(bar, 4), "clean_join": bool(final["food_joined"] and waste < bar),
            "first_asks_on_food_branch": first, "asked_far_then_middle_then_first": in_order,
            "dead_tubes_built_at_end": sum(int(built[links.index(link)]) for b in range(len(BRANCHES)) if b != k
                                           for link in branch_links(b)),
            "tubes_built": int(built.sum()), "cost": network_cost(rounds.net, built, length_km, rounds.price),
            "branches": states, "rounds": result.rounds}


def save(out: Path, result: Any, summary: dict[str, Any]) -> None:
    """Write the frames and the record."""
    np.savez_compressed(out / "frames-ai-rounds.npz", frames=np.array(result.frames, dtype=np.float16),
                        t=np.arange(len(result.frames)))
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("branches", "rounds")}, indent=1))


def main() -> int:
    """Run one branch colony on a board in memory (free brains) or on a private Marcus kernel."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coast", type=Path, required=True)
    parser.add_argument("--view", choices=VIEWS, default="see")
    parser.add_argument("--brain", choices=BRAINS, default="scripted")
    parser.add_argument("--food-branch", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--food-weight", type=float, default=1.0,
                        help="the new food's weight (M-0237)")
    parser.add_argument("--force-branch", type=float, default=0.0,
                        help="start the food's branch built at this thickness")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--chance", type=float, default=0.3)
    parser.add_argument("--level", type=float, default=1.0)
    parser.add_argument("--gamble-seed", type=int, default=0)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--prices", default="0.10,0.50")
    parser.add_argument("--cap-usd", type=float, default=0.20)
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
    view = ChainView(args.view, price=1.0, food_branch=args.food_branch - 1)
    decider = brain(args, view, budget)
    args.out.mkdir(parents=True, exist_ok=False)
    n = len(points)
    if args.memory:
        kernel = MemoryKernel()
        rounds, result, states = play(args, points, links, lengths, view, decider, kernel.board("world", "world"),
                                      [kernel.board(f"city-{c:02d}", "city") for c in range(n)])
        save(args.out, result, summarise(args, view, rounds, result, states, points, links, lengths))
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
            admin, name="slime-mould-chain", description="A slime mould reaching new food along one of three branches.",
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
            progress.write(json.dumps({**record, "branches": state}) + "\n")
            progress.flush()
            spent = budget.summary()["spent_usd"] if budget else 0.0
            print(f"round {record['round']:2d}: built {state['built']}, food joined {state['joined']}, "
                  f"waste {state['dead_spend']:.2f}, spent ${spent:.3f}", flush=True)

        rounds, result, states = play(args, points, links, lengths, view, decider, session("world", "world"),
                                      [session(f"city-{c:02d}", "city") for c in range(n)], keep)
        model_calls = srv.model_calls()
    finally:
        progress.close()
        srv.stop()
        s.stow_logs(args.checkout, args.out, since=begun)
        (args.out / "board-calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
        if isinstance(decider.ai, ModelCity):
            (args.out / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in decider.ai.records))
    summary = summarise(args, view, rounds, result, states, points, links, lengths)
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
