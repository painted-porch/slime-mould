"""
Step 5 control: one central planner that sees every tube and sets them all, with no board and no other agents.

The colonies of step 4 split the network among 33 cities that each see only their own tubes and coordinate
through a board. This control asks whether one model with the whole picture does as well or better: if it does,
a colony's success is the model's intelligence, not coordination among cities.

Same world as step 4: land links, the paper's typical flows, each tube's material and pumping work, a tube below
0.5 dies for good, 30 rounds or fewer if nothing changes for three rounds. Each round the planner is shown every
living tube (its two cities, length, thickness, flow, material, pumping work) and the network's totals, and
answers with a thickness for every tube. It can be given the tolerant goal and the food shift of step 5.

Usage
-----
    .venv/bin/python scripts/step5_planner.py STEP1_DIR OUT_DIR --coast COAST.shp --model claude-haiku-5-5 \\
        --prices 0.10,0.50 --cap-usd 0.50 [--goal tolerant] [--shift-round 15 --shift-to 16] [--smoke N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import step4_ai_cities as s

from slime_mould.ai_rounds import material_price, network_cost, tube_costs
from slime_mould.board import Link
from slime_mould.chain import CHAIN_TEXT, ROUTE
from slime_mould.cities import DEAD_BELOW, FRAMED, GOALS, TOLERANT_FRAMED, Budget, ModelCity, provider_client

PLANNER = FRAMED.replace(
    "You are one city's part of a slime mould.", "You are a slime mould deciding for your whole body at once.").replace(
    "Each round you choose how thick each of your city's tubes should be, from 0 to 10. A tube between two cities "
    "takes the average of the two cities' choices. A tube whose average falls below 0.5 dies",
    "Each round you choose how thick every tube should be, from 0 to 10. A tube set below 0.5 dies")
_LINE = re.compile(r"(\d+)\s*-\s*(\d+)\s*:\s*(\d+(?:\.\d+)?)")


#: The chain task (M-0228) as the planner is told it: it sets the route's tubes itself.
PLANNER_CHAIN = CHAIN_TEXT.replace(
    "A tube on this route exists while the average of its two ends' choices is at least 0.5;",
    "A tube on this route exists while you set it at 0.5 or more;").replace(
    " City 23 keeps a tube only while it carries flow, so it will not build its tube to city 33 before food flows.", "")


def system_prompt(goal: str) -> str:
    """Return what the planner is told once."""
    if "deciding for your whole body" not in PLANNER or "Each round you choose how thick every tube" not in PLANNER:
        raise RuntimeError("the planner's instructions no longer match the cities' text they are derived from")
    if goal == "tolerant":
        return PLANNER.replace("as low as possible.", f"as low as possible. {TOLERANT_FRAMED}", 1)
    if goal == "chain":
        if "you set it at 0.5" not in PLANNER_CHAIN or "City 23 keeps" in PLANNER_CHAIN:
            raise RuntimeError("the planner's chain text no longer matches the places' text it is derived from")
        return PLANNER.replace("as low as possible.", f"as low as possible.\n\n{PLANNER_CHAIN}", 1)
    return PLANNER


def planner_prompt(round_: int, rounds: int, links: list[Link], alive: np.ndarray, thickness: np.ndarray,
                   flow: np.ndarray, material: np.ndarray, work: np.ndarray, lengths: dict[Link, float]) -> str:
    """Return the question the planner is asked in a round."""
    lines = [f"- {a}-{b}: {lengths[(a, b)]:.0f} km, thickness {thickness[k]:.1f}, flow {flow[k]:.2f}, "
             f"material {material[k]:.2f}, pumping work {work[k]:.2f}"
             for k, (a, b) in enumerate(links) if alive[k]]
    totals = f"Network totals: material {material[alive].sum():.1f}, pumping work {work[alive].sum():.1f}."
    return (f"Round {round_} of at most {rounds}. Every living tube (city pair, length, thickness, flow, material, "
            f"pumping work):\n" + "\n".join(lines) + f"\n{totals}\n\nChoose a thickness for every tube, from 0 to 10; "
            f"0 lets the tube die. Answer with one line per tube, in the form `A-B: T`, then one line saying why.")


def main() -> int:
    """Play the planner for up to 30 rounds in memory, or a smoke of its first round."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step1", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coast", type=Path, required=True)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--prices", default="0.10,0.50")
    parser.add_argument("--cap-usd", type=float, default=0.50)
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--thinking", choices=("default", "disabled"), default="default")
    parser.add_argument("--goal", choices=GOALS, default="default")
    parser.add_argument("--shift-round", type=int, default=None)
    parser.add_argument("--shift-to", type=int, default=28)
    parser.add_argument("--shift-weight", type=float, default=20.0)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--smoke", type=int, default=0, help="this many calls on round 1 only, to price them")
    parser.add_argument("--food-weight", type=float, default=1.0, help="chain task: the new food's weight")
    args = parser.parse_args()
    prices = (float(args.prices.split(",")[0]), float(args.prices.split(",")[1]))
    client = provider_client()
    for key in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(key)
    args.out.mkdir(parents=True, exist_ok=False)
    chain = args.goal == "chain"
    if chain:
        import step6_chain as c6

        cities, links, lengths = c6.world(args.step1, args.coast)
        net = c6.chain_network(cities, links, args.food_weight)
    else:
        cities, links, lengths = s.setup(args.step1, args.coast)
        net = s.network(cities, links)
    regrow = set(ROUTE) if chain else set()
    length_km = np.array([lengths[link] for link in links])
    _, _, square0 = net.expected_all()
    price = material_price(square0)
    budget = Budget(args.cap_usd)
    brain = ModelCity(client, args.model, "local", budget, prices, args.max_tokens, args.thinking, "default")
    brain.system = system_prompt(args.goal)
    alive = np.ones(len(links), dtype=bool)
    records: list[dict[str, Any]] = []
    frames = [net.conductivity.copy()]
    still, stopped, begun = 0, "rounds", time.time()
    last = 1 if args.smoke else args.rounds
    for r in range(1, last + 1):
        if args.shift_round == r:
            w = np.ones(len(cities))
            w[args.shift_to] = args.shift_weight
            net.weights = w / w.sum()
        _, flow, square = net.expected_all()
        material, work = tube_costs(net.conductivity, length_km, square, price)
        prompt = planner_prompt(r, args.rounds, links, alive, 10.0 * net.conductivity, flow, material, work, lengths)
        for _ in range(max(1, args.smoke)):
            row: dict[str, Any] = {"round": r, "asked": prompt}
            text = brain.ask(prompt, row) or ""
            chosen = {(int(m.group(1)), int(m.group(2))): float(m.group(3)) for m in _LINE.finditer(text)}
            missing = [link for k, link in enumerate(links) if alive[k] and link not in chosen
                       and (link[1], link[0]) not in chosen]
            row.update({"named": len(chosen), "missing": len(missing)})
            records.append(row)
        if args.smoke:
            break
        before = net.conductivity.copy()
        for k, (a, b) in enumerate(links):
            if not alive[k]:
                continue
            value = chosen.get((a, b), chosen.get((b, a), 10.0 * net.conductivity[k]))
            value = min(10.0, max(0.0, value))
            if value < DEAD_BELOW:
                if (a, b) not in regrow:
                    alive[k] = False
                value = 0.0
            net.conductivity[k] = value / 10.0
        frames.append(net.conductivity.copy())
        changed = int(np.sum(np.abs(net.conductivity - before) > 1e-12))
        still = still + 1 if changed == 0 else 0
        print(f"round {r:2d}: living {int(alive.sum())}, changed {changed}, missing {records[-1]['missing']}, "
              f"spent ${budget.summary()['spent_usd']:.3f}", flush=True)
        if still >= 3 and (args.shift_round is None or r > args.shift_round) and r < last:
            stopped = "settled"
            break
        if budget.stopped_at_cap:
            stopped = "budget"
            break
    (args.out / "calls.jsonl").write_text("\n".join(json.dumps(x) for x in records))
    np.savez_compressed(args.out / "frames-planner-rounds.npz", frames=np.array(frames, dtype=np.float16),
                        t=np.arange(len(frames)))
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    summary = {"slime_mould": code, "model": args.model, "thinking": args.thinking, "max_tokens": args.max_tokens,
               "goal": args.goal, "shift_round": args.shift_round, "smoke": args.smoke, "bill": budget.summary(),
               "rounds_played": len(frames) - 1, "stopped": stopped, "wall_seconds": round(time.time() - begun, 1),
               "final": (c6.joined(cities, links, alive & (net.conductivity > 0)) if chain
                         else s.final_scores(net, alive, cities, links)),
               "route_complete_rounds": (sum(1 for f in frames[1:] if all(f[links.index(x)] > 0 for x in ROUTE))
                                         if chain else None),
               "cost": network_cost(net, alive & (net.conductivity > 0), length_km, price),
               "answers_missing_tubes": sum(1 for x in records if x.get("missing"))}
    (args.out / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
