"""
Every number on the slime mould pages, read from the run records.

The records live outside this repository, in ``~/marcus-experiments/slime-mould`` (``RUNS``); nothing here copies
them in. :func:`gather` returns one dictionary that the story page, the record page and the share card all read,
so a number shown twice is the same number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RUNS = Path.home() / "marcus-experiments/slime-mould"

#: The folders whose runs called a model, in the order the record page lists them, with what each was.
PAID = (
    ("step4-smoke-haiku", "Step 4 first design: price check, Haiku"),
    ("step4-smoke-sonnet", "Step 4 first design: price check, Sonnet"),
    ("step4-pilot", "Step 4 first design: six Haiku colonies"),
    ("step4b-smoke-haiku", "Step 4 redesign: price check, Haiku"),
    ("step4b-smoke-haiku-nothink", "Step 4 redesign: price check, Haiku thinking off"),
    ("step4b-smoke-haiku-think4k", "Step 4 redesign: price check, Haiku thinking with 4,096 tokens"),
    ("step4b-smoke-sonnet", "Step 4 redesign: price check, Sonnet"),
    ("step4-rerun", "Step 4: seven Haiku colonies"),
    ("step5-smoke-planner-nothink", "Step 5: price check, planner thinking off"),
    ("step5-smoke-planner-think", "Step 5: price check, planner thinking on"),
    ("step5", "Step 5: hard tasks, thinking, mixing and one planner"),
    ("moving-batch", "Moving food: twenty colonies"),
    ("step6", "Teamwork test 1, the chain: price check and one colony, stopped"),
    ("step6-branch", "Teamwork test 2, the branches: price check, stopped"),
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def run_spend(folder: Path) -> tuple[float, int]:
    """
    Return what one run folder's model calls cost, and how many calls it made.

    A run keeps its calls in ``calls.jsonl`` and its bill in ``results.json``. Some early mixed colonies kept no
    calls, and some bills left out calls the provider charged after a run stopped, so the larger of the two is the
    fuller record.
    """
    calls, n = 0.0, 0
    log = folder / "calls.jsonl"
    if log.exists():
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        calls, n = sum(float(r.get("usd") or 0.0) for r in rows), len(rows)
    bill = 0.0
    if (folder / "results.json").exists():
        b = _json(folder / "results.json").get("bill") or {}
        bill = float(b.get("spent_usd", 0.0)) + float(b.get("unconfirmed_usd", 0.0))
        n = max(n, int(b.get("calls", 0)))
    return max(calls, bill), n


def spend(root: Path = RUNS) -> dict[str, Any]:
    """Every paid folder's cost and calls, and the total."""
    rows: list[dict[str, Any]] = []
    for name, what in PAID:
        folder = root / name
        runs = [folder] if (folder / "calls.jsonl").exists() or (folder / "results.json").exists() else sorted(
            p for p in folder.iterdir() if p.is_dir())
        usd, calls = 0.0, 0
        for run in runs:
            u, c = run_spend(run)
            usd, calls = usd + u, calls + c
        rows.append({"folder": name, "what": what, "usd": round(usd, 4), "calls": calls})
    return {"rows": rows, "total": round(sum(r["usd"] for r in rows), 2), "calls": sum(r["calls"] for r in rows)}


def city_names() -> dict[int, str]:
    """The cities the map names, by number."""
    from slime_mould.geo import ANCHORS

    return {int(k): v[0] for k, v in ANCHORS.items()}


def step1() -> dict[str, Any]:
    """The rail network's and a real slime mould's scores, read from the paper's figure (M-0141)."""
    panels = _json(RUNS / "step1/check.json")["panels"]
    pick = ("TL_MST", "MD_MST", "FT")
    return {"rail": {k: panels["D"][k] for k in pick}, "slime": {k: panels["C"][k] for k in pick}}


def step3() -> dict[str, Any]:
    """The rule's 30 rounds through a real Marcus board (land dish)."""
    r = _json(RUNS / "step3-land/results.json")
    return {"identical": r["identical_rounds"], "rounds": r["rounds"], "calls": r["board_calls"],
            "failed": r["failed_calls"], "model_calls": r["model_calls_in_server_log"],
            "minutes": round(r["wall_seconds"] / 60, 1), "tubes": r["final_links"], "scores": r["final_scores"]}


def step4() -> dict[str, Any]:
    """The seven Haiku colonies of the step 4 rerun, their comparison with random networks, and their costs."""
    names = city_names()
    comp = _json(RUNS / "step4-rerun/comparisons.json")
    costs = _json(RUNS / "step5-analysis/costs.json")
    out: dict[str, Any] = {"correlation": comp["flow_rank_correlation_median_local"]}
    for colony in ("local", "shuffled", "voting", "ablation", "whole", "cut", "local-nothink"):
        r = _json(RUNS / f"step4-rerun/{colony}/results.json")
        c = comp["comparisons"].get(colony, {})
        cost = costs.get(f"step4/{colony}", {})
        out[colony] = {"tubes": r["final"]["links"], "connected": r["final"]["connects_all_cities"],
                       "scores": {k: r["final"][k] for k in ("TL_MST", "MD_MST", "FT") if k in r["final"]},
                       "shared": c.get("shared_with_rule"), "random_as_good": c.get("random_as_good_on_all_three"),
                       "random_more_tolerant": c.get("random_more_tolerant"),
                       "cost": (cost.get("cost") or {}).get("total"),
                       "cut_off": [names.get(i, f"city {i}") for i in cost.get("unreached", [])],
                       "usd": round(run_spend(RUNS / f"step4-rerun/{colony}")[0], 4), "calls": r["bill"]["calls"]}
    out["rule_tubes"] = comp["comparisons"]["local"]["rule_tubes"]
    return out


def step5() -> dict[str, Any]:
    """The step 5 colonies' total costs (lower is better) and whether every city stayed connected."""
    out: dict[str, Any] = {}
    cuts = _json(RUNS / "step5-analysis/costs.json")
    for d in sorted(p for p in (RUNS / "step5").iterdir() if p.is_dir()):
        r = _json(d / "results.json")
        out[d.name] = {"cost": r["cost"]["total"], "tubes": r["final"]["links"],
                       "connected": r["final"]["connects_all_cities"],
                       "scores": {k: r["final"][k] for k in ("TL_MST", "MD_MST", "FT") if r["final"].get(k) is not None},
                       "first_cut_round": cuts.get(f"step5/{d.name}", {}).get("first_unreached_round"),
                       "usd": round(run_spend(d)[0], 4)}
    noise = _json(RUNS / "step5-noise/summary.json")["reference"]
    out["rule_default"] = noise["default"]["stand-in"]
    out["rule_locked"] = noise["moving"]["stand-in locked in"]
    out["rule_fresh"] = noise["moving"]["stand-in fresh"]
    return out


def moving() -> dict[str, Any]:
    """The twenty moving-food colonies, read against the 100 noisy copies (M-0225)."""
    a = _json(RUNS / "moving-batch-analysis/analysis.json")
    t = _json(RUNS / "moving-batch-analysis/tube_22_28.json")["summary"]
    return {"bands": a["bands"], "noise": a["noise_reference"], "usd": a["spend_usd"],
            "mixed": sorted(r["cost"] for r in a["mixed"]["runs"]), "tube": t, "bar": 778.3}


def teamwork() -> dict[str, Any]:
    """The two teamwork tests: the chain smoke (M-0232) and the branch smoke and free checks (M-0240, M-0246)."""
    chain = {}
    for view in ("blind", "own", "next"):
        r = _json(RUNS / f"step6/smoke-{view}/results.json")
        chain[view] = {"first_complete": r["first_complete_round"], "usd": r["bill"]["spent_usd"]}
    branch = {}
    for view in ("blind", "see"):
        r = _json(RUNS / f"step6-branch/smoke-{view}/results.json")
        asks = r["branches"][0]["asks"]
        made = sum(1 for who in asks.values() for v in who.values() if v > 0)
        total = sum(len(who) for who in asks.values())
        branch[view] = {"first_joined": r["first_joined_round"], "waste": r["dead_spend"], "bar": r["clean_bar"],
                        "round1_asks": made, "round1_possible": total, "usd": r["bill"]["spent_usd"]}
    free = _json(RUNS / "branch-analysis/free.json")
    relay = free["strategies"]["relay-f2"]
    askall = free["strategies"]["askall-f2"]
    return {"chain": chain, "branch": branch, "relay": relay, "askall": askall,
            "gamblers": free["gamblers"]}


def gather(publish: bool = False) -> dict[str, Any]:
    """Every fact the pages show."""
    return {"step1": step1(), "step3": step3(), "step4": step4(), "step5": step5(), "moving": moving(), "teamwork": teamwork(),
            "spend": spend(), "publish": publish}
