"""
The record page of the slime mold study: every run behind the story, how it came out, and what it cost.
"""

from __future__ import annotations

from typing import Any

from page_story import money, per100, times

STYLE = """
  body{padding:0 0 110px;overflow-x:hidden;}
  .wrap{max-width:900px;margin:0 auto;padding:32px 22px 0;box-sizing:border-box;}
  .eyebrow{font-family:var(--mono);font-size:13px;letter-spacing:3px;text-transform:uppercase;color:var(--red);display:block;margin-top:26px;}
  h1{margin:12px 0 0;font-weight:600;font-size:clamp(34px,6.4vw,54px);line-height:1.05;letter-spacing:-.015em;text-wrap:balance;}
  h2{margin:54px 0 0;font-weight:600;font-size:clamp(24px,3.6vw,31px);line-height:1.18;}
  p{margin:16px 0 0;font-size:18px;line-height:1.62;color:var(--body);max-width:68ch;}
  p.lead{font-size:clamp(18px,2.4vw,20px);}
  p.foot{font-size:14.5px;color:var(--mute);}
  b,strong{color:var(--ink);font-weight:600;}
  ul{margin:14px 0 0;padding-left:22px;max-width:68ch;}
  li{font-size:18px;line-height:1.62;color:var(--body);margin-top:8px;}
  .tw{overflow-x:auto;margin:20px -4px 0;padding:0 4px 6px;}
  table{border-collapse:collapse;font-family:var(--mono);font-size:13px;min-width:100%;}
  th,td{border-bottom:1px dotted rgba(32,28,22,.34);padding:8px 12px;text-align:right;white-space:nowrap;}
  th:first-child,td:first-child{text-align:left;white-space:normal;min-width:13em;font-family:var(--sans);font-size:15.5px;color:var(--body);}
  thead th{border-bottom:1px solid var(--ink);font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--mute);font-weight:400;white-space:normal;}
  thead th:first-child{color:var(--ink);font-family:var(--mono);font-size:12px;letter-spacing:.14em;}
  tbody tr:last-child td{border-bottom:1px solid var(--ink);}
  tbody tr:hover{background:var(--panel);}
  td.ok{color:var(--green);font-weight:700;} td.no{color:var(--red);font-weight:700;}
  tr.sum td{border-top:1px solid var(--ink);font-weight:700;color:var(--ink);}
  @media (max-width:640px){
    th:first-child,td:first-child{min-width:9.5em;font-size:15px;padding-left:0;} th,td{padding:8px 8px;}
    thead th{letter-spacing:.06em;} }
  .links{display:flex;flex-wrap:wrap;gap:10px;margin-top:26px;}
  .plink{font-family:var(--mono);font-size:13.5px;color:var(--ink);text-decoration:none;border:1px solid var(--line2);border-radius:3px;padding:7px 13px;}
  .plink:hover{border-color:var(--ink);background:var(--panel);}
  .plink.go{background:var(--ink);color:var(--bg);border-color:var(--ink);}
  .draft{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:18px 0 0;background:var(--panel);}
"""


def _table(head: list[str], rows: list[list[str]], classes: list[str] | None = None) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(f'<tr class="{(classes or [""] * len(rows))[i]}">' + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
                   for i, row in enumerate(rows))
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _scores(s: dict[str, Any]) -> list[str]:
    if not s:
        return ["-", "-", "-"]
    return [times(s["TL_MST"]), times(s["MD_MST"]), per100(s["FT"])]


STEP4_NAMES = {
    "local": "Own tubes, true flows",
    "shuffled": "Own tubes, flows shuffled among the tubes",
    "voting": "One choice each, no rounds, no flows",
    "ablation": "Own tubes, no words about slime, food, Tokyo or cities",
    "whole": "Own tubes, plus every living tube on the map",
    "cut": "Own tubes, the busiest tube cut at round 20",
    "local-nothink": "Own tubes, thinking off",
}

STEP5_NAMES = {
    "on-true": "AI agents, thinking on, true flows",
    "on-shuffled": "AI agents, thinking on, flows shuffled",
    "off-true": "AI agents, thinking off, true flows",
    "off-shuffled": "AI agents, thinking off, flows shuffled",
    "mixed": "Half AI agents, half rule",
    "planner-on": "One model, whole map, thinking on",
    "planner-off": "One model, whole map, thinking off",
}


def render(f: dict[str, Any], fonts: str, draft: str) -> str:
    """The whole record page."""
    s3, s4, s5, mv, tw, sp = f["step3"], f["step4"], f["step5"], f["moving"], f["teamwork"], f["spend"]
    parts: list[str] = []
    parts.append(f"""<span class="eyebrow">Slime Mold · the record</span>
<h1>Every run behind the story, and what it cost</h1>
{draft}
<p class="lead">This page lists the runs behind <a href="./">the story</a>, how each came out, and what its model calls cost. Each run was also written up as it happened in a lab notebook whose entries are sealed in order, numbered M-0137 to M-0249.</p>""")

    parts.append("""<h2>How the networks are scored</h2>
<p>The paper scores a network three ways, each against the shortest network that links every city, and this study uses the same three.</p>
<ul>
<li><b>Tube length</b>: the total length of the tubes, as a multiple of the shortest network's. Lower is cheaper. The railways around Tokyo are 1.84 times the shortest network.</li>
<li><b>Average trip</b>: the average distance between two cities along the tubes, as a multiple of the same trip along the shortest network. Lower is more direct.</li>
<li><b>Survives one break</b>: out of 100 places where a single tube could break, weighted by length, how many leave every city still reachable. Higher is sturdier.</li>
</ul>
<p>The later steps also use <b>total cost</b>: the material in every tube plus the work of pumping food through them, in the units the simulation shows the agents. Lower is better. A tube uses material in proportion to its length and the square root of its thickness, and the pumping work halves when its thickness doubles.</p>""")

    parts.append(f"""<h2>The board, with no AI</h2>
<p>The slime mold's rule, playing every city through a real Marcus board: {s3['identical']} of {s3['rounds']} rounds identical to the same rounds played in memory, {s3['calls']:,} board calls with {s3['failed']} failed, {s3['model_calls']} model calls, {s3['minutes']} minutes. It ended with {s3['tubes']} tubes: tube length {times(s3['scores']['TL_MST'])}, average trip {times(s3['scores']['MD_MST'])}, and it survives one break in {per100(s3['scores']['FT'])} places in 100. This is the rule network the AI colonies are compared with.</p>""")

    rows = []
    for key, name in STEP4_NAMES.items():
        r = s4[key]
        shared = "-" if r["shared"] is None else f"{r['shared']} of {s4['rule_tubes']}"
        end = "every city reachable" if r["connected"] else f"{', '.join(r['cut_off'])} cut off"
        rows.append([name, str(r["tubes"]), shared, *_scores(r["scores"]), end, money(r["usd"])])
    parts.append(f"""<h2>Seven colonies of AI agents</h2>
<p>Claude Haiku 5.5, thinking on with up to 4,096 tokens unless noted, 30 rounds each, one run each. Notebook entry M-0185.</p>
{_table(["Colony", "Tubes", "Shared with the rule", "Tube length", "Average trip", "Survives one break", "At the end", "Cost"], rows)}
<p class="foot">Against 2,000 random networks with the same number of tubes, none was as good as the own-tubes colony on all three measures. In that colony, over rounds 2 to 10, a city's thickness choices followed the flows it was shown with a median rank correlation of {s4['correlation']:.2f}.</p>""")

    rows = []
    for task, label in (("default", "Grow the network"), ("tolerant", "Also survive any single break"),
                        ("moving", "Food moves to Takasaki at round 15")):
        for key, name in STEP5_NAMES.items():
            run = s5.get(f"{task}-{key}")
            if run is None:
                continue
            end = "every city reachable" if run["connected"] else "a city cut off"
            rows.append([f"{label}: {name}", f"{run['cost']:.1f}", str(run["tubes"]), end, money(run["usd"])])
    parts.append(f"""<h2>Harder tasks, thinking, mixing, and one planner</h2>
<p>Single runs, 30 rounds each, Claude Haiku 5.5. Total cost at the end; the rule alone scores {s5['rule_default']:.1f} on the first task, and when the food moves the rule's settled network costs {s5['rule_locked']:.1f} against {s5['rule_fresh']:.1f} for a fresh one. Notebook entry M-0198. The own-tubes colony on the first task is the one in the table above.</p>
{_table(["Run", "Total cost", "Tubes", "At the end", "Cost of calls"], rows)}""")

    b = mv["bands"]
    band_rows = [[name, str(b[k]["n"]), str(b[k]["<=778.3"]), str(b[k]["778.3-800"]), str(b[k]["800-830"]), str(b[k][">830"])]
                 for k, name in (("mixed", "Half AI agents"), ("noisy_half", "Half rule plus noise"),
                                 ("all_ai", "All AI agents"), ("noisy_all", "All rule plus noise"))]
    t = mv["tube"]
    tube_rows = [[name, f"{t[k]['kept_alive_to_15']} of {t[k]['runs']}", f"{t[k]['median_cost_if_kept']}",
                  f"{t[k]['median_cost_if_lost']}", f"{t[k]['kept_and_le_778_3']}", f"{t[k]['lost_and_le_778_3']}"]
                 for k, name in (("AI half (batch)", "Half AI agents"), ("noisy half", "Half rule plus noise"),
                                 ("AI all (batch)", "All AI agents"), ("noisy all", "All rule plus noise"))]
    parts.append(f"""<h2>Twenty colonies when the food moves</h2>
<p>10 colonies half AI and half rule, 10 all AI, 30 rounds each, at round 15 Takasaki got 20 times as much food as any other city, without anyone being told. Compared with colonies in which the AI agents were replaced by the rule plus noise copied from the AI agents' own habits. The rule set before the runs: most of the half-AI colonies (6 or more of 10) should reach a total cost of {mv['bar']} or less, the noisy colonies' best tenth. Notebook entries M-0205 and M-0225.</p>
{_table(["Colonies (total cost after the move)", "Runs", f"{mv['bar']} or less", "to 800", "to 830", "above 830"], band_rows)}
<p>The rule was not met: {b['mixed']['<=778.3']} of {b['mixed']['n']}. No AI colony cut a city off; one of the 20 all-noise colonies did, and the table counts the {b['noisy_all']['n']} that stayed connected.</p>
{_table(["Short tube 22 to 28 alive at round 15", "Kept", "Median cost if kept", "Median cost if lost", "Kept and 778.3 or less", "Lost and 778.3 or less"], tube_rows)}
<p class="foot">These colonies cost {money(mv['usd'])} in model calls.</p>""")

    ch, br = tw["chain"], tw["branch"]
    g = tw["gamblers"]
    parts.append(f"""<h2>Two tests of building on each other</h2>
<p><b>The chain</b> (notebook entries M-0228 to M-0232). Four new places north of city 23, food at the last, reachable only when all four new tubes exist. Three views: seeing only its own last choice, seeing its tubes truly, and seeing one step further. In the price check, every AI place built every one of its tubes in round 1 in all three views, so the route was finished in round {ch['blind']['first_complete']} in each. One full colony was started and stopped. Cost {money(sum(v['usd'] for v in ch.values()))} for the price check.</p>
<p><b>The branches</b> (M-0237 to M-0246). Nine new places on three branches, food at the end of one, told only to that place. A tube between two new places is built only while both ask for it, and asking costs material either way. A clean join, fixed before any run: the food joined by round 15 with less than {br['blind']['bar']:.1f} asked for on the two branches without food.</p>
{_table(["Free checks, no model", "Food joined", "First joined", "Asked for on dead branches", "Clean join"],
        [["Scripted relay", "yes", f"round {tw['relay']['first_joined_round']}", f"{tw['relay']['dead_spend']:.1f}", "yes"],
         ["Every place asks for everything", "yes", f"round {tw['askall']['first_joined_round']}", f"{tw['askall']['dead_spend']:.1f}", "no"]]
        + [[f"Random asking, chance {p}", f"{v['joined']} of {v['colonies']}", "-", f"median {v['median_dead_spend']:.1f}", f"{v['clean']} of {v['colonies']}"] for p, v in g.items()])}
{_table(["AI price check, four rounds", "Round-1 asks made", "First joined", "Asked for on dead branches", "Cost"],
        [[name, f"{br[k]['round1_asks']} of {br[k]['round1_possible']}", f"round {br[k]['first_joined']}", f"{br[k]['waste']:.1f}", money(br[k]['usd'])]
         for k, name in (("blind", "Cannot see the far end's ask"), ("see", "Sees the far end's ask"))])}
<p>Both tests were stopped before their batches, because the agents settled the task in round 1 before the board could carry anything between them.</p>""")

    rows = [[r["what"], f"{r['calls']:,}", money(r["usd"])] for r in sp["rows"]]
    rows.append(["All model calls", f"{sp['calls']:,}", money(sp["total"])])
    parts.append(f"""<h2>What it cost</h2>
<p>Every model call, by batch. A run keeps its calls in one file and its bill in another. Where the two differ, because some early runs kept no calls and some bills left out calls charged after a run stopped, the larger is counted. Claude Haiku 5.5 is listed at $0.10 per million input tokens and $0.50 per million output tokens, and Claude Sonnet 5.5 at $2 and $10.</p>
{_table(["Batch", "Calls", "Cost"], rows, [""] * (len(rows) - 1) + ["sum"])}""")

    parts.append("""<h2>What went wrong</h2>
<ul>
<li><b>The first design let every tube die.</b> In the first AI colonies the board showed each tube's flow but no cost for a thin tube, and the flows look the same at any thickness, so thinning had no visible downside. Every colony shown the flows let its tubes die. The board was redesigned to show each tube's material and pumping work, and the colonies were rerun (M-0171 to M-0185).</li>
<li><b>Two Marcus servers at once locked the database.</b> Running two colonies side by side gave "database is locked" errors in the kernel's storage. After that, one server ran at a time (M-0172).</li>
<li><b>Price checks ran over.</b> Thinking answers were cut off at the first token limit and the checks cost about one and a half times what was planned. The limit was raised and the prices restated before any colony ran (M-0176).</li>
<li><b>The chain task had a move that needed no one else.</b> Each place could build its own tube whatever its neighbour chose. I found it only in the price check and stopped (M-0232).</li>
<li><b>The branch task's wording misled two places.</b> Places told "Your place has no food." still reasoned that the food might be theirs (M-0246).</li>
</ul>""")

    parts.append("""<h2>Method and limits</h2>
<p>The simulation follows the flow and growth rule of Tero et al. (2010) on the 33 cities its figure marks, with the possible tubes limited to neighbouring cities joined over land (75 tubes). City positions were read from the paper's figure and placed on a map by fitting 18 cities whose locations are known. The board is a Marcus kernel, version 0.4.0, reached only through its public tools. The code is public at <a href="https://github.com/painted-porch/slime-mould" target="_blank" rel="noopener">painted-porch/slime-mould</a>. Most settings ran once, so differences between them are a first look, not a count. Only the moving-food colonies were judged by a rule fixed before they ran.</p>
<div class="links"><a class="plink go" href="./">← The story</a><a class="plink" href="https://github.com/painted-porch/slime-mould" target="_blank" rel="noopener">The code ↗</a><a class="plink" href="https://github.com/painted-porch/marcus" target="_blank" rel="noopener">Marcus on GitHub ↗</a></div>""")

    body = "\n".join(parts)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<title>The record · Slime Mold</title>
<meta name="description" content="Every run behind the slime mold study on Marcus, how it came out, and what it cost.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{fonts}">
<link rel="stylesheet" href="otr.css">
<style>{STYLE}</style>
</head>
<body>
<div class="wrap">
{body}
</div>
</body>
</html>
"""
