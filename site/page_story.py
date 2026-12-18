"""
The story page of the slime mold study: its panels, rendered from ``facts.gather()``.
"""

from __future__ import annotations

import html
from typing import Any

#: The headline, in two parts: the claim, then the turn (drawn in the accent).
HEADLINE = ("Can AI agents be as smart as a slime mold?",
            "Yes. Smarter, not yet.")


def money(usd: float) -> str:
    """Dollars as the pages show them."""
    return f"${usd:,.2f}"


def times(x: float) -> str:
    """A multiple, to two places."""
    return f"{x:.2f}"


def per100(x: float) -> str:
    """A share as a count out of 100."""
    return f"{round(100 * x)}"


def maps(caption: str, *views: tuple[str, str, str], sec: float = 0.55, read: dict[str, Any] | None = None) -> str:
    """
    One set of animated maps on a shared clock, with one play button and round slider, and a caption.

    Each view is (run, title, description): the run's name in ``anim_data.gather()``, the heading over its map,
    and what a screen reader says the map shows. The set plays itself while it is on screen (see ``anim.js``).

    With ``read``, a board reader sits under the maps: for the place picked and the round on screen, the message
    that place's agent read off the board and the reply it wrote back, word for word. ``read`` holds ``city`` (the
    place picked first), ``chips`` (quick picks, as (place, label) pairs) and ``notes`` (for a map whose places are
    not AI agents, what to say in place of messages, by run).
    """
    figs = "".join(
        f'<figure class="nm"><div class="nm-head"><span class="nm-title">{title}</span>'
        f'<span class="nm-stat" aria-live="off"></span></div><div class="nm-stage">'
        f'<canvas data-run="{run}" role="img" aria-label="{html.escape(label)}"></canvas></div></figure>'
        for run, title, label in views)
    return (f'<div class="nm-set" data-sec="{sec}"><div class="nm-grid n{len(views)}">{figs}</div>'
            f'<div class="nm-ctrl"><button type="button" class="nm-step" data-step="-1" aria-label="Back one round">◀ Back</button>'
            f'<button type="button" class="nm-play">Play</button>'
            f'<button type="button" class="nm-step" data-step="1" aria-label="Forward one round">Next ▶</button>'
            f'<input class="nm-range" type="range" min="0" max="30" step="0.01" value="0" aria-label="Round">'
            f'<span class="nm-round"></span></div><p class="nm-cap">{caption}</p>{reader(views, read)}</div>')


def reader(views: tuple[tuple[str, str, str], ...], read: dict[str, Any] | None) -> str:
    """The board reader under a set of maps: quick picks, then one column per map, filled in by ``anim.js``."""
    if read is None:
        return ""
    chips = "".join(f'<button type="button" class="nm-chip" data-city="{c}">{html.escape(label)}</button>'
                    for c, label in read["chips"])
    notes = read.get("notes", {})
    cols = "".join(
        f'<div class="nm-col" data-run="{run}"><div class="nm-col-t">{title}</div>'
        + (f'<p class="nm-note">{notes[run]}</p>' if run in notes else
           '<p class="nm-cut" hidden></p><div class="nm-k">Read from the board</div><pre class="nm-asked"></pre>'
           '<div class="nm-k">Wrote back</div><pre class="nm-answer"></pre>')
        + '</div>'
        for run, title, _ in views)
    return (f'<div class="nm-read" data-city="{read["city"]}"><div class="nm-pick"><span class="nm-pick-l">Read the '
            f'board as</span>{chips}<span class="nm-pick-h">or tap any place on the map</span></div>'
            f'<div class="nm-read-head" aria-live="polite"></div><div class="nm-cols n{len(views)}">{cols}</div></div>')


def cap(title: str, sub: str, meta: str) -> str:
    """An exhibit's heading."""
    return (f'<div class="record-cap"><span class="rc-title"><b>{title}</b> {sub}</span>'
            f'<span class="rc-meta">{meta}</span></div>')


def scores_table(rows: list[tuple[str, dict[str, Any] | None, int | None, str]]) -> str:
    """Networks side by side on the paper's three measures, in plain words."""
    head = ("<tr><th>Network</th><th>Tubes</th><th>Tube length<br><small>× the shortest network</small></th>"
            "<th>Average trip<br><small>× along the shortest</small></th>"
            "<th>Still joined after a break<br><small>chances in 100</small></th></tr>")
    body = []
    for name, s, tubes, cls in rows:
        if s:
            cells = f"<td>{times(s['TL_MST'])}</td><td>{times(s['MD_MST'])}</td><td>{per100(s['FT'])}</td>"
        else:
            cells = '<td colspan="3" class="no">a city cut off</td>'
        body.append(f'<tr class="{cls}"><td>{name}</td><td>{tubes if tubes is not None else "-"}</td>{cells}</tr>')
    return f'<div class="tw"><table><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'


def panels(f: dict[str, Any], prompt: str) -> str:
    """Every panel of the story page."""
    rail, slime = f["step1"]["rail"], f["step1"]["slime"]
    b3, s4, s5, mv, tw = f["step3"], f["step4"], f["step5"], f["moving"], f["teamwork"]
    local, shuffled, voting, ablation, nothink = (s4["local"], s4["shuffled"], s4["voting"], s4["ablation"],
                                                 s4["local-nothink"])
    rule = b3["scores"]
    planner = {task: s5[f"{task}-planner-on"]["cost"] for task in ("default", "tolerant", "moving")}
    colony = {"default": local["cost"], "tolerant": s5["tolerant-on-true"]["cost"],
              "moving": s5["moving-on-true"]["cost"]}
    moving_cut = not s5["moving-on-true"]["connected"]
    moving_cut_round = s5["moving-on-true"]["first_cut_round"]
    pl_scores = s5["default-planner-on"]["scores"]
    tol_scores, tol_pl_scores = s5["tolerant-on-true"]["scores"], s5["tolerant-planner-on"]["scores"]
    bands, tube = mv["bands"], mv["tube"]
    half, noisy = bands["mixed"], bands["noisy_half"]
    kept, noisy_kept = tube["AI half (batch)"], tube["noisy half"]
    br, relay = tw["branch"], tw["relay"]
    cut_city = shuffled["cut_off"][0] if shuffled["cut_off"] else "a city"
    out = []

    out.append(f"""<section class="panel" id="p0"><div class="inner">
  <div class="mh-block">
    <div class="mh"><span class="mh-brand">Slime Mold</span><span class="mh-file">File № 7 · Dec 2026</span></div>
    <div class="rule-strong" style="margin-top:9px"></div><div class="rule-hair"></div>
  </div>
  __DRAFT__
  <span class="eyebrow">An experiment, with every run on the record</span>
  <h1>{HEADLINE[0]} <span class="grad">{HEADLINE[1]}</span></h1>
  <p class="standfirst">Marcus is open-source software for running AI agents as a team. The agents never message each other. They share one board, read what is on it, and write down what they decide. This page puts that to a test a single-celled organism passes: growing a transport network between cities, with nobody in charge.</p>
  <p class="byline">By Lawrence Gray, PhD, Gray Labs, who built Marcus. The slime mold experiment and its rule come from a 2010 study by Atsushi Tero, Toshiyuki Nakagaki and colleagues, published in <i>Science</i>. Its authors took no part in this work, and nothing here implies their endorsement. Every run on this page left a record, and <a href="record.html">the record page</a> lists each one with what it cost.</p>
  <div class="problem">
    <span class="ledg-tag">33 AI agents · 33 cities · 75 possible tubes</span>
    <div class="ledg-sub"><b>Picture a map of the cities around Tokyo, with a possible tube between every pair of neighbours.</b> Each city is run by an AI agent, which is one copy of an AI model making its own choices. Each round, an agent sees only its own tubes and how much food flowed through each. It chooses how thick each one should be. A thick tube moves food easily but costs material. A tube that both of its cities let go dies. Nobody can talk, and nobody sees the whole map.</div>
    {maps("Thirty-three AI agents, each seeing only its own tubes, round by round. The moving dots are food flowing between cities: busier tubes carry more. A tube flashes red as it dies.", ("ai-local", "33 AI agents grow a network", "Animated map: thirty-three AI agents thin 75 possible tubes around Tokyo down to a network of 39, with food flowing along them."))}
    <div class="ledg-stat"><span class="ledg-num green">{local['shared']} of {s4['rule_tubes']}</span><span class="ledg-cap">tubes that the slime mold's rule keeps were kept by the AI agents too. Their network used less tube than Tokyo's railways and gave trips about as short.</span></div>
    <div class="ledg-sub">Then I scrambled what the board told them about the flows, and changed nothing else. The same agents kept {shuffled['tubes']} tubes and cut {html.escape(cut_city)} off from everything. Whatever the agents knew, the network came from what the board told them.</div>
    <div class="ledg-sub"><b>Smarter would take teamwork, and that is where they stopped.</b> I set two tests of whether the agents could build on one another's work through the board. They never waited for it. In the first round, nearly every agent asked for every tube at once.</div>
  </div>
</div></section>""")

    out.append("""<section class="panel" id="p1"><div class="inner">
  <span class="eyebrow">The real experiment</span>
  <h2>A slime mold, oat flakes, and a map of Tokyo</h2>
  <p><i>Physarum polycephalum</i> is a slime mold: one cell, with no brain, that spreads as a web of tubes and pumps food through them. In 2010 Atsushi Tero and colleagues put oat flakes on a wet dish at 36 spots laid out like the cities around Tokyo, and let the mold spread among them. Bright light keeps it away, so they lit the areas standing for mountains, sea and lakes.</p>
  <p>Within about 26 hours the mold had linked the oat flakes with a network of tubes. The authors compared it with the real railways around Tokyo on three things: how much track it takes, how direct the trips are, and how well it survives a break. The mold's networks came out comparable to the railways on all three.</p>
  <p>They also wrote down a rule that grows the same kind of network: a tube that carries more flow grows thicker, and one that carries little shrinks away. No part of the mold sees the whole network. Each tube responds only to what flows through it.</p>
  <p class="credit">From A. Tero, S. Takagi, T. Saigusa, K. Ito, D. P. Bebber, M. D. Fricker, K. Yumiki, R. Kobayashi and T. Nakagaki, "Rules for biologically inspired adaptive network design", <i>Science</i> 327(5964), 439–442 (2010), <a href="https://doi.org/10.1126/science.1177894" target="_blank" rel="noopener">doi.org/10.1126/science.1177894 ↗</a>. The paper's figure of the finished networks marks 33 of the cities, and this study uses those 33. The maps on this page are drawn from my own runs, not from the paper.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p2"><div class="inner">
  <span class="eyebrow">The setup</span>
  <h2>The same dish, on a Marcus board</h2>
  <p>I rebuilt the paper's rule as a simulation on the paper's 33 cities. Where two neighbouring cities can be joined over land, there is a possible tube: 75 in all. Then I moved every decision onto a Marcus board.</p>
  <div class="rules">
    <div class="rule"><span class="n">1</span><span><b>Each tube is an entry on a Marcus board.</b>
      <small>The simulation writes on it, each round, how thick the tube is, how much food flowed through it, the material it uses and the work it takes to push the food through.</small></span></div>
    <div class="rule"><span class="n">2</span><span><b>Each city's agent reads its own tubes there, and only those.</b>
      <small>It does not see the rest of the map.</small></span></div>
    <div class="rule"><span class="n">3</span><span><b>Each agent writes a thickness for each of its tubes, from 0 to 10.</b>
      <small>A tube takes the average of its two cities' choices. Below 0.5 it dies for good.</small></span></div>
    <div class="rule"><span class="n">4</span><span><b>No agent can message another.</b>
      <small>All any city knows about the others comes through the flows on the board.</small></span></div>
  </div>
  <p>First I checked that the board itself changes nothing. With the slime mold's rule in place of AI agents, all {b3['identical']} rounds came out identical, to the last digit, to the same rounds played without a board. That took {b3['calls']:,} board calls, none failed. So any difference an AI makes comes from the AI, not from the board.</p>
  <p>This is everything an AI agent is told once.</p>
  <div class="typed">{prompt}</div>
  <p>Then, every round, each agent reads one message off the board: its own tubes, how thick each is, how much food went through it and what it cost. It writes back a thickness for each tube and one line on why. That is all it ever sees. Pick a city to read exactly what its agent read and wrote, round by round.</p>
  {maps("The map shows the network each round as the agents found it. The picked city's tubes stay lit, its neighbours carry the numbers its message uses, and pointing at a line of the message lights that tube.", ("ai-local", "What one agent sees", "Animated map: the AI colony's network, with the picked city's tubes lit."), read={"city": 15, "chips": [(15, "Tokyo"), (7, "Tateyama"), (28, "Takasaki"), (16, "Choshi"), (24, "Mito")]})}
  <p class="foot">The agents are Claude Haiku 5.5, thinking before each answer unless a section says otherwise. Each colony ran for 30 rounds.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p3"><div class="inner">
  {cap("Exhibit A:", "AI agents that each see only their own tubes", f"Claude Haiku 5.5 · 30 rounds · {money(local['usd'])}")}
  <p>Here are the AI agents beside the slime mold's rule, round by round, on the same clock. Thick, bright tubes carry the most food. A tube dies when both its cities let it go.</p>
  {maps("Left, the AI agents. Right, the slime mold's rule playing the same 30 rounds through the same board. The AI colony's tube count stops falling at round 21.", ("ai-local", "33 AI agents", "Animated map: the AI agents' network forming."), ("rule", "The slime mold's rule", "Animated map: the slime mold's rule forming its network."))}
  {scores_table([("AI agents, own tubes only", local["scores"], local["tubes"], "hi"), ("The slime mold's rule", rule, b3["tubes"], ""), ("A real slime mold (from the paper)", slime, None, ""), ("Tokyo's railways (from the paper)", rail, None, "")])}
  <p><b>The AI agents grew almost exactly the network the slime mold's rule grows.</b> They kept {local['tubes']} tubes, {local['shared']} of them the same as the rule's. Their network takes about a quarter less tube than the railways and gives trips about as short. It is weaker against a break: like the real slime mold, it has fewer spare routes than the railways.</p>
  <p>I also drew 2,000 random networks with the same number of tubes. Not one was as good as the AI agents' network on all three measures, and none was cheaper or gave shorter trips.</p>
  <p>Nobody told the agents the slime mold's rule. They worked toward it from the numbers on the board: a city made its busiest tubes the thickest, round after round.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p4"><div class="inner">
  {cap("Exhibit B:", "scramble the board", f"Claude Haiku 5.5 · four checks · {money(shuffled['usd'] + ablation['usd'] + voting['usd'] + nothink['usd'])}")}
  <p>Two things could explain Exhibit A without the board mattering. The agents might have built that network whatever the board said, or they might simply know this famous experiment from their training. So I ran four checks, changing one thing each time.</p>
  <p><b>The first check scrambles the board.</b> Each round the board tells every city two numbers about each of its tubes that come from how the whole network is being used: how much food went through the tube, and how much pumping work that took. For this check, before posting those two numbers, I shuffled them among all the living tubes, with a new shuffle every round. A city still saw its own tubes with their true length, thickness and material. But the flow and pumping work printed beside each tube belonged to some other tube, picked at random. The instructions, the model and everything else stayed the same.</p>
  {maps("The same agents and the same instructions. Left, the board tells each city its tubes' true flows. Right, the flow and pumping work beside each tube belong to a random other tube. Watch " + html.escape(cut_city) + ", at the bottom of the peninsula. Below, read what the same city read on each board.", ("ai-local", "True flows on the board", "Animated map: with true flows the agents grow a lean network."), ("ai-shuffled", "Flows scrambled", "Animated map: with scrambled flows the agents keep too many tubes and cut " + html.escape(cut_city) + " off."), read={"city": 7, "chips": [(7, "Tateyama"), (8, "City 8, at the other end of its tube"), (15, "Tokyo"), (28, "Takasaki")]})}
  <div class="leaders">
    <div class="row"><span>Flows scrambled on the board</span><span class="v no">{shuffled['tubes']} tubes, {html.escape(cut_city)} cut off</span></div>
    <div class="row"><span>No words about slime, food, Tokyo or cities</span><span class="v ok">{ablation['tubes']} tubes, {ablation['shared']} of them the rule's</span></div>
    <div class="row"><span>One choice each, no rounds, no flows</span><span class="v">all {voting['tubes']} tubes kept</span></div>
    <div class="row"><span>Thinking turned off</span><span class="v">{nothink['tubes']} tubes kept</span></div>
  </div>
  <p><b>The network came from what the board told them.</b> On the scrambled board, the same agents kept {shuffled['tubes']} tubes and left {html.escape(cut_city)} with none. With the words "slime mold", "food", "Tokyo" and "cities" taken out, so the agents were only managing nodes and links, they grew almost the same network. Choosing once, with nothing to react to, they kept everything.</p>
  <p>Thinking mattered too. With thinking turned off, the agents barely pruned anything.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p5"><div class="inner">
  {cap("Exhibit C:", "one model that sees the whole map", f"Claude Haiku 5.5 · three tasks · {money(sum(s5[f'{t}-planner-on']['usd'] for t in planner))}")}
  <p>A real slime mold has no center. No part of it sees the whole network, and each tube reacts only to what flows through it. The colony works the same way: 33 agents, each seeing only its own corner. Would one agent that sees everything do better?</p>
  <p>I gave a single copy of the same model every tube and every flow on the whole map, and let it set every tube itself each round, with thinking on. It was told it was the slime mold, deciding for its whole body at once. That makes it a central planner, the opposite of how a slime mold works.</p>
  {maps("The main task, the one every exhibit above uses. Left, the colony of 33 agents. Right, the one model. It keeps a lean network but leaves long detours between cities.", ("ai-local", "33 narrow views", "Animated map: the colony's network forming."), ("planner", "One model, whole map", "Animated map: one model's network forming, with long detours."))}
  <p><b>On the main task, 33 narrow views beat one wide one.</b> The single model's network cost {planner['default']:.0f}, against the colony's {colony['default']:.0f}, which is {round(100 * (planner['default'] / colony['default'] - 1))}% more. It used a little less tube ({times(pl_scores['TL_MST'])} against {times(local['scores']['TL_MST'])} times the shortest network), but trips between cities were {round(100 * (pl_scores['MD_MST'] / local['scores']['MD_MST'] - 1))}% longer, and after a single break every city was still joined in only {per100(pl_scores['FT'])} cases in 100, against {per100(local['scores']['FT'])} for the colony.</p>
  <p>I also gave both of them two harder versions of the job, to see whether the whole view helps when the job takes planning ahead.</p>
  <div class="rules">
    <div class="rule"><span class="n">1</span><span><b>Survive any single break.</b>
      <small>Both were told the network must keep every city reachable if any one tube fails. That needs spare routes, so it costs more tube.</small></span></div>
    <div class="rule"><span class="n">2</span><span><b>Food moves mid-run.</b>
      <small>At round 15, Tokyo stops being the biggest food source. Takasaki, at the top left of the map, gets 20 times as much food as any other city. Nobody is told: the change shows only in the flows. A network grown around Tokyo has to rebuild toward Takasaki. Exhibit D looks at this task closely.</small></span></div>
  </div>
  <div class="leaders">
    <div class="row"><span>The main task</span><span class="v"><span class="nw">colony {colony['default']:.0f}</span> · <span class="nw">one model {planner['default']:.0f}</span></span></div>
    <div class="row"><span>Survive any single break</span><span class="v"><span class="nw">colony {colony['tolerant']:.0f}</span> · <span class="nw">one model {planner['tolerant']:.0f}</span></span></div>
    <div class="row"><span>Food moves mid-run</span><span class="v"><span class="nw">colony {colony['moving']:.0f}{", a city cut off" if moving_cut else ""}</span> · <span class="nw">one model {planner['moving']:.0f}</span></span></div>
  </div>
  <p class="foot">Total cost: the material in every tube plus the work of pumping the food. Lower is better. Every colony here is all AI agents.</p>
  <p><b>The whole view did not help.</b> On the break task, the single model's network cost {planner['tolerant']:,.0f} against the colony's {colony['tolerant']:.0f}. Neither fully met that goal: a single break would still cut a city off in {100 - int(per100(tol_scores['FT']))} cases in 100 for the colony and {100 - int(per100(tol_pl_scores['FT']))} for the single model. When the food moved, the colony ended cheaper, but in round {moving_cut_round} it let a city's last tube die, which the single model did not. So that task is no clean win for either. These are single runs, so this is a first look, not a count.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p6"><div class="inner">
  {cap("Exhibit D:", "tasks built to beat the simple rule", f"Claude Haiku 5.5 · {half['n'] + bands['all_ai']['n']} colonies when the food moves · {money(mv['usd'])}")}
  <p>The slime mold's rule has a weakness. Once it settles, it stays settled. If the biggest food source moves to a new city, a rule-grown network keeps its old shape and pays for it. A fresh network built for the new food would cost {s5['rule_fresh']:.0f}. The settled one costs {s5['rule_locked']:.0f}. Could AI agents, who can reason about a change, do better?</p>
  <p>I ran 10 colonies that were half AI agents and half rule cities, and 10 that were all AI agents. At round 15, Takasaki became the biggest food source by far, as in Exhibit C, and nobody was told. To know what luck alone does, I also ran 100 colonies in which the AI agents were replaced by the rule plus random noise.</p>
  {maps("Two half-AI colonies. At round 15 Takasaki, at the top left, becomes the biggest food source, and nobody is told. Left, a colony that still had the short tube into Takasaki: it rebuilt cheaply. Right, one that had let that tube die a few rounds earlier: it stayed expensive.", ("batch-kept", "Short tube kept", "Animated map: a colony that kept the short tube into Takasaki rebuilds cheaply after the food moves."), ("batch-lost", "Short tube lost", "Animated map: a colony that lost the short tube into Takasaki stays expensive after the food moves."))}
  <p><b>They did better than luck, but not by the margin I set in advance.</b> Half-AI colonies reached the noisy colonies' best tenth in {half['<=778.3']} of {half['n']} runs, where the noisy ones did in {noisy['<=778.3']} of {noisy['n']}. By the rule I set before the runs, they needed {half['n'] // 2 + 1}. The all-AI colonies did worse than the noisy ones.</p>
  <p>One short tube into Takasaki decided most outcomes, AI or noise. Colonies that still had it when the food moved ended cheap. Colonies that had let it die ended expensive. The AI colonies kept it no more often than chance did ({kept['kept_alive_to_15']} of {kept['runs']}, against {noisy_kept['kept_alive_to_15']} of {noisy_kept['runs']}). Where they had it, they made better use of it: {kept['kept_and_le_778_3']} of {kept['kept_alive_to_15']} reached the best tenth, against {noisy_kept['kept_and_le_778_3']} of {noisy_kept['kept_alive_to_15']}.</p>
  <p class="foot">The goal of surviving any single break went the same way. The AI colony paid for more tube and got less protection than the rule can reach. Details are on the record page.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p7"><div class="inner">
  {cap("Exhibit E:", "can they build on each other?", f"Claude Haiku 5.5 · two tests · {money(sum(v['usd'] for v in tw['chain'].values()) + sum(v['usd'] for v in br.values()))}")}
  <p>Everything above, each city could have done alone, reacting to its own tubes. That is how the slime mold works too. The harder question is whether AI agents can do something no single agent's view explains: build on what the others did. I tried two tasks for that, and both failed in the same way.</p>
  <p><b>The first task:</b> new food far to the north, reachable only along a line of four new tubes, worthless until all four exist. Every new place could build its own tube whatever its neighbour did, and in the first round, every one did. The line was finished before anyone could see anyone else.</p>
  <p><b>The second task:</b> nine new places on three branches, with food at the end of only one. Only the place with the food is told. A tube between two places is built only if both ask for it, and asking costs material whether or not the tube gets built. A scripted relay, where each place asks only once the place beyond it has asked, finds the food by round {relay['first_joined_round']} with nothing wasted. So the board can carry the knowledge.</p>
  {maps("The three new branches north of the old cities, food at the end of the middle one. Left, the scripted relay, no AI: each place asks once the place beyond it has, so only the food's branch is built, by round 3. Right, AI places that cannot see their neighbours: every branch is built in round 1. A new tube grows in green; one that leads to no food turns red and stays red.", ("branch-relay", "Scripted relay", "Animated map: a scripted relay builds only the branch that leads to the food."), ("branch-smoke", "AI places", "Animated map: AI places build tubes on every branch in the first round."), sec=0.9, read={"city": 33, "chips": [(33, "33, first on branch 1"), (35, "35, far end of branch 1"), (36, "36, first on branch 2"), (38, "38, the food")], "notes": {"branch-relay": "Scripted places, no AI. Each asks for a tube once the place beyond it has asked, so there is no message to show."}})}
  <p><b>The AI agents did not wait for the board.</b> In the first round, before any place could see what another asked, the places made {br['blind']['round1_asks']} of the {br['blind']['round1_possible']} possible asks when they could not see their neighbours, and {br['see']['round1_asks']} of {br['see']['round1_possible']} when they could. Their reasons were the same each time: the food might be on my branch, and asking is cheap insurance. Every branch got built at once, so there was nothing left for the board to pass along.</p>
  <p>One likely reason is that the agents are copies of one model. Each can guess what the others will do, so none needs to look. I stopped both tests after their first small runs instead of paying for batches that would have shown the same thing again.</p>
  <p class="foot">Two of the places without food also asked, reasoning that the food might be theirs, although they had been told they had none. That was a fault in my wording.</p>
</div></section>""")

    out.append("""<section class="panel" id="p8"><div class="inner">
  <span class="eyebrow">What this says about Marcus</span>
  <h2>The board carried the signal, and the signal made the network</h2>
  <div class="rules">
    <div class="rule"><span class="n">1</span><span><b>A shared board was enough for 33 AI agents to grow a working network.</b>
      <small>They never exchanged a message. Each saw only its own tubes, and together they grew almost exactly the network the slime mold's rule grows. No random network of the same size matched it on all three measures.</small></span></div>
    <div class="rule"><span class="n">2</span><span><b>The board has to tell the truth.</b>
      <small>Same agents, same instructions. With true flows on the board they built a sound network. With the flows scrambled they cut a city off.</small></span></div>
    <div class="rule"><span class="n">3</span><span><b>Many narrow views did better than one wide one.</b>
      <small>One copy of the model, seeing the whole map, built a worse network than 33 copies each seeing a corner of it, on two tasks of three. On the third, the colony was cheaper but cut a city off.</small></span></div>
    <div class="rule"><span class="n">4</span><span><b>Reacting well is not the same as working together.</b>
      <small>Every result here is each agent responding sensibly to its own corner of the board. When a task needed agents to wait for one another, they guessed instead. Tests of teamwork have to stop that shortcut first.</small></span></div>
    <div class="rule"><span class="n">5</span><span><b>The record said why.</b>
      <small>Every choice was a mark on the board, and every agent's reason for it is kept word for word in the run's record of model calls. The reasons were kept beside the board, not on it. The readers on this page put each choice and its reason side by side, and that is how each failure on this page was found and explained.</small></span></div>
  </div>
  <p>If you run AI agents as a team, check what the board tells each one. Agents act on the signal you give them. A false signal leads them wrong just as reliably as a true one leads them right.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p9"><div class="inner">
  <span class="eyebrow">What this does not show</span>
  <h2>The limits, plainly</h2>
  <p><b>It is a simulation.</b> The tubes, the flows and the costs follow the paper's rule, not a living mold, and the cities sit where the paper's figure draws them.</p>
  <p><b>Most colonies ran once.</b> Exhibits A to C are single runs of each setting, so they are a first look. Only the moving-food colonies were counted in a batch, against a rule set before they ran.</p>
  <p><b>It is one model and one set of instructions.</b> All the agents were Claude Haiku 5.5. Different wording, or a different model, could change every AI result on this page.</p>
  <p><b>No teamwork was shown.</b> The two tests built for it stopped early, because the agents never waited for the board. That is a finding about these agents and these tests, not proof that it cannot be done.</p>
  <p><b>The board slowed as it filled.</b> In this version of Marcus a read gets slower the more is written on the board (<a href="https://github.com/painted-porch/marcus/issues/1028" target="_blank" rel="noopener">issue #1028</a>). It changed the time the runs took, not their results.</p>
  <div class="cta">
    <div class="links">
      <a class="plink go" href="record.html">The record: every run and its cost →</a>
      <a class="plink" href="../piano-movers/">Piano Movers →</a>
      <a class="plink" href="../the-first-pellet/">The First Pellet →</a>
      <a class="plink" href="https://github.com/painted-porch/slime-mould" target="_blank" rel="noopener">The code ↗</a>
      <a class="plink" href="https://github.com/painted-porch/marcus" target="_blank" rel="noopener">Marcus on GitHub ↗</a>
    </div>
    <p class="foot" style="margin-top:14px">The animated maps replay each run's own record of every round; the flows and costs on them are recomputed from it. Coastline: Natural Earth. The models are Anthropic's Claude Haiku 5.5 and, in price checks only, Claude Sonnet 5.5, called through the public API as shipped. Anthropic took no part in this work, and nothing here implies its endorsement. All the model calls behind this page cost {money(f['spend']['total'])} together. Contact: <a href="mailto:info@graylabs.ai">info@graylabs.ai</a>.</p>
  </div>
</div></section>""")
    return "\n\n".join(out)


#: The page's own additions to the house layout.
EXTRA_CSS = """
  .leaders .nw{white-space:nowrap;}
  .leaders .v.ok{color:var(--green);} .leaders .v.no{color:var(--red);}
  .draft{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:0 0 18px;background:var(--panel);}
  .credit{font-family:var(--mono);font-size:12.5px;color:var(--mute);line-height:1.45;margin-top:14px;}
  .nm-set{margin:20px 0 8px;}
  .nm-grid{display:grid;gap:10px;} .nm-grid.n2{grid-template-columns:1fr 1fr;}
  @media (max-width:600px){ .nm-grid.n2{grid-template-columns:1fr;} }
  .nm{margin:0;background:#1d2326;border-radius:4px;overflow:hidden;}
  .nm-head{display:flex;flex-direction:column;gap:3px;padding:10px 12px 8px;font-family:var(--mono);}
  .nm-title{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#f4f1e8;font-weight:700;}
  .nm-stat{font-size:12.5px;color:#b9c0c2;min-height:1.45em;line-height:1.45;font-variant-numeric:tabular-nums;}
  .nm-stat b{font-weight:700;} .nm-stat .no{color:#ef6a52;} .nm-stat .ok{color:#7fd18b;}
  .nm-stage{width:100%;} .nm-stage canvas{display:block;width:100%;}
  .nm-ctrl{display:flex;align-items:center;gap:12px;margin-top:8px;font-family:var(--mono);font-size:13px;color:var(--mute);}
  .nm-play{font-family:var(--mono);font-size:13px;min-width:76px;padding:7px 12px;border:1px solid var(--ink);background:var(--panel);color:var(--ink);border-radius:3px;cursor:pointer;}
  .nm-step{font-family:var(--mono);font-size:13px;padding:7px 10px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:3px;cursor:pointer;white-space:nowrap;}
  .nm-play:focus-visible,.nm-range:focus-visible,.nm-step:focus-visible{outline:2px solid var(--red);outline-offset:2px;}
  @media (max-width:600px){ .nm-ctrl{flex-wrap:wrap;gap:8px;} .nm-range{flex-basis:100%;order:5;} }
  .nm-range{flex:1;min-width:0;accent-color:var(--red);}
  .nm-round{white-space:nowrap;font-variant-numeric:tabular-nums;}
  .nm-cap{font-family:var(--mono);font-size:12.5px;color:var(--mute);line-height:1.5;margin:8px 0 0;}
  .problem .nm-set{margin:16px 0 14px;}
  .nm-read{margin-top:14px;border-top:1px solid var(--line);padding-top:12px;}
  .nm-pick{display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;font-family:var(--mono);font-size:12.5px;color:var(--mute);}
  .nm-pick-l{color:var(--ink);font-weight:700;letter-spacing:.06em;text-transform:uppercase;}
  .nm-chip{font-family:var(--mono);font-size:12.5px;padding:5px 9px;border:1px solid var(--line2,var(--line));background:var(--panel);color:var(--ink);border-radius:3px;cursor:pointer;}
  .nm-chip[aria-pressed="true"]{background:var(--ink);color:var(--bg);border-color:var(--ink);}
  .nm-chip:focus-visible{outline:2px solid var(--red);outline-offset:2px;}
  .nm-read-head{font-family:var(--sans);font-size:17px;font-weight:600;color:var(--ink);margin:12px 0 8px;}
  .nm-cols{display:grid;gap:10px;} .nm-cols.n2{grid-template-columns:1fr 1fr;}
  @media (max-width:600px){ .nm-cols.n2{grid-template-columns:1fr;} }
  .nm-col{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:10px 12px;min-width:0;}
  .nm-col-t{font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute);margin-bottom:6px;}
  .nm-k{font-family:var(--mono);font-size:11.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--red);margin:8px 0 4px;}
  .nm-col pre{font-family:var(--mono);font-size:12.5px;line-height:1.5;color:var(--ink);white-space:pre-wrap;word-break:break-word;margin:0;}
  .nm-col pre .ln{border-radius:2px;cursor:default;} .nm-col pre .ln:hover,.nm-col pre .ln.on{background:rgba(234,182,44,.35);}
  .nm-col pre.nm-answer{color:var(--body);}
  .nm-cols.n1 .nm-col-t{display:none;}
  .nm-cut{font-family:var(--sans);font-size:15px;line-height:1.45;color:var(--red);margin:2px 0 6px;}
  .nm-note{font-family:var(--mono);font-size:12.5px;line-height:1.5;color:var(--mute);margin:0;}
  .tw{overflow-x:auto;margin:18px -4px 0;padding:0 4px 6px;}
  .tw table{border-collapse:collapse;font-family:var(--mono);font-size:13px;min-width:100%;}
  .tw th,.tw td{border-bottom:1px dotted rgba(32,28,22,.34);padding:8px 10px;text-align:right;}
  .tw th:first-child,.tw td:first-child{text-align:left;font-family:var(--sans);font-size:15px;color:var(--body);}
  .tw thead th{border-bottom:1px solid var(--ink);font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute);font-weight:400;vertical-align:bottom;}
  .tw thead th small{text-transform:none;letter-spacing:0;font-size:11px;}
  .tw tr.hi td{color:var(--ink);font-weight:700;} .tw td.no{color:var(--red);text-align:left;}
  .leaders .row > span:first-child{white-space:normal;margin-right:14px;} .leaders .row .v{text-align:right;}
  @media (max-width:640px){ .leaders .row .v{text-align:left;} }
"""
