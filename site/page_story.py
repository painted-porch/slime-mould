"""
The story page of the slime mould study: its panels, rendered from ``facts.gather()``.
"""

from __future__ import annotations

import html
from typing import Any

#: The headline, in two parts: the claim, then the turn (drawn in the accent).
HEADLINE = ("Can AI agents be as smart as a slime mould?",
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


def video(stem: str, label: str, caption: str) -> str:
    """A time lapse from the study's own runs, with its poster and a caption."""
    return (f'<figure class="clip"><video controls muted playsinline preload="none" poster="media/{stem}.jpg" '
            f'aria-label="{html.escape(label)}"><source src="media/{stem}.mp4" type="video/mp4"></video>'
            f'<figcaption>{caption}</figcaption></figure>')


def cap(title: str, sub: str, meta: str) -> str:
    """An exhibit's heading."""
    return (f'<div class="record-cap"><span class="rc-title"><b>{title}</b> {sub}</span>'
            f'<span class="rc-meta">{meta}</span></div>')


def scores_table(rows: list[tuple[str, dict[str, Any] | None, int | None, str]]) -> str:
    """Networks side by side on the paper's three measures, in plain words."""
    head = ("<tr><th>Network</th><th>Tubes</th><th>Tube length<br><small>× the shortest network</small></th>"
            "<th>Average trip<br><small>× along the shortest</small></th>"
            "<th>Survives one break<br><small>in every 100 places</small></th></tr>")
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
              "moving": s5["moving-mixed"]["cost"]}
    bands, tube = mv["bands"], mv["tube"]
    half, noisy = bands["mixed"], bands["noisy_half"]
    kept, noisy_kept = tube["AI half (batch)"], tube["noisy half"]
    br, relay = tw["branch"], tw["relay"]
    cut_city = shuffled["cut_off"][0] if shuffled["cut_off"] else "a city"
    out = []

    out.append(f"""<section class="panel" id="p0"><div class="inner">
  <div class="mh-block">
    <div class="mh"><span class="mh-brand">Slime Mould</span><span class="mh-file">File № 7 · Dec 2026</span></div>
    <div class="rule-strong" style="margin-top:9px"></div><div class="rule-hair"></div>
  </div>
  __DRAFT__
  <span class="eyebrow">An experiment, with every run on the record</span>
  <h1>{HEADLINE[0]} <span class="grad">{HEADLINE[1]}</span></h1>
  <p class="standfirst">Marcus is open-source software for running AI agents as a team. The agents never message each other. They share one board, read what is on it, and write down what they decide. This page puts that to a test a single-celled organism passes: growing a transport network between cities, with nobody in charge.</p>
  <p class="byline">By Lawrence Gray, PhD, Gray Labs, who built Marcus. The slime mould experiment and its rule come from a 2010 study by Atsushi Tero, Toshiyuki Nakagaki and colleagues, published in <i>Science</i>. Its authors took no part in this work, and nothing here implies their endorsement. Every run on this page left a record, and <a href="record.html">the record page</a> lists each one with what it cost.</p>
  <div class="problem">
    <span class="ledg-tag">33 AI agents · 33 cities · 75 possible tubes</span>
    <div class="ledg-sub"><b>Picture a map of the cities around Tokyo, with a possible tube between every pair of neighbours.</b> Each city is run by an AI agent, which is one copy of an AI model making its own choices. Each round, an agent sees only its own tubes and how much food flowed through each. It chooses how thick each one should be. A thick tube moves food easily but costs material. A tube that both of its cities let go dies. Nobody can talk, and nobody sees the whole map.</div>
    <div class="ledg-stat"><span class="ledg-num green">{local['shared']} of {s4['rule_tubes']}</span><span class="ledg-cap">tubes of the slime mould's own network were the ones the AI agents kept. Their network used less tube than Tokyo's railways and gave trips about as short.</span></div>
    <div class="ledg-sub">Then I scrambled what the board told them about the flows, and changed nothing else. The same agents kept {shuffled['tubes']} tubes and cut {html.escape(cut_city)} off from everything. Whatever the agents knew, the network came from what the board told them.</div>
    <div class="ledg-sub"><b>Smarter would take teamwork, and that is where they stopped.</b> I set two tests of whether the agents could build on one another's work through the board. They never waited for it. In the first round, nearly every agent asked for every tube at once.</div>
  </div>
</div></section>""")

    out.append("""<section class="panel" id="p1"><div class="inner">
  <span class="eyebrow">The real experiment</span>
  <h2>A slime mould, oat flakes, and a map of Tokyo</h2>
  <p><i>Physarum polycephalum</i> is a slime mould: one cell, with no brain, that spreads as a web of tubes and pumps food through them. In 2010 Atsushi Tero and colleagues put oat flakes on a wet dish at 36 spots laid out like the cities around Tokyo, and let the mould spread among them. Bright light keeps it away, so they lit the areas standing for mountains, sea and lakes.</p>
  <p>Within about 26 hours the mould had linked the oat flakes with a network of tubes. The authors compared it with the real railways around Tokyo on three things: how much track it takes, how direct the trips are, and how well it survives a break. The mould's networks came out comparable to the railways on all three.</p>
  <p>They also wrote down a rule that grows the same kind of network: a tube that carries more flow grows thicker, and one that carries little shrinks away. No part of the mould sees the whole network. Each tube responds only to what flows through it.</p>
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
  <p>First I checked that the board itself changes nothing. With the slime mould's rule in place of AI agents, all {b3['identical']} rounds came out identical, to the last digit, to the same rounds played without a board. That took {b3['calls']:,} board calls, none failed. So any difference an AI makes comes from the AI, not from the board.</p>
  <p>This is everything an AI agent is told once. Each round, a message with its own tubes and their numbers follows it.</p>
  <div class="typed">{prompt}</div>
  <p class="foot">The agents are Claude Haiku 5.5, thinking before each answer unless a section says otherwise. Each colony ran for 30 rounds.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p3"><div class="inner">
  {cap("Exhibit A:", "AI agents that each see only their own tubes", f"Claude Haiku 5.5 · 30 rounds · {money(local['usd'])}")}
  <p>Here is the colony of AI agents, round by round. Thick, bright tubes carry the most food. Tubes fade as both their cities let them go.</p>
  {video("ai-local", "Time lapse: AI agents each seeing only their own tubes grow a network between the cities around Tokyo.", "Thirty-three AI agents, each seeing only its own tubes. The number of tubes stops falling at round 21.")}
  {scores_table([("AI agents, own tubes only", local["scores"], local["tubes"], "hi"), ("The slime mould's rule", rule, b3["tubes"], ""), ("A real slime mould (from the paper)", slime, None, ""), ("Tokyo's railways (from the paper)", rail, None, "")])}
  <p><b>The AI agents grew almost exactly the slime mould's network.</b> They kept {local['tubes']} tubes, {local['shared']} of them the same as the rule's. Their network takes about a quarter less tube than the railways and gives trips about as short. It is weaker against a break: like the real slime mould, it has fewer spare routes than the railways.</p>
  <p>I also drew 2,000 random networks with the same number of tubes. Not one was as good as the AI agents' network on all three measures, and none was cheaper or gave shorter trips.</p>
  <p>Nobody told the agents the slime mould's rule. They worked toward it from the numbers on the board: a city made its busiest tubes the thickest, round after round.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p4"><div class="inner">
  {cap("Exhibit B:", "scramble the board", f"Claude Haiku 5.5 · four checks · {money(shuffled['usd'] + ablation['usd'] + voting['usd'] + nothink['usd'])}")}
  <p>Maybe the agents simply know this experiment. It is famous, and a model trained on the internet may have read about it. So I ran four checks, changing one thing each time.</p>
  {video("ai-shuffled", "Time lapse: the same AI agents shown scrambled flows keep too many tubes and leave one city cut off.", "The same agents, shown each tube's numbers shuffled among the tubes. Most tubes still change every round at the end, and " + html.escape(cut_city) + " is cut off.")}
  <div class="leaders">
    <div class="row"><span>Flows scrambled on the board</span><span class="v no">{shuffled['tubes']} tubes, {html.escape(cut_city)} cut off</span></div>
    <div class="row"><span>No words about slime, food, Tokyo or cities</span><span class="v ok">{ablation['tubes']} tubes, {ablation['shared']} of them the rule's</span></div>
    <div class="row"><span>One choice each, no rounds, no flows</span><span class="v">all {voting['tubes']} tubes kept</span></div>
    <div class="row"><span>Thinking turned off</span><span class="v">{nothink['tubes']} tubes kept</span></div>
  </div>
  <p><b>The network came from what the board told them.</b> With each tube's numbers swapped among the tubes, the same agents kept {shuffled['tubes']} tubes and left {html.escape(cut_city)} with none. With the words "slime mould", "food", "Tokyo" and "cities" taken out, so the agents were only managing nodes and links, they grew the same network. Choosing once, with nothing to react to, they kept everything.</p>
  <p>Thinking mattered too. With thinking turned off, the agents barely pruned anything.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p5"><div class="inner">
  {cap("Exhibit C:", "one model that sees the whole map", f"Claude Haiku 5.5 · three tasks · {money(sum(s5[f'{t}-planner-on']['usd'] for t in planner))}")}
  <p>If no agent sees the whole map, would one agent that sees all of it do better? I gave a single copy of the same model the whole map, every tube and every flow, and let it set every tube itself, with thinking on.</p>
  {video("planner", "Time lapse: one AI model that sees the whole map cuts too many tubes and leaves long trips.", "One model setting every tube from the whole map. It cuts hard and leaves long detours.")}
  <div class="leaders">
    <div class="row"><span>Grow the network</span><span class="v"><span class="nw">colony {colony['default']:.0f}</span> · <span class="nw">one model {planner['default']:.0f}</span></span></div>
    <div class="row"><span>Also survive any single break</span><span class="v"><span class="nw">colony {colony['tolerant']:.0f}</span> · <span class="nw">one model {planner['tolerant']:.0f}</span></span></div>
    <div class="row"><span>Food moves mid-run</span><span class="v"><span class="nw">colony {colony['moving']:.0f}</span> · <span class="nw">one model {planner['moving']:.0f}</span></span></div>
  </div>
  <p class="foot">Total cost: the material in every tube plus the work of pumping the food. Lower is better. On the food-moves task the colony shown is half AI and half rule, the best colony of that task in these runs.</p>
  <p><b>Thirty-three narrow views beat one wide one, on all three tasks.</b> The single model cut too many tubes and left long detours between cities. These are single runs, so this is a first look, not a count.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p6"><div class="inner">
  {cap("Exhibit D:", "tasks built to beat the simple rule", f"Claude Haiku 5.5 · {half['n'] + bands['all_ai']['n']} colonies when the food moves · {money(mv['usd'])}")}
  <p>The slime mould's rule has a weakness. Once it settles, it stays settled. If most of the food moves to a new city, a rule-grown network keeps its old shape and pays for it. A fresh network built for the new food would cost {s5['rule_fresh']:.0f}. The settled one costs {s5['rule_locked']:.0f}. Could AI agents, who can reason about a change, do better?</p>
  <p>I ran 10 colonies that were half AI agents and half rule cities, and 10 that were all AI agents. Midway through, most of the food moved to Takasaki, and nobody was told. To know what luck alone does, I also ran 100 colonies in which the AI agents were replaced by the rule plus random noise.</p>
  <div class="reals">
    <div class="col">{video("batch-kept", "Time lapse: a half-AI colony that still had the short tube into Takasaki when the food moved.", "A half-AI colony that still had the short tube into Takasaki when the food moved. It rebuilt cheaply.")}</div>
    <div class="col">{video("batch-lost", "Time lapse: a half-AI colony that had let the short tube into Takasaki die before the food moved.", "One that had let that tube die a few rounds earlier. It stayed expensive.")}</div>
  </div>
  <p><b>They did better than luck, but not by the margin I set in advance.</b> Half-AI colonies reached the noisy colonies' best tenth in {half['<=778.3']} of {half['n']} runs, where the noisy ones did in {noisy['<=778.3']} of {noisy['n']}. By the rule I set before the runs, they needed {half['n'] // 2 + 1}. The all-AI colonies did worse than the noisy ones.</p>
  <p>One short tube into Takasaki decided most outcomes, AI or noise. Colonies that still had it when the food moved ended cheap. Colonies that had let it die ended expensive. The AI colonies kept it no more often than chance did ({kept['kept_alive_to_15']} of {kept['runs']}, against {noisy_kept['kept_alive_to_15']} of {noisy_kept['runs']}). Where they had it, they made better use of it: {kept['kept_and_le_778_3']} of {kept['kept_alive_to_15']} reached the best tenth, against {noisy_kept['kept_and_le_778_3']} of {noisy_kept['kept_alive_to_15']}.</p>
  <p class="foot">The goal of surviving any single break went the same way. The AI colony paid for more tube and got less protection than the rule can reach. Details are on the record page.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p7"><div class="inner">
  {cap("Exhibit E:", "can they build on each other?", f"Claude Haiku 5.5 · two tests · {money(sum(v['usd'] for v in tw['chain'].values()) + sum(v['usd'] for v in br.values()))}")}
  <p>Everything above, each city could have done alone, reacting to its own tubes. That is how the slime mould works too. The harder question is whether AI agents can do something no single agent's view explains: build on what the others did. I tried two tasks for that, and both failed in the same way.</p>
  <p><b>The first task:</b> new food far to the north, reachable only along a line of four new tubes, worthless until all four exist. Every new place could build its own tube whatever its neighbour did, and in the first round, every one did. The line was finished before anyone could see anyone else.</p>
  <p><b>The second task:</b> nine new places on three branches, with food at the end of only one. Only the place with the food is told. A tube between two places is built only if both ask for it, and asking costs material whether or not the tube gets built. A scripted relay, where each place asks only once the place beyond it has asked, finds the food by round {relay['first_joined_round']} with nothing wasted. So the board can carry the knowledge.</p>
  <div class="reals">
    <div class="col">{video("branch-relay", "Time lapse: a scripted relay builds only the branch that leads to the food.", "The scripted relay, no AI: each place asks once the place beyond it has. Only the food's branch is built.")}</div>
    <div class="col">{video("branch-smoke", "Time lapse: AI places ask for every tube on every branch in the first round.", "AI places that cannot see their neighbours. Every branch is built in round 1.")}</div>
  </div>
  <p><b>The AI agents did not wait for the board.</b> In the first round, before any place could see what another asked, the places made {br['blind']['round1_asks']} of the {br['blind']['round1_possible']} possible asks when they could not see their neighbours, and {br['see']['round1_asks']} of {br['see']['round1_possible']} when they could. Their reasons were the same each time: the food might be on my branch, and asking is cheap insurance. Every branch got built at once, so there was nothing left for the board to pass along.</p>
  <p>Part of the trouble is that the agents are copies of one model. Each can guess what the others will do, so none needs to look. I stopped both tests after their first small runs instead of paying for batches that would have shown the same thing again.</p>
  <p class="foot">Two of the places without food also asked, reasoning that the food might be theirs, although they had been told they had none. That was a fault in my wording.</p>
</div></section>""")

    out.append("""<section class="panel" id="p8"><div class="inner">
  <span class="eyebrow">What this says about Marcus</span>
  <h2>The board carried the signal, and the signal made the network</h2>
  <div class="rules">
    <div class="rule"><span class="n">1</span><span><b>A shared board was enough for 33 AI agents to grow a working network.</b>
      <small>They never exchanged a message. Each saw only its own tubes, and together they grew the network a slime mould grows. No random network of the same size matched it on all three measures.</small></span></div>
    <div class="rule"><span class="n">2</span><span><b>The board has to tell the truth.</b>
      <small>Same agents, same instructions. With true flows on the board they built a sound network. With the flows scrambled they cut a city off.</small></span></div>
    <div class="rule"><span class="n">3</span><span><b>Many narrow views did better than one wide one.</b>
      <small>One copy of the model, seeing the whole map, built a worse network than 33 copies each seeing a corner of it.</small></span></div>
    <div class="rule"><span class="n">4</span><span><b>Reacting well is not the same as working together.</b>
      <small>Every result here is each agent responding sensibly to its own corner of the board. When a task needed agents to wait for one another, they guessed instead. Tests of teamwork have to stop that shortcut first.</small></span></div>
    <div class="rule"><span class="n">5</span><span><b>The board said why.</b>
      <small>Every choice was a line on the board with its reason beside it. That is how each failure on this page was found and explained.</small></span></div>
  </div>
  <p>If you run AI agents as a team, check what the board tells each one. Agents act on the signal you give them. A false signal leads them wrong just as reliably as a true one leads them right.</p>
</div></section>""")

    out.append(f"""<section class="panel" id="p9"><div class="inner">
  <span class="eyebrow">What this does not show</span>
  <h2>The limits, plainly</h2>
  <p><b>It is a simulation.</b> The tubes, the flows and the costs follow the paper's rule, not a living mould, and the cities sit where the paper's figure draws them.</p>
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
    <p class="foot" style="margin-top:14px">The time lapses are drawn from each run's own record of every round. Coastline: Natural Earth. The models are Anthropic's Claude Haiku 5.5 and, in price checks only, Claude Sonnet 5.5, called through the public API as shipped. Anthropic took no part in this work, and nothing here implies its endorsement. All the model calls behind this page cost {money(f['spend']['total'])} together. Contact: <a href="mailto:info@graylabs.ai">info@graylabs.ai</a>.</p>
  </div>
</div></section>""")
    return "\n\n".join(out)


#: The page's own additions to the house layout.
EXTRA_CSS = """
  .leaders .nw{white-space:nowrap;}
  .leaders .v.ok{color:var(--green);} .leaders .v.no{color:var(--red);}
  .draft{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:0 0 18px;background:var(--panel);}
  .credit{font-family:var(--mono);font-size:12.5px;color:var(--mute);line-height:1.45;margin-top:14px;}
  .clip{margin:18px 0 6px;}
  .clip video{display:block;width:100%;height:auto;aspect-ratio:1080/1320;background:#1b2023;border:1px solid var(--line);}
  .clip figcaption{font-family:var(--mono);font-size:12.5px;color:var(--mute);line-height:1.45;margin-top:6px;}
  .reals{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0 6px;align-items:start;}
  .reals .clip{margin:0;}
  @media (max-width:560px){ .reals{grid-template-columns:1fr;} }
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
