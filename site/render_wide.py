"""
Render the story page's animated maps widescreen: a 1920x1080 video, or a still at any scale for print.

The maps are drawn by the page's own animator (``anim.js``) from the same run data (``anim_data.gather()``), held
at one moment per frame, so a video is the page's animation frame for frame and a still matches the page exactly.
Headless Chrome photographs each frame and ffmpeg joins them.

Usage, from the repository root::

    .venv/bin/python site/render_wide.py --list
    .venv/bin/python site/render_wide.py true-vs-scrambled --out OUT.mp4
    .venv/bin/python site/render_wide.py true-vs-scrambled --still 30 --scale 3 --out OUT.png
    .venv/bin/python site/render_wide.py one-agent --out OUT.mp4          # Tokyo's own messages, slowed down

``--bare`` drops the heading and footer (for a paper figure); ``--title``/``--subtitle`` replace the scene's text.
The run data is read once into ``--cache`` (default ``~/marcus-experiments/slime-mould/wide/maps.json``).
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
CACHE = Path.home() / "marcus-experiments/slime-mould/wide/maps.json"
START_HOLD, END_HOLD = 1.2, 4.0  # as in anim.js

#: Each scene: the runs side by side (run, heading over its map), the text, seconds per round, a reader if any.
SCENES: dict[str, dict[str, Any]] = {
    "colony": {
        "maps": [("ai-local", "33 AI agents, one per city")],
        "title": "33 AI agents grow a network, with no one in charge",
        "subtitle": "Each agent runs one city around Tokyo. It sees only its own tubes on a shared Marcus board and "
                    "chooses how thick to keep them. Nobody can talk. The moving dots are food; a tube flashes red "
                    "as it dies.",
    },
    "colony-vs-rule": {
        "maps": [("ai-local", "33 AI agents"), ("rule", "The slime mold's rule")],
        "title": "The AI agents grow almost exactly the slime mold's network",
        "subtitle": "Left, 33 AI agents, each seeing only its own tubes. Right, the slime mold's rule playing the "
                    "same 30 rounds through the same board. 37 of the rule's 39 tubes are the ones the agents kept.",
    },
    "true-vs-scrambled": {
        "maps": [("ai-local", "True flows on the board"), ("ai-shuffled", "Flows scrambled")],
        "title": "Scramble what the board says, and the same agents cut a city off",
        "subtitle": "Same agents, same instructions. Right, the flow and pumping work beside each tube belong to a "
                    "random other tube, shuffled every round. Watch Tateyama, at the bottom of the peninsula.",
    },
    "colony-vs-planner": {
        "maps": [("ai-local", "33 narrow views"), ("planner", "One model, whole map")],
        "title": "Thirty-three narrow views beat one model that sees everything",
        "subtitle": "Left, the colony, each agent seeing its own corner. Right, one copy of the same model setting "
                    "every tube from the whole map. It keeps a lean network but leaves long detours: cost 803 "
                    "against 718.",
    },
    "food-moves": {
        "maps": [("batch-kept", "Short tube kept"), ("batch-lost", "Short tube lost")],
        "title": "When the food moves, one short tube decides the outcome",
        "subtitle": "Two colonies, half AI and half rule. At round 15 Takasaki, top left, gets 20 times as much "
                    "food as any other city, and nobody is told. Left kept the short tube into Takasaki and rebuilt "
                    "cheaply; right had let it die.",
    },
    "branch": {
        "maps": [("branch-relay", "Scripted relay, no AI"), ("branch-smoke", "AI places")],
        "title": "The AI agents never waited for the board",
        "subtitle": "Food at the end of one of three new branches, known only to the place beside it. Left, a "
                    "scripted relay asks only after the place beyond it has, and builds one branch. Right, AI "
                    "places ask for every branch in round 1. Red tubes lead to no food.",
        "sec": 0.9,
    },
    "one-agent": {
        "maps": [("ai-local", "What Tokyo's agent sees")],
        "title": "What one agent pulls off the board",
        "subtitle": "Each round Tokyo's agent reads one message about its own five tubes, and writes back a "
                    "thickness for each and why. That is all it ever sees.",
        "reader": {"city": 15}, "sec": 4.0, "upto": 8,
    },
}

CSS = """
:root{--bg:#14181a;--ink:#f4f1e8;--mute:#a7aeb0;--red:#ef6a52;--panel:#1d2326;--line:#38423f;--body:#dcd6c8;
  --mono:Menlo,ui-monospace,monospace;--sans:Georgia,'Times New Roman',serif;}
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:var(--bg);color:var(--ink);font-family:var(--sans);}
.frame{position:absolute;inset:0;padding:44px 64px 30px;box-sizing:border-box;display:flex;flex-direction:column;}
h1{font-size:46px;line-height:1.1;margin:0;font-weight:600;}
.sub{font-size:23px;line-height:1.38;color:var(--mute);margin:12px 0 20px;max-width:1750px;}
.stage{flex:1;min-height:0;display:flex;gap:34px;justify-content:center;align-items:flex-start;}
.nm-set{display:contents;}
.nm-grid{display:flex;gap:34px;}
.nm{margin:0;background:var(--panel);border-radius:6px;overflow:hidden;}
.nm-head{display:flex;flex-direction:column;gap:4px;padding:12px 16px 10px;font-family:var(--mono);}
.nm-title{font-size:19px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink);font-weight:700;}
.nm-stat{font-size:18px;color:#c3c9cb;min-height:1.4em;font-variant-numeric:tabular-nums;}
.nm-stat .no{color:#ef6a52;} .nm-stat .ok{color:#7fd18b;}
.nm-stage canvas{display:block;}
.nm-ctrl{position:absolute;right:64px;top:50px;font-family:var(--mono);font-size:26px;color:var(--ink);}
.nm-play,.nm-range,.nm-step,.nm-cap,.nm-pick{display:none;}
.nm-read{width:820px;font-family:var(--mono);}
.nm-read-head{font-family:var(--sans);font-size:24px;font-weight:600;margin:0 0 12px;}
.nm-col{background:var(--panel);border-radius:6px;padding:14px 18px;}
.nm-col-t{display:none;} .nm-k{font-size:15px;letter-spacing:.12em;text-transform:uppercase;color:var(--red);margin:8px 0 6px;}
.nm-col pre{font-family:var(--mono);font-size:17px;line-height:1.45;white-space:pre-wrap;margin:0;color:var(--ink);}
.nm-col pre.nm-answer{color:var(--body);} .nm-cut{color:var(--red);font-size:18px;}
.foot{font-family:var(--mono);font-size:17px;color:var(--mute);display:flex;justify-content:space-between;margin-top:12px;}
.bare .frame{padding:24px;} .bare h1,.bare .sub,.bare .foot,.bare .nm-ctrl{display:none;}
"""


def box_aspect(points: list[list[float]], branch: bool) -> float:
    """The map's height over its width, as ``anim.js`` frames it."""
    focus = [p for i, p in enumerate(points) if not branch or i >= 33 or i == 23]
    xs, ys = [p[0] for p in focus], [p[1] for p in focus]
    pad = 0.16 if branch else 0.07
    width = (max(xs) + pad * 1.6) - (min(xs) - pad)
    return ((max(ys) + pad) - (min(ys) - pad)) / width


def page(scene: dict[str, Any], data: dict[str, Any], bare: bool, title: str, subtitle: str) -> str:
    """The widescreen page for one scene, sized so every map fits the frame's height."""
    runs = scene["maps"]
    reader = scene.get("reader")
    tall = 1080 - (60 if bare else 250) - 64
    widths = []
    for run, _ in runs:
        r = data["runs"][run]
        w = int(tall / box_aspect(r["points"], bool(r.get("branch"))))
        widths.append(min(w, 860 if len(runs) == 2 or reader else 1300))
    figs = "".join(
        f'<figure class="nm" style="width:{w}px"><div class="nm-head"><span class="nm-title">{html.escape(head)}</span>'
        f'<span class="nm-stat"></span></div><div class="nm-stage"><canvas data-run="{run}"></canvas></div></figure>'
        for (run, head), w in zip(runs, widths, strict=True))
    read = ""
    if reader:
        read = (f'<div class="nm-read" data-city="{reader["city"]}"><div class="nm-read-head"></div><div class="nm-cols">'
                f'<div class="nm-col" data-run="{runs[0][0]}"><div class="nm-col-t"></div><p class="nm-cut" hidden></p>'
                '<div class="nm-k">Read from the board</div><pre class="nm-asked"></pre>'
                '<div class="nm-k">Wrote back</div><pre class="nm-answer"></pre></div></div></div>')
    data_json = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<script>(function(){{var q=new URLSearchParams(location.search);window.NM_TEXT=1.55;
window.NM_FRAME={{time:parseFloat(q.get('t')||'0')}};
if(q.get('round')!==null){{window.NM_FRAME.round=parseFloat(q.get('round'));}}
if(q.get('sec')){{window.NM_FRAME.sec=parseFloat(q.get('sec'));}}
if(q.get('upto')!==null){{window.NM_FRAME.upto=parseInt(q.get('upto'),10);}}}})();</script>
<style>{CSS}</style></head><body class="{'bare' if bare else ''}"><div class="frame">
<h1>{html.escape(title)}</h1><p class="sub">{html.escape(subtitle)}</p>
<div class="stage"><div class="nm-set"><div class="nm-grid">{figs}</div>
<div class="nm-ctrl"><button class="nm-play"></button><input class="nm-range" type="range"><span class="nm-round"></span></div>
{read}</div></div>
<div class="foot"><span>Marcus · a shared board, no messages between agents · cities placed from Tero et al., Science 2010 · coastline Natural Earth</span><span>marcus-ai.dev/slime-mold</span></div>
</div><script id="nm-data" type="application/json">{data_json}</script><script>{(HERE / "anim.js").read_text()}</script>
</body></html>"""


def shoot(folder: Path, query: str, out: Path, scale: float, worker: int) -> None:
    """Photograph the page at one moment."""
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1920,1080",
                    f"--force-device-scale-factor={scale}", f"--user-data-dir={folder / f'profile-{worker}'}",
                    "--virtual-time-budget=4000", f"--screenshot={out}", f"file://{folder / 'scene.html'}?{query}"],
                   check=True, capture_output=True)


def main() -> int:
    """Render a scene as a video or a still."""
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", nargs="?", choices=sorted(SCENES))
    parser.add_argument("--list", action="store_true", help="list the scenes and stop")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--still", type=float, default=None, help="render one still at this round (30 = the end)")
    parser.add_argument("--scale", type=float, default=1.0, help="pixel scale for a still: 3 gives 5760x3240")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--bare", action="store_true", help="no heading or footer, for a paper figure")
    parser.add_argument("--title")
    parser.add_argument("--subtitle")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--refresh", action="store_true", help="re-read the run data into the cache")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.list or args.scene is None:
        for name, s in SCENES.items():
            print(f"{name:20s} {' | '.join(h for _, h in s['maps'])}")
        return 0
    if args.out is None:
        parser.error("--out is required")
    if args.refresh or not args.cache.exists():
        import anim_data

        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(anim_data.gather(), separators=(",", ":")))
    data = json.loads(args.cache.read_text())
    scene = SCENES[args.scene]
    work = Path(tempfile.mkdtemp(prefix="wide-"))
    try:
        (work / "scene.html").write_text(page(scene, data, args.bare, args.title or scene["title"],
                                              args.subtitle or scene["subtitle"]))
        if scene.get("reader"):
            import anim_data

            (work / "board").mkdir()
            run = scene["maps"][0][0]
            rows = json.dumps(anim_data.board(anim_data.BOARDS[run]), separators=(",", ":"))
            (work / "board" / f"{run}.js").write_text(f"(window.NM_BOARD=window.NM_BOARD||{{}})[{json.dumps(run)}]={rows};\n")
        extra = "".join(f"&{k}={scene[k]}" for k in ("sec", "upto") if k in scene)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.still is not None:
            shoot(work, f"round={args.still}{extra}", args.out, args.scale, 0)
            print(args.out)
            return 0
        last = scene.get("upto", max(len(data["runs"][run]["rounds"]) - 1 for run, _ in scene["maps"]))
        span = START_HOLD + last * scene.get("sec", 0.55) + END_HOLD
        frames = int(span * args.fps)
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(shoot, work, f"t={i / args.fps:.4f}{extra}", work / f"f{i:05d}.png", 1.0, i % args.workers)
                    for i in range(frames)]
            for job in jobs:
                job.result()
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(work / "f%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(args.out)], check=True)
        print(f"{args.out}  {frames} frames, {span:.1f} s")
    finally:
        shutil.rmtree(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
