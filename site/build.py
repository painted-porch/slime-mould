"""
Build the slime mould study's pages from the run records.

Usage, from the repository root::

    .venv/bin/python site/build.py            # the draft, marked DRAFT and noindex
    .venv/bin/python site/build.py --publish  # the published pages

It writes ``site/slime-mould/``: the story (``index.html``), the record page (``record.html``), the shared
stylesheet, the time lapses with their posters (``media/``) and the share card. The layout is the site's house
layout, copied from the piano-movers study (``page.css``, ``otr.css``). Every number comes from :mod:`facts`.

Nothing here publishes anything. The folder is copied to ``painted-porch/marcus-site`` by hand, and only on
Larry's go (see ``PUBLISH.md``).
"""

from __future__ import annotations

import datetime
import html
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

OUT = HERE / "slime-mould"
VISUALS = Path.home() / "marcus-experiments/slime-mould/visuals-land"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FONTS = ("https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;"
         "0,6..72,500;0,6..72,600;1,6..72,400;1,6..72,500&family=Courier+Prime:wght@400;700"
         "&display=swap")

#: The time lapses shown, by the name the page uses, from the study's rendered runs.
CLIPS = {
    "ai-local": "timelapse-ai-local.mp4",
    "ai-shuffled": "timelapse-ai-shuffled-null.mp4",
    "planner": "timelapse-step5-planner.mp4",
    "batch-kept": "timelapse-batch-mixed-kept.mp4",
    "batch-lost": "timelapse-batch-mixed-lost.mp4",
    "branch-relay": "timelapse-branch-relay.mp4",
    "branch-smoke": "timelapse-branch-smoke-blind.mp4",
}

STORY = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<title>Slime Mould</title>
<meta name="description" content="Thirty-three AI agents, each seeing only its own tubes on a shared board, grow the transport network a slime mould grows between the cities around Tokyo.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="__FONTS__">
<link rel="stylesheet" href="otr.css">
<style>
__PAGE_CSS__
__EXTRA_CSS__
</style>
</head>
<body>
<div id="otr-bar">
  <span class="brand">SLIME MOULD</span>
  <span style="display:flex;gap:8px;align-items:center;">
    <span class="otr-label">Put it on the record →</span>
    <a class="github-button" href="https://github.com/painted-porch/marcus" data-icon="octicon-star" data-show-count="true" data-size="large" data-color-scheme="no-preference: light; light: light; dark: light;" target="_blank" rel="noopener" aria-label="Star painted-porch/marcus on GitHub">Star</a>
  </span>
</div>
<div class="otr-frame" aria-hidden="true"></div>
<nav class="dots" id="dots" aria-label="Sections"></nav>
<div id="scroller">

__PANELS__

</div>
<script>
__DOTS_JS__
</script>
</body>
</html>
"""

DOTS_JS = r"""(function(){
  "use strict";
  var panels = Array.prototype.slice.call(document.querySelectorAll(".panel"));
  var dots = document.getElementById("dots");
  panels.forEach(function(p, i){
    var a = document.createElement("a");
    a.href = "#" + p.id;
    a.setAttribute("aria-label", "Section " + (i + 1));
    dots.appendChild(a);
  });
  var links = Array.prototype.slice.call(dots.children);
  var io = new IntersectionObserver(function(entries){
    entries.forEach(function(entry){
      if (!entry.isIntersecting) { return; }
      var i = panels.indexOf(entry.target);
      links.forEach(function(l, k){ l.classList.toggle("on", k === i); });
    });
  }, {threshold: 0.3});
  panels.forEach(function(p){ io.observe(p); });
  Array.prototype.forEach.call(document.querySelectorAll("[data-anim]"), function(box){
    var frame = box.querySelector("iframe");
    if (!frame || !window.fetch) { return; }
    fetch(frame.getAttribute("src"), {method: "HEAD"}).then(function(r){
      if (!r.ok) { box.classList.add("missing"); }
    }).catch(function(){ box.classList.add("missing"); });
  });
})();"""

#: Shown at the top of both pages until Larry says to publish.
DRAFT = '<p class="draft">DRAFT. Not for publication. Built __BUILT__ from slime-mould __COMMIT__.</p>'

#: The house head tags of the published pages, in place of the draft's ``noindex``.
TITLE = "A slime mould with no brain grew a rail network to rival Tokyo's. So did 33 AI agents that never spoke."
SUMMARY = ("Thirty-three copies of an AI model, each seeing only its own tubes on a shared board, grew almost exactly "
           "the network a slime mould grows between the cities around Tokyo. Scramble what the board told them and "
           "they cut a city off. Every run is on the record.")


def head_tags(page: str, title: str) -> str:
    """The canonical, og and twitter tags of a published page."""
    url = f"https://marcus-ai.dev/slime-mould/{page}"
    card = "https://marcus-ai.dev/slime-mould/share-card.png"
    return f"""<link rel="canonical" href="{url}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="On the Record">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(SUMMARY)}">
<meta property="og:image" content="{card}">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1600">
<meta property="og:image:height" content="900">
<meta property="og:image:alt" content="{html.escape('Slime Mould. ' + TITLE)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Slime Mould">
<meta name="twitter:description" content="{html.escape(TITLE)}">
<meta name="twitter:image" content="{card}">"""


COUNTER = '<script data-goatcounter="https://graylabs.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>'
BUTTONS = '<script async defer src="https://buttons.github.io/buttons.js"></script>'


def published(page: str, head: str, scripts: str) -> str:
    """Turn a draft page into the published one: indexable, with the house head tags and closing scripts."""
    robots = '<meta name="robots" content="noindex">'
    if page.count(robots) != 1 or page.count("</body>") != 1:
        raise SystemExit("a page lacks the draft's noindex line or its closing body tag")
    page = "\n".join(line for line in page.split("\n") if not line.lstrip().startswith(".draft{"))
    return page.replace(robots, head).replace("</body>", scripts + "\n</body>")


def check_nothing_local(folder: Path) -> None:
    """Stop the build if a written page names a folder on this machine."""
    marks = (str(Path.home()), "/Users/", "/home/")
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in (".html", ".css", ".js", ".json"):
            text = path.read_text(errors="replace")
            for mark in marks:
                if mark in text:
                    raise SystemExit(f"{path} names a local folder ({mark})")


def media(out: Path) -> None:
    """Copy each time lapse and photograph its last frame as the poster."""
    (out / "media").mkdir(parents=True)
    for stem, name in CLIPS.items():
        shutil.copy(VISUALS / name, out / "media" / f"{stem}.mp4")
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-sseof", "-0.2", "-i", str(VISUALS / name),
                        "-frames:v", "1", "-q:v", "4", str(out / "media" / f"{stem}.jpg")], check=True)


def main() -> int:
    """Write the pages: the draft by default, the published pages with ``--publish``."""
    import argparse

    import facts as facts_module
    import page_record
    import page_story
    import share_card

    from slime_mould.cities import system_prompt

    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true", help="write the pages as published: no draft notice")
    publish = parser.parse_args().publish
    f = facts_module.gather(publish=publish)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copy(HERE / "otr.css", OUT / "otr.css")
    media(OUT)
    prompt = "".join(f"<p>{html.escape(par)}</p>" for par in system_prompt("local").split("\n\n"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    built = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    draft = "" if publish else DRAFT.replace("__BUILT__", built).replace("__COMMIT__", commit)
    panels = page_story.panels(f, prompt).replace("__DRAFT__", draft)
    story = (STORY.replace("__FONTS__", FONTS).replace("__PAGE_CSS__", (HERE / "page.css").read_text())
             .replace("__EXTRA_CSS__", page_story.EXTRA_CSS).replace("__DOTS_JS__", DOTS_JS).replace("__PANELS__", panels))
    record = page_record.render(f, FONTS, draft)
    if publish:
        story = published(story, head_tags("", TITLE), COUNTER + "\n" + BUTTONS)
        record = published(record, head_tags("record.html", "The record: every run behind Slime Mould"), COUNTER)
    (OUT / "index.html").write_text(story)
    (OUT / "record.html").write_text(record)
    share_card.write(f, FONTS, HERE, OUT)
    check_nothing_local(OUT)
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            print(f"{path.relative_to(HERE)}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
