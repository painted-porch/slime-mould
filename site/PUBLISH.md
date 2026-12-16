# The slime mold study on marcus-ai.dev

Larry asked for the write-up on 12 December 2026 ("write it up", notebook entry M-0249), after closing the line.
Nothing is published until he says so.

## Build

1. `.venv/bin/python site/build.py` writes the draft into `site/slime-mold/`: marked DRAFT, `noindex`.
2. `.venv/bin/python site/build.py --publish` writes the published pages: no draft notice, the canonical, og and twitter tags, the page counter and the GitHub button.
3. Every number comes from the run records in `~/marcus-experiments/slime-mould` through `site/facts.py`; the animated maps' data comes from each run's `frames-*.npz` through `site/anim_data.py`.

## Publish, only on Larry's go

1. Build with `--publish` and check both pages by eye at 1400 and 390 pixels wide.
2. Copy `site/slime-mold/` into `~/dev/marcus-site/slime-mold/` with `rsync -a --delete --exclude SOURCE`, and write `slime-mold/SOURCE` naming this repository's commit.
3. Paste `site/front-page-card.html` into `~/dev/marcus-site/index.html` after Piano Movers' card, and add a nav link.
4. Commit there with `PRE_COMMIT_ALLOW_NO_CONFIG=1` and the message `Slime Mold: <one sentence>`, push without force, and check that every page returns 200.

## Decided by Larry, 2026-12-12

- The headline is "Can AI agents be as smart as a slime mold? Yes. Smarter, not yet."
- The code repository is public, and both pages link it.
- Publishing waits on his review and his go.

## Decided by Larry, 2026-12-16

- Spell it "mold" on the pages; the repository keeps its name.
- Apply the five fixes: the rule's network, not the mold's; Exhibit C compares like with like; "almost the same network"; "one likely reason"; a plain heading for the break measure.
- The maps must move: every map on the story page is an animation that plays itself.
- Publish.
