# The slime mould study on marcus-ai.dev

Larry asked for the write-up on 12 December 2026 ("write it up", notebook entry M-0249), after closing the line.
Nothing is published until he says so.

## Build

1. `.venv/bin/python site/build.py` writes the draft into `site/slime-mould/`: marked DRAFT, `noindex`.
2. `.venv/bin/python site/build.py --publish` writes the published pages: no draft notice, the canonical, og and twitter tags, the page counter and the GitHub button.
3. Every number comes from the run records in `~/marcus-experiments/slime-mould` through `site/facts.py`; the time lapses come from `visuals-land/`.

## Publish, only on Larry's go

1. Build with `--publish` and check both pages by eye at 1400 and 390 pixels wide.
2. Copy `site/slime-mould/` into `~/dev/marcus-site/slime-mould/` with `rsync -a --delete --exclude SOURCE`, and write `slime-mould/SOURCE` naming this repository's commit.
3. Paste `site/front-page-card.html` into `~/dev/marcus-site/index.html` after Piano Movers' card, and add a nav link.
4. Commit there with `PRE_COMMIT_ALLOW_NO_CONFIG=1` and the message `Slime Mould: <one sentence>`, push without force, and check that every page returns 200.

## Decided by Larry, 2026-12-12

- The headline is "Can AI agents be as smart as a slime mould? Yes. Smarter, not yet."
- The code repository is public, and both pages link it.
- Publishing waits on his review and his go.
