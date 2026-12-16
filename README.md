# slime-mould

A slime mold is a single cell that can grow to the size of a dinner plate.
When it finds food in several places, it connects them with a network of tubes, thickening the tubes that carry the most and letting the rest fade.
In a well-known experiment, food was placed at the positions of the cities around Tokyo, and the slime mold grew a network close to the real Tokyo rail network.
This repository rebuilds that network-growing rule in a computer, then hands the choice of each tube's thickness to AI agents that coordinate only through a shared board, to see whether they build as good a network.

## Where it comes from

- Tero, Takagi, Saigusa, Ito, Bebber, Fricker, Yumiki, Kobayashi and Nakagaki, "Rules for biologically inspired adaptive network design", *Science* 327 (2010) 439-442, with its supporting online material: the Tokyo experiment, and the three measures a network is scored on (total length, travel efficiency, and how well it survives losing a link).
- Tero, Kobayashi and Nakagaki, "A mathematical model for adaptive transport network in path finding by true slime mold", *Journal of Theoretical Biology* 244 (2007) 553-564: the flow and adaptation rule.

No text, figures or code from these works are copied here.

## How the AI agents coordinate

The agents coordinate through [Marcus](https://github.com/painted-porch/marcus), an open-source coordination board for AI agents.
A board here is a shared record that agents read and write; no agent sends a message to another.
A tube's thickness is a mark on that link's subject on the board, and the flow it carries is posted there by the world.
The code reaches Marcus only through its public tools, by way of [marcus-toolkit](https://github.com/painted-porch/marcus-toolkit).

## Kernel release

The Marcus kernel release this repository runs against is `v0.4.2` (kernel contract 2.2.4, `docs/architecture/kernel-contract.md` in painted-porch/marcus): pass a checkout of that tag as `--checkout` to the scripts that start a board.
Step 3 passed against that release on 2026-12-11: 30 of 30 rounds identical with and without the board, the same final network and scores as on `v0.4.0`, and no model calls by the kernel.
Step 4's free run with the scripted stand-in played the same 30 rounds to the same final network as its saved record.
The read times in the Status table below were measured on `v0.4.0`, the release step 3 first ran on.
On `v0.4.2` the same run's median read grows from 0.04 s in the first round to 1.4 s in the last, and the whole run takes 350 s in place of 1,080 s.

## Status

| Step | What | State |
| --- | --- | --- |
| 1 | Sources: the city positions, the rail network, the measures | done: four networks read from the paper's figure; rail and slime mold scores match the paper |
| 2 | Reproduce the slime mold's rule and its scores; test it in about 30 large rounds | done: trends match the paper; on city links the rail-like setting matches its scores; 30 rounds work at the typical setting |
| 3 | Rule agents deciding through a Marcus board | done: 30 of 30 rounds identical with and without the board; reads slow from 0.2 s to 4.6 s as the board fills |
| 4 | AI agents, one per city, each seeing only its own tubes | done: with true flows on the board they kept 37 of the 39 tubes the simulated slime mold keeps; with the flows scrambled they kept 65 and cut Tateyama off; with the words that name the experiment removed they grew almost the same network (34 of its 39 tubes the rule's) |
| 5 | Harder tasks, thinking on and off, half the cities run by the rule, and one planner seeing the whole map | done: the planner did worse than the colony on all three tasks |
| Moving food | Twenty colonies where the food moves to Takasaki at round 15, read against a rule fixed before they ran | done: the colonies beat luck but missed the margin set in advance (5 of 10, 6 needed) |
| 6 | Two teamwork tests, a chain and three branches, where the answer had to travel through the board | stopped after each price check: in the first round nearly every agent asked for every tube at once, so the board could not matter; the branch batch was never run |

The line is closed.
`site/build.py` builds the write-up, a story page and a record page, reading every number from the run records.
All the model calls together cost $23.82.

## Licence

MIT, see `LICENSE`.

## Pictures and time lapses

```bash
.venv/bin/python scripts/step1_extract_networks.py PAPER.pdf STEP1_DIR
.venv/bin/python scripts/step2_rule.py STEP1_DIR STEP2_DIR
.venv/bin/python scripts/render.py timelapse STEP2_DIR STEP2_DIR/frames-mesh-g1.15-i0.20.npz OUT.mp4 --coast COAST.shp --title "..."
.venv/bin/python scripts/render.py compare STEP1_DIR STEP2_DIR OUT.png --coast COAST.shp
.venv/bin/python scripts/render.py board-load STEP3_DIR OUT.png
.venv/bin/python site/build_replay.py STEP1_DIR STEP2_DIR OUT.html --coast COAST.shp
```

`COAST.shp` is Natural Earth's 10 m coastline (`ne_10m_coastline.shp`, public domain, from naturalearthdata.com).
The paper's drawing is placed on the map by an affine fit to 18 cities recognised from its shape and rail lines (`slime_mould/geo.py`); every anchor lands within 4.3 km of its real station, median 1.9 km.
A tube is drawn with a width that follows its radius: conductivity grows with the fourth power of the radius, so the width is the fourth root of the conductivity.
