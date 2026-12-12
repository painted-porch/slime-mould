"""
Rounds of AI cities on a Marcus board.

Each round, in order:

1. Optionally (the intervention), the world cuts the thickest living tube.
2. The world works out every living tube's mean flow and mean squared flow over all source-sink pairs from the
   current thicknesses, and posts each tube's thickness, flow, material (``price * L * sqrt(t)``) and pumping work
   (``10 * L * E[Q^2] / t``) on its subject. In the shuffled-flow null it posts the flows and the pumping work
   permuted across the living tubes (the same permutation for both), so the board no longer tells a city how its
   own tubes are used; material, which depends only on the tube itself, stays true.
3. Every city reads the board once, is asked about its own tubes, and posts its chosen thickness for each. A tube
   a city fails to answer for keeps its current thickness, and the miss is recorded.
4. The world reads the board and sets each tube to the mean of its two cities' choices (or, for tubes the colony
   names, the smaller of the two or one city's alone); a tube that falls below
   :data:`slime_mould.cities.DEAD_BELOW` dies for good, unless the colony lets it be built again.

The run stops after the last round, or once no tube has changed for three rounds in a row. The voting colony
plays one round with no flows shown and stops.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol, TypeVar

import numpy as np

from slime_mould.board import BoardError, Link, LinkBoard, TubeReading
from slime_mould.cities import DEAD_BELOW, BudgetSpent, CityDecision, city_prompt
from slime_mould.tero import TeroNetwork

T = TypeVar("T")
#: The thickness the busiest starting tube would settle at on its own, which sets the material price.
BUSIEST_BEST = 8.0


def material_price(square: np.ndarray) -> float:
    """
    Return the material price that makes the busiest tube's own best thickness :data:`BUSIEST_BEST`.

    A tube at thickness t costs ``price * L * sqrt(t)`` and takes ``10 * L * E[Q^2] / t`` work; their sum is least at
    ``t = (20 E[Q^2] / price) ** (2 / 3)``.
    """
    return float(20.0 * square.max() / BUSIEST_BEST ** 1.5)


def tube_costs(conductivity: np.ndarray, length_km: np.ndarray, square: np.ndarray,
               price: float) -> tuple[np.ndarray, np.ndarray]:
    """Return each tube's material and pumping work at its current thickness (both 0 for a dead tube)."""
    thickness = 10.0 * conductivity
    material = price * length_km * np.sqrt(np.clip(thickness, 0.0, None))
    safe = np.where(thickness > 0, thickness, 1.0)
    work = np.where(thickness > 0, 10.0 * length_km * square / safe, 0.0)
    return material, work


class Decider(Protocol):
    """What makes a city's decision (a model, or the scripted stand-in)."""

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision: ...


@dataclass
class Colony:
    """
    One colony's settings.

    Attributes
    ----------
    view : str
        What a city sees (see :mod:`slime_mould.cities`).
    shuffled_flow : bool
        The shuffled-flow null.
    cut_round : int or None
        The round at whose start the thickest living tube is cut.
    rounds : int
        The most rounds played.
    still_rounds : int
        Rounds without any change that end the run early.
    shift_round : int or None
        The round at whose start the food moves: the source and sink weights become ``shift_weights``. The cities
        are not told; they see only the flows change.
    shift_weights : list of float or None
        Each city's food weight after the shift.
    regrow : frozenset of Link
        Candidate tubes: one whose average falls below :data:`slime_mould.cities.DEAD_BELOW` is unbuilt
        (conductivity 0) rather than dead, is still shown, and is built again when its average reaches it.
    needs_both : frozenset of Link
        Tubes that take the smaller of their two cities' choices instead of the average, so neither city can build
        one alone.
    one_end : tuple of (Link, int)
        Tubes set by one named city's choice alone; the other city's choice is posted but ignored.
    """

    view: str
    shuffled_flow: bool = False
    cut_round: int | None = None
    rounds: int = 30
    still_rounds: int = 3
    shift_round: int | None = None
    shift_weights: list[float] | None = None
    regrow: frozenset[Link] = frozenset()
    needs_both: frozenset[Link] = frozenset()
    one_end: tuple[tuple[Link, int], ...] = ()


@dataclass
class ColonyResult:
    """What happened: one record per round, the thickness after each round, and why the run ended."""

    rounds: list[dict[str, Any]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    stopped: str = "rounds"


class AIRounds:
    """
    A colony's rounds, with the world and every city on its own board session.

    Parameters
    ----------
    net : TeroNetwork
        The world's model (its conductivities are the thicknesses over 10; its flows are computed from them).
    world : LinkBoard
        The world's board session.
    cities : sequence of LinkBoard
        One board session per city.
    decider : Decider
        What decides for the cities.
    colony : Colony
        The colony's settings.
    lengths : dict
        Each tube's length in kilometres.
    rng : numpy.random.Generator
        The shuffles of the shuffled-flow null.
    workers : int
        Calls made at once.
    prompter : callable, optional
        Builds the question a city is asked (``view, city, round, rounds, tubes, lengths``); by default
        :func:`slime_mould.cities.city_prompt`.
    on_read : callable, optional
        Given the round and the world's read of every tube (with each city's choice) once a round's choices are in.
    """

    def __init__(self, net: TeroNetwork, world: LinkBoard, cities: Sequence[LinkBoard], decider: Decider,
                 colony: Colony, lengths: dict[Link, float], rng: np.random.Generator, workers: int = 16,
                 prompter: Callable[[str, int, int, int, dict[Link, TubeReading], dict[Link, float]], str] = city_prompt,
                 on_read: Callable[[int, dict[Link, TubeReading]], None] | None = None) -> None:
        self.net, self.world, self.cities, self.decider, self.colony = net, world, cities, decider, colony
        self.lengths, self.rng, self.prompter, self.on_read = lengths, rng, prompter, on_read
        self.links: list[Link] = [(int(a), int(b)) for a, b in net.edges]
        self.alive = np.ones(len(self.links), dtype=bool)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.length_km = np.array([lengths[link] for link in self.links])
        _, _, square = net.expected_all()
        #: The material price, fixed at the start (see :func:`material_price`).
        self.price = material_price(square)

    def _all(self, jobs: list[Callable[[], T]]) -> list[T]:
        return list(self.pool.map(lambda job: job(), jobs))

    def _city_turn(self, city: int, round_: int, since: str) -> CityDecision:
        tubes = self.cities[city].read(since, round_)
        own = sorted(link for link in tubes if city in link)
        if not own:
            return CityDecision({}, [], {"city": city, "round": round_, "skipped": "no living tubes"})
        prompt = self.prompter(self.colony.view, city, round_, self.colony.rounds, tubes, self.lengths)
        decision = self.decider.decide(prompt, self.colony.view, city, own, tubes, self.lengths, round_)
        for link in own:
            current = 10.0 * (tubes[link].conductivity or 0.0)
            chosen = decision.thickness.get(link, current)
            self.cities[city].post_city(f"city-{city:02d}", round_, city, link, chosen / 10.0)
        return decision

    def play_round(self, round_: int) -> dict[str, Any]:
        """Play one round and set the tubes from the cities' choices."""
        record: dict[str, Any] = {"round": round_}
        if self.colony.shift_round == round_ and self.colony.shift_weights is not None:
            w = np.asarray(self.colony.shift_weights, dtype=np.float64)
            self.net.weights = w / w.sum()
            record["food_shift"] = True
        if self.colony.cut_round == round_:
            living = np.flatnonzero(self.alive)
            thickest = int(living[np.argmax(self.net.conductivity[living])])
            self.alive[thickest] = False
            self.net.conductivity[thickest] = 0.0
            record["cut"] = list(self.links[thickest])
        since = self.world.mark_round()
        _, flow, square = self.net.expected_all()
        living = np.flatnonzero(self.alive)
        material, work = tube_costs(self.net.conductivity, self.length_km, square, self.price)
        shown_flow, shown_work = flow.copy(), work.copy()
        if self.colony.shuffled_flow:
            order = self.rng.permutation(living)
            shown_flow[living], shown_work[living] = flow[order], work[order]
        record["material_total"] = round(float(material[living].sum()), 3)
        record["work_total"] = round(float(work[living].sum()), 3)
        self._all([partial(self.world.post_world, "world", round_, self.links[k], float(self.net.conductivity[k]),
                           0.0, float(shown_flow[k]), float(material[k]), float(shown_work[k])) for k in living])
        decisions = self._all([partial(self._city_turn, c, round_, since) for c in range(len(self.cities))])
        tubes = self.world.read(since, round_)
        if self.on_read is not None:
            self.on_read(round_, tubes)
        before = self.net.conductivity.copy()
        spread = 0.0
        one_end = dict(self.colony.one_end)
        for k in living:
            link = self.links[k]
            reading = tubes.get(link)
            if reading is None or set(reading.cities) != set(link):
                raise BoardError(f"round {round_}: tube {link} lacks a choice from both its cities")
            a, b = reading.cities[link[0]], reading.cities[link[1]]
            spread = max(spread, abs(a - b) * 10.0)
            if link in one_end:
                value = reading.cities[one_end[link]]
            elif link in self.colony.needs_both:
                value = min(a, b)
            else:
                value = (a + b) / 2.0
            if 10.0 * value < DEAD_BELOW:
                if link not in self.colony.regrow:
                    self.alive[k] = False
                value = 0.0
            self.net.conductivity[k] = value
        self.net.average = self.net.conductivity.copy()
        changed = int(np.sum(np.abs(self.net.conductivity - before) > 1e-12))
        record.update({"living_before": len(living), "living_after": int(self.alive.sum()), "tubes_changed": changed,
                       "largest_disagreement": round(spread, 2),
                       "answers_with_problems": sum(bool(d.problems) for d in decisions),
                       "problems": [p for d in decisions for p in d.problems][:20]})
        return record

    def run(self, on_round: Callable[[dict[str, Any]], None] | None = None) -> ColonyResult:
        """Play the colony's rounds; the voting colony plays one."""
        result = ColonyResult(frames=[self.net.conductivity.copy()])
        still = 0
        last = 1 if self.colony.view == "voting" else self.colony.rounds
        result.stopped = "voting" if self.colony.view == "voting" else "rounds"
        try:
            for r in range(1, last + 1):
                try:
                    record = self.play_round(r)
                except BudgetSpent:
                    result.stopped = "budget"
                    break
                result.rounds.append(record)
                result.frames.append(self.net.conductivity.copy())
                if on_round is not None:
                    on_round(record)
                still = still + 1 if record["tubes_changed"] == 0 and "cut" not in record else 0
                past_cut = ((self.colony.cut_round is None or r > self.colony.cut_round)
                            and (self.colony.shift_round is None or r > self.colony.shift_round))
                if still >= self.colony.still_rounds and past_cut and r < last:
                    result.stopped = "settled"
                    break
        finally:
            self.pool.shutdown(wait=True)
        return result


def network_cost(net: TeroNetwork, alive: np.ndarray, length_km: np.ndarray, price: float) -> dict[str, float]:
    """
    Return the network's total material, pumping work and their sum, under the food weights now in force.

    This is the cost every city is asked to keep low. A network that leaves a city cut off has no finite work for
    the trips that city takes part in; the caller checks connection separately.
    """
    keep = net.conductivity.copy()
    net.conductivity = np.where(alive, keep, 0.0)
    _, _, square = net.expected_all()
    net.conductivity = keep
    material, work = tube_costs(np.where(alive, keep, 0.0), length_km, square, price)
    return {"material": round(float(material.sum()), 4), "work": round(float(work.sum()), 4),
            "total": round(float(material.sum() + work.sum()), 4)}

