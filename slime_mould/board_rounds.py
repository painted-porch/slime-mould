"""
The slime mould's rounds played through a Marcus board, one agent per city.

Each round, in order:

1. The world posts, on every tube's subject, the tube's conductivity, its
   growth signal (expected ``f(|Q|)`` over all source-sink pairs) and its mean
   flow, worked out from the whole network.
2. Every city reads the board itself, with one read, and posts the
   conductivity it chooses for each of its own tubes next round.
3. The world reads the board and sets each tube to the mean of its two
   cities' choices.

What a city decides with is a :class:`CityBrain`. The rule brain applies the
slime mould's own adaptation step, so a board round must equal a round in
memory exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from slime_mould.board import BoardError, Link, LinkBoard, TubeReading
from slime_mould.tero import TeroNetwork

T = TypeVar("T")


class CityBrain(Protocol):
    """What chooses a city's tube conductivities."""

    def choose(self, city: int, round_: int, tubes: dict[Link, TubeReading]) -> dict[Link, float]: ...


class RuleBrain:
    """
    The slime mould's own step: each tube moves toward its growth signal, ``D' = (D + dt s) / (1 + dt)``.

    Parameters
    ----------
    dt : float
        The round's step size.
    """

    def __init__(self, dt: float) -> None:
        self.dt = dt

    def choose(self, city: int, round_: int, tubes: dict[Link, TubeReading]) -> dict[Link, float]:
        """Return the next conductivity of every tube touching the city."""
        out: dict[Link, float] = {}
        for link, reading in tubes.items():
            if city in link:
                if reading.conductivity is None or reading.signal is None:
                    raise BoardError(f"city {city}: no world mark on link {link} this round")
                out[link] = (reading.conductivity + self.dt * reading.signal) / (1.0 + self.dt)
        return out


class BoardRounds:
    """
    The network's rounds, with the world and every city on its own board session.

    Parameters
    ----------
    net : TeroNetwork
        The world's model of the network (city-to-city tubes; the food sources are the cities).
    world : LinkBoard
        The world's board session.
    cities : sequence of LinkBoard
        One board session per city, in city order.
    brain : CityBrain
        What the cities decide with.
    workers : int
        Board calls made at once.
    """

    def __init__(self, net: TeroNetwork, world: LinkBoard, cities: Sequence[LinkBoard], brain: CityBrain,
                 workers: int = 16) -> None:
        self.net, self.world, self.cities, self.brain = net, world, cities, brain
        self.links: list[Link] = [(int(a), int(b)) for a, b in net.edges]
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _all(self, jobs: list[Callable[[], T]]) -> list[T]:
        return list(self.pool.map(lambda job: job(), jobs))

    def _city_turn(self, city: int, round_: int, since: str) -> dict[Link, float]:
        tubes = self.cities[city].read(since, round_)
        chosen = self.brain.choose(city, round_, tubes)
        for link, value in chosen.items():
            self.cities[city].post_city(f"city-{city:02d}", round_, city, link, value)
        return chosen

    def play_round(self, round_: int) -> dict[str, Any]:
        """
        Play one round through the board and set the network's conductivities from it.

        Returns
        -------
        dict
            The round's record: how many marks were posted and whether the two cities of every tube agreed.
        """
        since = self.world.mark_round()
        signal, flow = self.net.expected()
        d = self.net.conductivity
        self._all([partial(self.world.post_world, "world", round_, link, float(d[k]), float(signal[k]),
                           float(flow[k])) for k, link in enumerate(self.links)])
        self._all([partial(self._city_turn, c, round_, since) for c in range(len(self.cities))])
        tubes = self.world.read(since, round_)
        new = np.empty(len(self.links))
        spread = 0.0
        for k, link in enumerate(self.links):
            reading = tubes.get(link)
            if reading is None or set(reading.cities) != set(link):
                raise BoardError(f"round {round_}: link {link} lacks a choice from both its cities")
            a, b = reading.cities[link[0]], reading.cities[link[1]]
            spread = max(spread, abs(a - b))
            new[k] = (a + b) / 2.0
        self.net.conductivity = new
        self.net.average = new.copy()
        self.net.t += 1
        return {"round": round_, "world_marks": len(self.links), "city_marks": 2 * len(self.links),
                "largest_disagreement": spread}

    def close(self) -> None:
        """Stop the worker threads."""
        self.pool.shutdown(wait=True)


def in_memory_rounds(net: TeroNetwork, rounds: int, dt: float) -> list[NDArray[np.float64]]:
    """Return the conductivities after each of ``rounds`` rounds played in memory, for comparison."""
    out = []
    for _ in range(rounds):
        net.round(dt)
        out.append(net.conductivity.copy())
    return out
