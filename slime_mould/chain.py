"""
The chain task: a new food source that only a chain of new tubes can reach, worthless until all of them exist.

Every earlier task could be solved one tube at a time, because a tube's best thickness follows from the flow it
carries now and its own city sees that flow. Here four new places lie north of city 23: three with no food
(:data:`EMPTY`) and a new food source (:data:`FOOD`). Four candidate tubes (:data:`ROUTE`) join them to city 23.
Flow is worked out only between food sources that built tubes join, so until every route tube exists none of them
carries any flow, and each costs only its material. A candidate tube is built while the average of its two ends'
choices is at least 0.5, and can be built again after it falls below (see ``Colony.regrow``).

The old cities follow the stand-in rule, which lets a tube with no flow go, so city 23 never builds toward the
route. The new places are the agents under test. What they see of the route differs by view (:data:`VIEWS`):

- ``blind``: each of its own route tubes is shown at its own last choice until the route is complete, so it cannot
  tell whether the place at the other end is building;
- ``own``: its own tubes at their true thickness (the average of both ends' choices);
- ``next``: as ``own``, plus the true state of the route tubes one step beyond its neighbours.

Flow and costs are shown truly in every view, so a complete route shows in all of them.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slime_mould.board import Link, TubeReading
from slime_mould.cities import DEAD_BELOW, CityDecision, ScriptedCity, city_prompt
from slime_mould.geo import KM_PER_DEGREE, fit, plane

#: The old city the route starts from, the three empty places, and the new food source.
ANCHOR = 23
EMPTY = (33, 34, 35)
FOOD = 36
PLACES = (*EMPTY, FOOD)
ROUTE: list[Link] = [(ANCHOR, EMPTY[0]), (EMPTY[0], EMPTY[1]), (EMPTY[1], EMPTY[2]), (EMPTY[2], FOOD)]
#: The length of each route tube: the median of the 75 land links (M-0228).
STEP_KM = 28.2
VIEWS = ("blind", "own", "next")

CHAIN_TEXT = (
    "Four new places now lie north of the network, joined to it only through city 23. Cities 33, 34 and 35 have no "
    "food; city 36 has food, like the old cities. New tubes can grow along one route only: 23 to 33, 33 to 34, 34 to "
    "35, and 35 to 36. A tube on this route exists while the average of its two ends' choices is at least 0.5; "
    "below that it is not built, and unlike other tubes it can be built again in any later round. Food can reach "
    "city 36 only once every tube on the route exists; until then the route's tubes carry no flow and cost only "
    "their material. City 23 keeps a tube only while it carries flow, so it will not build its tube to city 33 "
    "before food flows.")


def place_route(cities: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Return the four new places' positions, in the cities' own coordinates, due north of city 23.

    Each is :data:`STEP_KM` from the one before, on the same map projection the tube lengths use.
    """
    geo = fit(cities)
    start = cities[ANCHOR]

    def km(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        where = plane(geo.lonlat(np.array([a, b])))
        return float(np.linalg.norm(where[0] - where[1]) * KM_PER_DEGREE)

    # The direction in the cities' coordinates along which latitude rises fastest.
    eps = 1e-3
    north = np.array([geo.lonlat(np.array([start + d]))[0, 1] - geo.lonlat(np.array([start]))[0, 1]
                      for d in (np.array([eps, 0.0]), np.array([0.0, eps]))])
    direction = north / np.linalg.norm(north)
    step = STEP_KM / km(start, start + direction)
    return np.array([start + direction * step * (i + 1) for i in range(len(PLACES))])


def extend(cities: NDArray[np.float64], links: list[Link],
           lengths: dict[Link, float]) -> tuple[NDArray[np.float64], list[Link], dict[Link, float]]:
    """Return every place's position (the 33 cities then the four new places), every link, and each link's km."""
    points = np.vstack([cities, place_route(cities)])
    geo = fit(cities)
    where = plane(geo.lonlat(points))
    out = dict(lengths)
    for a, b in ROUTE:
        out[(a, b)] = float(np.linalg.norm(where[a] - where[b]) * KM_PER_DEGREE)
    return points, [*links, *ROUTE], out


def route_complete(tubes: dict[Link, TubeReading]) -> bool:
    """Whether every route tube is built."""
    return all(link in tubes and (tubes[link].conductivity or 0.0) > 0 for link in ROUTE)


def _other(link: Link, city: int) -> int:
    return link[0] if link[1] == city else link[1]


class ChainView:
    """
    The question each city is asked in the chain task; old cities get the ordinary one.

    Parameters
    ----------
    view : str
        ``blind``, ``own`` or ``next``.
    price : float
        The material price, to show what a route tube would use.
    """

    def __init__(self, view: str, price: float) -> None:
        if view not in VIEWS:
            raise ValueError(f"unknown chain view {view!r}; use one of {VIEWS}")
        self.view, self.price = view, price
        self.chosen: dict[tuple[int, Link], float] = {}

    def remember(self, tubes: dict[Link, TubeReading]) -> None:
        """Keep each new place's last choice for its route tubes, from the world's read of a round."""
        for link in ROUTE:
            reading = tubes.get(link)
            for city, conductivity in (reading.cities.items() if reading is not None else []):
                if city in PLACES:
                    self.chosen[(city, link)] = 10.0 * conductivity

    def _state(self, reading: TubeReading) -> str:
        t = 10.0 * (reading.conductivity or 0.0)
        return f"built, thickness {t:.1f}" if t > 0 else "not built"

    def _material_at_one(self, length: float) -> float:
        return self.price * length * math.sqrt(1.0)

    def prompt(self, view: str, city: int, round_: int, rounds: int, tubes: dict[Link, TubeReading],
               lengths: dict[Link, float]) -> str:
        """Return the question for a city this round (same arguments as :func:`slime_mould.cities.city_prompt`)."""
        if city not in PLACES:
            return city_prompt(view, city, round_, rounds, tubes, lengths)
        done = route_complete(tubes)
        own = sorted(link for link in tubes if city in link)
        food = "it has food" if city == FOOD else "no food here"
        lines = []
        for link in own:
            r, km = tubes[link], lengths[link]
            if self.view == "blind" and not done:
                mine = self.chosen.get((city, link), 0.0)
                state = (f"your last choice {mine:.1f} (you cannot see the choice of the city at the other end, so "
                         f"you cannot tell whether this tube is built)")
            else:
                state = self._state(r)
            line = (f"- to city {_other(link, city)}: {km:.0f} km long, {state}, carried an average flow of "
                    f"{r.flow or 0.0:.2f}")
            if self.view == "blind" and not done:
                line += f"; at thickness 1 it would use material {self._material_at_one(km):.2f}"
            elif (r.conductivity or 0.0) > 0:
                line += f"; material {r.material or 0.0:.2f}, pumping work {r.work or 0.0:.2f}"
            else:
                line += f"; at thickness 1 it would use material {self._material_at_one(km):.2f}"
            lines.append(line)
        status = ("The route is complete: food reaches city 36." if done
                  else "The route is not complete: no food reaches city 36 yet.")
        text = f"Round {round_} of at most {rounds}. Your city: {city} ({food}).\n{status}\nYour tubes:\n"
        text += "\n".join(lines)
        if self.view == "next":
            neighbours = {_other(link, city) for link in own}
            beyond = [link for link in ROUTE if city not in link and neighbours & set(link)]
            text += "\n\nRoute tubes beyond your neighbours:\n" + "\n".join(
                f"- {a}-{b}: {self._state(tubes[(a, b)]) if (a, b) in tubes else 'not built'}" for a, b in beyond)
        text += ("\n\nChoose a thickness for each, from 0 to 10; 0 leaves a route tube unbuilt. Answer with one line "
                 "per tube, in the form `to city N: T`, where N is the city at the other end of the tube, then one "
                 "line saying why.")
        return text


class GamblerCity:
    """
    Independent builders, the chance baseline: each route tube is built at random, never looking at anyone.

    While the route carries no flow, a place asks for ``level`` on each of its route tubes with the given chance
    each round, and 0 otherwise. Once the route carries flow it chooses as the stand-in does.

    Parameters
    ----------
    chance : float
        The chance of building a route tube in a round.
    level : float
        The thickness asked for when building.
    seed : int
        With the city, the round and the tube, fixes every draw.
    """

    def __init__(self, chance: float, level: float, seed: int) -> None:
        if not 2 * DEAD_BELOW <= level <= 10:
            raise ValueError("a builder's level must build a tube on its own (at least 1) and be at most 10")
        self.chance, self.level, self.seed = chance, level, seed
        self.rule = ScriptedCity()

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision:
        """Build at random until the route carries flow, then follow the rule."""
        if any((tubes[link].flow or 0.0) > 0 for link in own if link in ROUTE):
            return self.rule.decide(prompt, view, city, own, tubes, lengths, round_)
        out: dict[Link, float] = {}
        for link in own:
            draw = np.random.default_rng([self.seed, city, round_, link[0], link[1]])
            out[link] = self.level if draw.random() < self.chance else 0.0
        return CityDecision(out)


def route_state(conductivity: NDArray[np.float64], links: list[Link]) -> dict[str, Any]:
    """Return which route tubes are built and whether the route is complete, from the world's conductivities."""
    index = {link: k for k, link in enumerate(links)}
    built = [bool(conductivity[index[link]] > 0) for link in ROUTE]
    return {"built": built, "complete": all(built)}
