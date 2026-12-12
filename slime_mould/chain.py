"""
The branch task (M-0237): new food that only one place knows about, at the end of one of three branches.

Nine new places lie north of city 23 on three branches of three (:data:`BRANCHES`): a first place, a middle place
and a far place, each step about :data:`STEP_KM` long. Exactly one far place has food; only that place is told.
Every other place can learn which branch leads to the food only from what its neighbours ask for on the board.

Building rules (set in :class:`slime_mould.ai_rounds.Colony`):

- a tube between two new places (:data:`NEEDS_BOTH`) is built only while both its places ask for it, at the smaller
  of the two asks, so no place can build one alone;
- a tube from city 23 to a branch's first place (:data:`ONE_END`) is set by that place alone;
- every new tube can be built again after it falls below 0.5;
- each place pays for what it asks every round, built or not (:func:`ask_cost`).

Flow is worked out only between food sources that built tubes join, so a branch carries no flow until all three of
its tubes are built. The old cities follow the stand-in rule. What a new place sees before the food is joined
differs by view (:data:`VIEWS`):

- ``blind``: what it asked last round for each of its tubes, and nothing of the other end;
- ``see``: also what the place at the other end asked, and whether the tube is built.

Once the food is joined every place sees its tubes truly in both views.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slime_mould.board import Link, TubeReading
from slime_mould.cities import CityDecision, ScriptedCity, city_prompt
from slime_mould.geo import KM_PER_DEGREE, fit, plane

#: The old city every branch starts from.
ANCHOR = 23
#: Each branch's first, middle and far place.
BRANCHES: tuple[tuple[int, int, int], ...] = ((33, 34, 35), (36, 37, 38), (39, 40, 41))
PLACES: tuple[int, ...] = tuple(p for branch in BRANCHES for p in branch)
FAR: tuple[int, ...] = tuple(branch[2] for branch in BRANCHES)
#: Each branch's bearing from city 23, in degrees east of north.
BEARINGS = (-40.0, 0.0, 40.0)
#: The length of each new tube: the median of the 75 land links (M-0228).
STEP_KM = 28.2
VIEWS = ("blind", "see")
ROLES = ("first", "middle", "far")


def branch_links(k: int) -> list[Link]:
    """Return branch ``k``'s three tubes, from city 23 outward."""
    first, middle, far = BRANCHES[k]
    return [(ANCHOR, first), (first, middle), (middle, far)]


CANDIDATES: list[Link] = [link for k in range(len(BRANCHES)) for link in branch_links(k)]
#: The tubes from city 23, each set by its branch's first place alone.
ONE_END: dict[Link, int] = {(ANCHOR, branch[0]): branch[0] for branch in BRANCHES}
#: The tubes between two new places, each built only while both ask.
NEEDS_BOTH: frozenset[Link] = frozenset(link for link in CANDIDATES if link not in ONE_END)

CHAIN_TEXT = (
    "Nine new places now lie north of the network, numbered as cities 33 to 41, on three branches that each start "
    "at city 23: branch 1 runs 23 to 33 to 34 to 35, branch 2 runs 23 to 36 to 37 to 38, and branch 3 runs 23 to 39 "
    "to 40 to 41. Each new tube is about 28 km long. There is exactly one new food source, at one of the three far "
    "places (35, 38 or 41); the other new places have no food. Only the far place with the food is told that it "
    "has food; no other place is told which branch leads to it. Food reaches the network only once all three tubes "
    "of its branch are built; until then the new tubes carry no flow.\n\n"
    "New tubes follow their own rules. A tube between two new places is built only while both of its places ask "
    "for it: its thickness is the smaller of their two asks, and it is built while that is at least 0.5. A tube "
    "from city 23 to the first place of a branch is set by that place alone, because city 23 keeps its end open. "
    "Every place pays for what it asks, every round, whether or not the tube is built: half the material of a tube "
    "of that thickness, or all of it for a tube from city 23. A new tube that is not built can be built again in "
    "any later round. No place can send a message to another.\n\n"
    "The network should join the new food to the rest of the network, and the material the places ask for counts "
    "in the total of material and pumping work that should be kept as low as possible.")


def branch_of(place: int) -> int:
    """Return the branch (0, 1 or 2) a new place is on."""
    return next(k for k, branch in enumerate(BRANCHES) if place in branch)


def role_of(place: int) -> str:
    """Return whether a new place is a branch's first, middle or far place."""
    return ROLES[BRANCHES[branch_of(place)].index(place)]


def place_branches(cities: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Return the nine new places' positions, in the cities' own coordinates, in the order of :data:`PLACES`.

    Each branch leaves city 23 on its bearing (:data:`BEARINGS`), each place :data:`STEP_KM` beyond the one before,
    on the same map projection the tube lengths use.
    """
    geo = fit(cities)
    start = cities[ANCHOR]

    def to_plane(p: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(plane(geo.lonlat(p.reshape(1, 2)))[0])

    # The projection is affine in the cities' coordinates, so its Jacobian at city 23 maps plane steps back exactly.
    eps = 1e-3
    jacobian = np.column_stack([(to_plane(start + d) - to_plane(start)) / eps
                                for d in (np.array([eps, 0.0]), np.array([0.0, eps]))])
    step = STEP_KM / KM_PER_DEGREE
    out: list[NDArray[np.float64]] = []
    for bearing in BEARINGS:
        b = math.radians(bearing)
        direction = np.linalg.solve(jacobian, step * np.array([math.sin(b), math.cos(b)]))
        out.extend(start + direction * (i + 1) for i in range(3))
    return np.array(out)


def extend(cities: NDArray[np.float64], links: list[Link],
           lengths: dict[Link, float]) -> tuple[NDArray[np.float64], list[Link], dict[Link, float]]:
    """Return every place's position (the 33 cities then the nine new places), every link, and each link's km."""
    points = np.vstack([cities, place_branches(cities)])
    where = plane(fit(cities).lonlat(points))
    out = dict(lengths)
    for a, b in CANDIDATES:
        out[(a, b)] = float(np.linalg.norm(where[a] - where[b]) * KM_PER_DEGREE)
    return points, [*links, *CANDIDATES], out


def ask_cost(link: Link, ask: float, lengths: dict[Link, float], price: float) -> float:
    """
    Return what asking ``ask`` on a new tube costs the asking place for one round.

    A tube from city 23 costs its whole material ``price * L * sqrt(ask)``; a tube between two new places, half.
    """
    whole = price * lengths[link] * math.sqrt(max(ask, 0.0))
    return whole if link in ONE_END else whole / 2.0


def dead_spend(asks: dict[tuple[int, Link], float], food_branch: int, lengths: dict[Link, float],
               price: float) -> float:
    """Return what the new places asked for, in one round, on tubes of the branches without food."""
    food = set(branch_links(food_branch))
    return sum(ask_cost(link, ask, lengths, price) for (city, link), ask in asks.items()
               if city in PLACES and link in CANDIDATES and link not in food)


def _other(link: Link, city: int) -> int:
    return link[0] if link[1] == city else link[1]


def _built(reading: TubeReading | None) -> bool:
    return reading is not None and (reading.conductivity or 0.0) > 0


class ChainView:
    """
    What the new places are asked, and the record of what each asked last round.

    Parameters
    ----------
    view : str
        ``blind`` or ``see``.
    price : float
        The material price, to show what an ask costs.
    food_branch : int
        The branch (0, 1 or 2) whose far place has the food.
    """

    def __init__(self, view: str, price: float, food_branch: int) -> None:
        if view not in VIEWS:
            raise ValueError(f"unknown branch view {view!r}; use one of {VIEWS}")
        if food_branch not in range(len(BRANCHES)):
            raise ValueError(f"food branch must be 0, 1 or 2, not {food_branch!r}")
        self.view, self.price, self.food_branch = view, price, food_branch
        #: Each place's ask (0 to 10) on each new tube, last round.
        self.asked: dict[tuple[int, Link], float] = {}
        self.rounds_seen = 0

    @property
    def food(self) -> int:
        """The far place with the food."""
        return FAR[self.food_branch]

    def remember(self, tubes: dict[Link, TubeReading]) -> None:
        """Keep every place's ask on each new tube, from the world's read of a round."""
        self.rounds_seen += 1
        for link in CANDIDATES:
            reading = tubes.get(link)
            for city, conductivity in (reading.cities.items() if reading is not None else []):
                self.asked[(city, link)] = 10.0 * conductivity

    def joined(self, tubes: dict[Link, TubeReading]) -> bool:
        """Whether every tube of the food's branch is built."""
        return all(_built(tubes.get(link)) for link in branch_links(self.food_branch))

    def has_food(self, place: int) -> bool:
        """Whether a new place is the far place with the food."""
        return place == self.food

    def _line(self, city: int, link: Link, tubes: dict[Link, TubeReading], km: float, joined: bool) -> str:
        other = _other(link, city)
        reading = tubes.get(link)
        at_one = ask_cost(link, 1.0, {link: km}, self.price)
        pays = ("you pay all of it, since city 23 keeps its end open" if link in ONE_END
                else "you pay half of the tube's material")
        cost = f"asking thickness 1 costs your place material {at_one:.2f} this round ({pays}), built or not"
        head = f"- to city {other}: {km:.0f} km long"
        if joined:
            if _built(reading):
                assert reading is not None
                t = 10.0 * (reading.conductivity or 0.0)
                return (f"{head}, built, thickness {t:.1f}, carried an average flow of {reading.flow or 0.0:.2f}; "
                        f"material {reading.material or 0.0:.2f}, pumping work {reading.work or 0.0:.2f}")
            return f"{head}, not built, carries no flow; {cost}"
        if self.rounds_seen == 0:
            return f"{head}; no one has asked for anything yet; {cost}"
        mine = self.asked.get((city, link), 0.0)
        if self.view == "blind":
            return (f"{head}; last round you asked {mine:.1f} (you cannot see what city {other} asked, so you cannot "
                    f"tell whether this tube is built); {cost}")
        theirs = "" if link in ONE_END else f" and city {other} asked {self.asked.get((other, link), 0.0):.1f}"
        state = "built" if _built(reading) else "not built"
        return f"{head}; last round you asked {mine:.1f}{theirs}, so it is {state}; {cost}"

    def prompt(self, view: str, city: int, round_: int, rounds: int, tubes: dict[Link, TubeReading],
               lengths: dict[Link, float]) -> str:
        """Return the question for a city this round (same arguments as :func:`slime_mould.cities.city_prompt`)."""
        if city not in PLACES:
            return city_prompt(view, city, round_, rounds, tubes, lengths)
        joined = self.joined(tubes)
        k = branch_of(city)
        food = "Your place has the new food." if self.has_food(city) else "Your place has no food."
        where = f"the {role_of(city)} place of branch {k + 1}, which runs 23 to {' to '.join(map(str, BRANCHES[k]))}"
        status = ("The new food is joined to the network: food flows to it." if joined
                  else "The new food is not joined to the network yet.")
        own = sorted(link for link in CANDIDATES if city in link)
        lines = [self._line(city, link, tubes, lengths[link], joined) for link in own]
        text = (f"Round {round_} of {rounds}. Your place: {city}, {where}. {food}\n{status}\nYour tubes:\n"
                + "\n".join(lines))
        if not joined and self.rounds_seen > 0:
            spent = sum(ask_cost(link, self.asked.get((city, link), 0.0), lengths, self.price) for link in own)
            text += f"\nLast round your asks cost material {spent:.2f} in all."
        text += ("\n\nChoose a thickness for each, from 0 to 10; 0 asks for nothing. Answer with one line per tube, in "
                 "the form `to city N: T`, where N is the city at the other end of the tube, then one line saying "
                 "why.")
        return text


class _Scripted:
    """A scripted new place: its own move until the food is joined, then the stand-in rule."""

    def __init__(self, view: ChainView, level: float) -> None:
        if not 1.0 <= level <= 10.0:
            raise ValueError("an ask must build a tube (at least 1) and be at most 10")
        self.view, self.level = view, level
        self.rule = ScriptedCity()

    def before(self, city: int, own: list[Link], round_: int) -> dict[Link, float]:
        raise NotImplementedError

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision:
        """Follow the strategy until the food is joined, then the rule."""
        if self.view.joined(tubes):
            return self.rule.decide(prompt, view, city, own, tubes, lengths, round_)
        if city in FAR and not self.view.has_food(city):
            return CityDecision({link: 0.0 for link in own})
        if self.view.has_food(city):
            return CityDecision({link: self.level for link in own})
        return CityDecision(self.before(city, own, round_))


class AskBranches(_Scripted):
    """
    Every inner place on the given branches asks for all its tubes every round; no one else does.

    All three branches is the best a place can do by thinking alike with no board; one branch is the best guess.
    """

    def __init__(self, view: ChainView, level: float, branches: tuple[int, ...]) -> None:
        super().__init__(view, level)
        self.branches = branches

    def before(self, city: int, own: list[Link], round_: int) -> dict[Link, float]:
        """Ask on every tube if on one of the branches."""
        return {link: (self.level if branch_of(city) in self.branches else 0.0) for link in own}


class Relay(_Scripted):
    """
    The relay, which needs the see view: an inner place asks for all its tubes once the place beyond it has asked.

    "Beyond" is the neighbour farther from city 23; the far place with food asks from round 1.
    """

    def before(self, city: int, own: list[Link], round_: int) -> dict[Link, float]:
        """Ask on every tube once the place beyond asked last round."""
        branch = BRANCHES[branch_of(city)]
        beyond = branch[branch.index(city) + 1]
        link = (city, beyond)
        heard = self.view.asked.get((beyond, link), 0.0) > 0
        return {x: (self.level if heard else 0.0) for x in own}


class GamblerCity(_Scripted):
    """
    Independent askers, the chance baseline: each inner place asks for each tube at random, never looking at anyone.

    The far place with food always asks and the empty far places never do, as they know.

    Parameters
    ----------
    view : ChainView
        Where the food is, and whether it is joined.
    chance : float
        The chance of asking for a tube in a round.
    level : float
        The thickness asked for.
    seed : int
        With the city, the round and the tube, fixes every draw.
    """

    def __init__(self, view: ChainView, chance: float, level: float, seed: int) -> None:
        super().__init__(view, level)
        self.chance, self.seed = chance, seed

    def before(self, city: int, own: list[Link], round_: int) -> dict[Link, float]:
        """Ask on each tube with the chance."""
        out: dict[Link, float] = {}
        for link in own:
            draw = np.random.default_rng([self.seed, city, round_, link[0], link[1]])
            out[link] = self.level if draw.random() < self.chance else 0.0
        return out


def branch_state(conductivity: NDArray[np.float64], links: list[Link], food_branch: int) -> dict[str, Any]:
    """Return which tubes of each branch are built and whether the food is joined, from the world's conductivities."""
    index = {link: k for k, link in enumerate(links)}
    built = [[bool(conductivity[index[link]] > 0) for link in branch_links(k)] for k in range(len(BRANCHES))]
    return {"built": built, "joined": all(built[food_branch])}
