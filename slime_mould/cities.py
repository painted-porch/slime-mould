"""
City agents with minds of their own: what each is told, what it sees, how its answer is read, and what it costs.

A rule city of step 3 sets each tube's conductivity from the world's growth
signal. An AI city instead sees, for each of its own tubes, the city at the
other end, the tube's length in kilometres, its current thickness on a 0 to 10
scale, the mean flow it carried, and the two costs the world works out: the
material the tube uses, which grows with the square root of its thickness, and
the work needed to push its flow through, which halves when its thickness
doubles. It chooses a new thickness for each. It is told what the network is
for, in plain words, that a city whose tubes all die is cut off for good, and
never the rule, and never that the network will be scored on surviving a cut
tube.

Thickness is conductivity times 10. A tube takes the mean of its two cities'
choices; a tube whose mean falls below :data:`DEAD_BELOW` dies for good.

Views (what a city sees):

- ``local``: its own tubes only, as a patch of slime mould does.
- ``whole``: also every living tube in the network.
- ``ablation``: as local, with every word about slime moulds, food, Tokyo and
  cities replaced by abstract nodes, links and flow, so the model cannot recall
  the published experiment or the rail map.
- ``voting``: one choice only, with no flows (geometry alone), the network
  being whatever those independent choices add up to.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from slime_mould.board import Link, TubeReading

#: The thickness below which a tube dies, on the 0 to 10 scale.
DEAD_BELOW = 0.5
VIEWS = ("local", "whole", "ablation", "voting")
KEY_VARIABLE = "CLAUDE_API_KEY"
MAX_TOKENS = 1024
CALL_SECONDS = 90.0
RETRIES = 5

FRAMED = """You are one city's part of a slime mould. The slime mould is a single living network of tubes that \
has grown between food sources placed at 33 cities around Tokyo. Food-carrying fluid flows through the tubes \
between the food sources.

Two costs pull against each other. Pushing food through a tube takes work, and the thinner the tube, the more \
work: halving a tube's thickness doubles the work to push the same flow through it. Keeping a tube costs \
material, which grows with the square root of its thickness: a tube four times as thick uses twice the material.

Each round you choose how thick each of your city's tubes should be, from 0 to 10. A tube between two cities \
takes the average of the two cities' choices. A tube whose average falls below 0.5 dies and cannot grow back. A \
city whose tubes have all died is cut off from food for good.

The network should move food between every pair of cities while keeping the total of material and pumping work \
as low as possible.

Answer exactly in the form asked."""

ABSTRACT = """You are one node of a network of links that carries flow between 33 nodes.

Two costs pull against each other. Pushing flow through a link takes work, and the thinner the link, the more \
work: halving a link's thickness doubles the work to push the same flow through it. Keeping a link costs \
material, which grows with the square root of its thickness: a link four times as thick uses twice the material.

Each round you choose how thick each of your node's links should be, from 0 to 10. A link between two nodes \
takes the average of the two nodes' choices. A link whose average falls below 0.5 is removed and cannot be added \
back. A node whose links have all been removed is cut off from the flow for good.

The network should move flow between every pair of nodes while keeping the total of material and pumping work \
as low as possible.

Answer exactly in the form asked."""


GOALS = ("default", "tolerant", "chain")
TOLERANT_FRAMED = ("The network must also keep every city reachable if any single tube fails.")
TOLERANT_ABSTRACT = ("The network must also keep every node reachable if any single link fails.")


def system_prompt(view: str, goal: str = "default") -> str:
    """
    Return what every city of a colony is told once.

    Parameters
    ----------
    view : str
        What a city sees; ``ablation`` uses the abstract words.
    goal : str
        ``default``, or ``tolerant``: the network must also keep every city reachable if any single tube fails, a
        goal no one tube's costs show.
    """
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; use one of {VIEWS}")
    if goal not in GOALS:
        raise ValueError(f"unknown goal {goal!r}; use one of {GOALS}")
    text = ABSTRACT if view == "ablation" else FRAMED
    if goal == "tolerant":
        anchor = "as low as possible."
        extra = TOLERANT_ABSTRACT if view == "ablation" else TOLERANT_FRAMED
        text = text.replace(anchor, f"{anchor} {extra}", 1)
    if goal == "chain":
        if view == "ablation":
            raise ValueError("the chain task has no abstract wording")
        from slime_mould.chain import CHAIN_TEXT

        text = text.replace("as low as possible.", f"as low as possible.\n\n{CHAIN_TEXT}", 1)
    return text


@dataclass(frozen=True)
class Words:
    """The nouns a prompt uses."""

    place: str
    places: str
    tube: str
    unit: str


FRAMED_WORDS = Words("city", "cities", "tube", "km")
ABSTRACT_WORDS = Words("node", "nodes", "link", "units")


def _thickness(conductivity: float | None) -> float:
    return round(10.0 * (conductivity or 0.0), 1)


def city_prompt(view: str, city: int, round_: int, rounds: int, tubes: dict[Link, TubeReading],
                lengths: dict[Link, float]) -> str:
    """
    Return the question a city is asked in a round.

    Parameters
    ----------
    view : str
        ``local``, ``whole``, ``ablation`` or ``voting``.
    city : int
        The asking city.
    round_, rounds : int
        This round and the most there will be.
    tubes : dict
        Every living tube's world mark this round, by its pair of cities.
    lengths : dict
        Every tube's length, in kilometres (or units, in the ablation).
    """
    w = ABSTRACT_WORDS if view == "ablation" else FRAMED_WORDS
    own = sorted(link for link in tubes if city in link)
    lines = []
    for link in own:
        other = link[0] if link[1] == city else link[1]
        r = tubes[link]
        line = f"- to {w.place} {other}: {lengths[link]:.0f} {w.unit} long, thickness {_thickness(r.conductivity):.1f}"
        if view != "voting":
            line += f", carried an average flow of {r.flow or 0.0:.2f}"
            if r.material is not None and r.work is not None:
                line += f"; material {r.material:.2f}, pumping work {r.work:.2f}"
        lines.append(line)
    head = (f"This is your only choice. Your {w.place}: {city}." if view == "voting"
            else f"Round {round_} of at most {rounds}. Your {w.place}: {city}.")
    text = f"{head}\nYour {w.tube}s:\n" + "\n".join(lines)
    if view == "voting":
        text += "\n\nNo flow has been measured yet."
    if view == "whole":
        everyone = [f"- {a}-{b}: {lengths[(a, b)]:.0f} {w.unit}, thickness {_thickness(r.conductivity):.1f}, "
                    f"flow {r.flow or 0.0:.2f}, material {r.material or 0.0:.2f}, work {r.work or 0.0:.2f}"
                    for (a, b), r in sorted(tubes.items())]
        text += (f"\n\nEvery living {w.tube} in the network ({w.place} pair, length, thickness, flow, material, "
                 f"pumping work):\n" + "\n".join(everyone))
        total_m = sum(r.material or 0.0 for r in tubes.values())
        total_w = sum(r.work or 0.0 for r in tubes.values())
        text += f"\nNetwork totals: material {total_m:.1f}, pumping work {total_w:.1f}."
    final = " the thickness each should end with" if view == "voting" else " a thickness for each"
    text += (f"\n\nChoose{final}, from 0 to 10; 0 lets the {w.tube} die. Answer with one line per {w.tube}, "
             f"in the form `to {w.place} N: T`, where N is the {w.place} at the other end of the {w.tube}, "
             f"then one line saying why.")
    return text


def parse_choices(text: str, city: int, own: list[Link], view: str) -> tuple[dict[Link, float], list[str]]:
    """
    Read a city's answer.

    Returns
    -------
    tuple
        The chosen thickness for each tube named (clamped to 0 to 10), and the problems found: tubes not named,
        numbers out of range, or names of tubes the city does not have.
    """
    word = "node" if view == "ablation" else "city"
    found: dict[Link, float] = {}
    problems: list[str] = []
    others = {(link[0] if link[1] == city else link[1]): link for link in own}
    for match in re.finditer(rf"\b{word}\s+(\d+)\s*[:=]\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE):
        other, value = int(match.group(1)), float(match.group(2))
        if other not in others:
            problems.append(f"named {word} {other}, not a neighbour")
            continue
        if not 0.0 <= value <= 10.0:
            problems.append(f"{word} {other}: {value} out of range")
            value = min(10.0, max(0.0, value))
        found.setdefault(others[other], value)
    problems += [f"no choice for {word} {o}" for o, link in others.items() if link not in found]
    return found, problems


@dataclass
class CityDecision:
    """One city's decision in a round, with the record of how it was made."""

    thickness: dict[Link, float]
    problems: list[str] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)


class ScriptedCity:
    """
    A free stand-in that sets each tube to its own best thickness, to test everything around a model.

    From the tube's shown material ``m = B sqrt(t)`` and pumping work ``w = A / t`` at thickness ``t``, the thickness
    that minimises ``A / t + B sqrt(t)`` is ``(2 A / B) ** (2 / 3)``. In the voting view (no flows) it keeps its two
    shortest tubes at 6 and lets the others go.
    """

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision:
        """Choose without a model."""
        if view == "voting":
            keep = sorted(own, key=lambda link: lengths[link])[:2]
            return CityDecision({link: (6.0 if link in keep else 0.0) for link in own})
        out = {}
        for link in own:
            r = tubes[link]
            t = 10.0 * (r.conductivity or 0.0)
            if t > 0 and r.material and r.work == 0.0:
                # A built tube that carries no flow at all (a route not yet joined to food): let it go.
                out[link] = 0.0
                continue
            if not r.material or not r.work or t <= 0:
                out[link] = t
                continue
            a, b = r.work * t, r.material / math.sqrt(t)
            out[link] = round(min(10.0, (2.0 * a / b) ** (2.0 / 3.0)), 2)
        return CityDecision(out)


class NoisyCity:
    """
    The stand-in with the AI cities' measured habits, to test whether a mixed colony's gain needs intelligence.

    Thinking AI cities shown true flows pick the stand-in's thickness at the median, scattered about it (the log of
    their choice over the stand-in's has a spread of 0.27), keep about 72% of the tubes the stand-in would let die,
    just alive at 0.5 to 0.7, and very rarely let a tube die that the stand-in keeps (about 0.5%; M-0202,
    ``~/marcus-experiments/slime-mould/step5-noise``). This copies those three habits with no model.

    Parameters
    ----------
    scatter : float
        Spread of the log of the choice over the stand-in's.
    rescue : float
        Chance of keeping a tube the stand-in would let die, at a thickness drawn evenly from 0.5 to 0.7.
    kill : float
        Chance of letting a tube die that the stand-in would keep.
    seed : int
        With the city, the round and the tube, fixes every draw, so a run repeats whatever order cities answer in.
    """

    def __init__(self, scatter: float, rescue: float, kill: float, seed: int) -> None:
        self.scatter, self.rescue, self.kill, self.seed = scatter, rescue, kill, seed
        self.rule = ScriptedCity()

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision:
        """Choose as the stand-in would, then apply the habits."""
        base = self.rule.decide(prompt, view, city, own, tubes, lengths, round_).thickness
        out = {}
        for link, best in base.items():
            draw = np.random.default_rng([self.seed, city, round_, link[0], link[1]])
            u, z, keep_at = draw.random(), draw.standard_normal(), draw.uniform(0.5, 0.7)
            if best < DEAD_BELOW:
                alive = (tubes[link].conductivity or 0.0) > 0
                out[link] = round(keep_at, 2) if alive and u < self.rescue else best
            elif u < self.kill:
                out[link] = 0.0
            else:
                out[link] = round(min(10.0, best * math.exp(self.scatter * z)), 2)
        return CityDecision(out)


class MixedCities:
    """
    Some cities decided by one decider (an AI), the rest by another (the stand-in): the mixed colony.

    Parameters
    ----------
    ai, rule : Any
        The two deciders.
    ai_cities : set of int
        The cities the first decides for.
    """

    def __init__(self, ai: Any, rule: Any, ai_cities: set[int]) -> None:
        self.ai, self.rule, self.ai_cities = ai, rule, ai_cities

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision:
        """Send the city to its decider."""
        chosen = self.ai if city in self.ai_cities else self.rule
        decision: CityDecision = chosen.decide(prompt, view, city, own, tubes, lengths, round_)
        return decision


class BudgetSpent(RuntimeError):
    """The stop line is reached; no call was sent."""


class BrainFailure(RuntimeError):
    """A call failed in a way no retry can mend."""


def price_usd(prices: tuple[float, float], usage: dict[str, int]) -> float:
    """Price one call: input (cache writes 1.25 times, reads 0.1 times) and output, per million tokens."""
    fresh = usage.get("input_tokens", 0) + 1.25 * usage.get("cache_write_tokens", 0) + 0.1 * usage.get(
        "cache_read_tokens", 0)
    return (fresh * prices[0] + usage.get("output_tokens", 0) * prices[1]) / 1_000_000


class Budget:
    """A stop line in dollars, safe across threads; a call's worst case is reserved before it is sent."""

    def __init__(self, cap_usd: float) -> None:
        if cap_usd <= 0:
            raise ValueError("a run with a model needs a stop line above zero dollars")
        self.cap_usd, self.spent, self.unconfirmed, self.reserved, self.calls = cap_usd, 0.0, 0.0, 0.0, 0
        self.tokens = {"input_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0}
        self.stopped_at_cap = False
        self._lock = threading.Lock()

    def reserve(self, usd: float) -> None:
        """Set money aside, or raise :class:`BudgetSpent`."""
        with self._lock:
            if self.spent + self.unconfirmed + self.reserved + usd > self.cap_usd:
                self.stopped_at_cap = True
                raise BudgetSpent(f"stop line of ${self.cap_usd:.2f} reached (${self.spent:.4f} spent)")
            self.reserved += usd

    def release(self, held: float) -> None:
        """Give back a reservation for a call certainly not billed."""
        with self._lock:
            self.reserved = max(0.0, self.reserved - held)

    def forfeit(self, held: float) -> None:
        """Keep a reservation for a call that may have been billed."""
        with self._lock:
            self.reserved = max(0.0, self.reserved - held)
            self.unconfirmed += held

    def settle(self, held: float, actual: float, usage: dict[str, int]) -> None:
        """Replace a reservation with what the call cost."""
        with self._lock:
            self.reserved = max(0.0, self.reserved - held)
            self.spent += actual
            self.calls += 1
            for key in self.tokens:
                self.tokens[key] += usage.get(key, 0)

    def summary(self) -> dict[str, Any]:
        """Return the bill."""
        with self._lock:
            return {"cap_usd": self.cap_usd, "spent_usd": round(self.spent, 6),
                    "unconfirmed_usd": round(self.unconfirmed, 6), "calls": self.calls, **self.tokens,
                    "stopped_at_cap": self.stopped_at_cap}


class ModelCity:
    """
    A language model deciding for every city of one colony.

    Parameters
    ----------
    client : Any
        An ``anthropic.Anthropic`` client making one attempt per call.
    model : str
        The model id.
    view : str
        The colony's view; sets the system prompt.
    budget : Budget
        The colony's stop line.
    prices : tuple of float
        Dollars per million input and output tokens.
    max_tokens : int
        The longest answer; a model that thinks first spends part of it thinking.
    thinking : str
        ``default`` (the model's own setting) or ``disabled`` (answer without thinking first).
    """

    def __init__(self, client: Any, model: str, view: str, budget: Budget, prices: tuple[float, float],
                 max_tokens: int = MAX_TOKENS, thinking: str = "default", goal: str = "default") -> None:
        if thinking not in ("default", "disabled"):
            raise ValueError(f"unknown thinking setting {thinking!r}; use default or disabled")
        self.client, self.model, self.view, self.budget, self.prices = client, model, view, budget, prices
        self.system, self.max_tokens, self.thinking = system_prompt(view, goal), max_tokens, thinking
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def worst_case_usd(self, prompt: str) -> float:
        """An upper bound on one call: a token for every two characters, all cache-written, a full answer."""
        return price_usd(self.prices, {"cache_write_tokens": math.ceil((len(self.system) + len(prompt)) / 2),
                                       "output_tokens": self.max_tokens})

    def ask(self, prompt: str, row: dict[str, Any]) -> str | None:
        """
        Send one prompt and return the answer's text, or None when the call failed; ``row`` gets the record.

        A call refused for a rate limit or an overloaded service is retried (such refusals are not billed); a call
        that may have been billed and got no reply keeps its reservation.
        """
        import anthropic

        held = self.worst_case_usd(prompt)
        self.budget.reserve(held)
        begun = time.perf_counter()
        request: dict[str, Any] = {
            "model": self.model, "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}]}
        if self.thinking == "disabled":
            request["thinking"] = {"type": "disabled"}
        reply = None
        for attempt in range(RETRIES + 1):
            try:
                reply = self.client.messages.create(**request)
                break
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
                    anthropic.BadRequestError) as error:
                self.budget.release(held)
                raise BrainFailure(f"{type(error).__name__}: {error}") from error
            except (anthropic.RateLimitError, anthropic.APIStatusError) as error:
                status = getattr(error, "status_code", 0)
                if status in (429, 529) and attempt < RETRIES:
                    time.sleep(min(30.0, 2.0 ** attempt))
                    continue
                if status in (429, 529):
                    self.budget.release(held)
                else:
                    self.budget.forfeit(held)
                row.update({"ok": False, "error": f"{type(error).__name__} {status}"})
                return None
            except anthropic.APIConnectionError as error:
                self.budget.forfeit(held)
                row.update({"ok": False, "error": f"no connection: {error}"})
                return None
        assert reply is not None
        usage = {"input_tokens": int(reply.usage.input_tokens),
                 "cache_write_tokens": int(getattr(reply.usage, "cache_creation_input_tokens", 0) or 0),
                 "cache_read_tokens": int(getattr(reply.usage, "cache_read_input_tokens", 0) or 0),
                 "output_tokens": int(reply.usage.output_tokens)}
        usd = price_usd(self.prices, usage)
        self.budget.settle(held, usd, usage)
        text = "".join(b.text for b in reply.content if getattr(b, "type", "") == "text")
        row.update({"answer": text, **usage, "usd": usd, "stop_reason": getattr(reply, "stop_reason", None),
                    "ms": round((time.perf_counter() - begun) * 1000, 1)})
        return text

    def decide(self, prompt: str, view: str, city: int, own: list[Link], tubes: dict[Link, TubeReading],
               lengths: dict[Link, float], round_: int) -> CityDecision:
        """Ask the model for the city's tube thicknesses this round."""
        row: dict[str, Any] = {"at": round(time.time(), 3), "city": city, "round": round_, "asked": prompt}
        text = self.ask(prompt, row)
        if text is None:
            return self._keep(CityDecision({}, [f"call failed: {row.get('error')}"], row))
        chosen, problems = parse_choices(text, city, own, view)
        if row.get("stop_reason") == "refusal":
            chosen, problems = {}, ["refused"]
        if row.get("stop_reason") == "max_tokens" and not chosen:
            problems = ["answer cut off at the token cap before any choice", *problems]
        row.update({"ok": not problems, "chosen": {f"{a}-{b}": v for (a, b), v in chosen.items()},
                    "problems": problems})
        return self._keep(CityDecision(chosen, problems, row))

    def _keep(self, decision: CityDecision) -> CityDecision:
        with self._lock:
            self.records.append(decision.record)
        return decision


def provider_client(timeout: float = CALL_SECONDS) -> Any:
    """Build the provider client from the key in the environment, making one attempt per call."""
    import anthropic

    key = os.environ.get(KEY_VARIABLE)
    if not key:
        raise RuntimeError(f"{KEY_VARIABLE} is not set; a run with a model needs the provider key")
    return anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=0)
