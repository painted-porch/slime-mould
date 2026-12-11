"""
The tube network on a Marcus board, through the kernel's public tools only.

Every tube between two cities is one subject on the board, ``link.<i>.<j>``
with ``i < j``. Three kinds of agent post opinions (``give_opinion``) on it,
each naming the round:

- The world posts the tube's conductivity for the round and its growth
  signal: the tube's expected response ``f(|Q|)`` over every source-sink
  pair, which only the world can work out, since flow depends on the whole
  network (as the piano world worked out the load's motion).
- Each of the tube's two cities posts the conductivity it chooses for the tube
  next round.

The world then sets each tube to the mean of its two cities' choices. Numbers
are written at full precision (Python's shortest exact form), so a round
through the board can match a round in memory bit for bit.

A reader makes one ``query_project_history`` call for the opinions posted
since the round began; the kernel groups them by subject and counts distinct
agents, and the read checks that count against the marks that name the round.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

_WORLD = re.compile(r"^round (\d+): conductivity (\S+), growth signal (\S+), mean flow (\S+?)"
                    r"(?:, material (\S+), pumping work (\S+))?$")
_CITY = re.compile(r"^round (\d+): city (\d+) sets conductivity (\S+)$")
_SUBJECT = re.compile(r"^link\.(\d+)\.(\d+)$")

Link = tuple[int, int]


class ToolClient(Protocol):
    """An MCP client with ``call_tool``, as marcus-toolkit provides."""

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None: ...


class BoardError(RuntimeError):
    """The kernel refused a call, gave no readable reply, or contradicted itself."""


def subject(link: Link) -> str:
    """Return a tube's subject on the board."""
    i, j = sorted(link)
    return f"link.{i}.{j}"


def encode_world(round_: int, conductivity: float, signal: float, flow: float, material: float | None = None,
                 work: float | None = None) -> str:
    """
    Return the world's mark for a tube: the round, its conductivity, growth signal and mean flow, and optionally
    the material it costs and the work needed to push its flow through.
    """
    text = f"round {round_}: conductivity {conductivity!r}, growth signal {signal!r}, mean flow {flow!r}"
    if material is not None and work is not None:
        text += f", material {material!r}, pumping work {work!r}"
    return text


def encode_city(round_: int, city: int, conductivity: float) -> str:
    """Return a city's mark for a tube: the round, the city, and the conductivity it chooses."""
    return f"round {round_}: city {city} sets conductivity {conductivity!r}"


@dataclass
class TubeReading:
    """
    One tube as read from the board for one round.

    Attributes
    ----------
    conductivity, signal, flow : float or None
        The world's mark, if posted.
    material, work : float or None
        The tube's material cost and the work to push its flow through, when the world posts them.
    cities : dict
        Each city's chosen conductivity, by city number.
    """

    conductivity: float | None = None
    signal: float | None = None
    flow: float | None = None
    cities: dict[int, float] = field(default_factory=dict)
    material: float | None = None
    work: float | None = None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class LinkBoard:
    """
    The tube network on a Marcus kernel, as one agent sees it.

    Parameters
    ----------
    client : ToolClient
        A connected MCP client on the agent's own session.
    project_id : str
        The network's project id.
    log : callable, optional
        Receives one record per call: tool, milliseconds, ok.
    clock : callable, optional
        Returns the instant a round begins, in the form the kernel's ``since`` filter reads.
    """

    def __init__(self, client: ToolClient, project_id: str, log: Callable[[dict[str, Any]], None] | None = None,
                 clock: Callable[[], str] = _utc_now) -> None:
        self.client, self.project_id, self.log, self.clock = client, project_id, log, clock

    def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        begun = time.perf_counter()
        reply = self.client.call_tool(tool, args)
        if self.log is not None:
            self.log({"at": round(time.time(), 3), "tool": tool, "ms": round((time.perf_counter() - begun) * 1000, 1),
                      "ok": reply is not None and reply.get("success") is not False})
        if reply is None:
            raise BoardError(f"{tool}: no readable reply ({getattr(self.client, 'last_error', '')})")
        return reply

    def register(self, agent: str, role: str) -> None:
        """Register an agent with the network's project."""
        reply = self._call("register_agent", {"agent_id": agent, "name": agent, "role": role, "skills": [role],
                                              "project_id": self.project_id})
        if reply.get("success") is not True:
            raise BoardError(f"register_agent refused {agent}: {reply}")

    def mark_round(self) -> str:
        """Return the instant a round begins; marks posted after it belong to that round."""
        return self.clock()

    def _post(self, agent: str, link: Link, text: str) -> None:
        reply = self._call("give_opinion", {"agent_id": agent, "subject": subject(link), "what": text})
        if reply.get("success") is not True:
            raise BoardError(f"give_opinion refused {agent} on {subject(link)}: {reply}")

    def post_world(self, agent: str, round_: int, link: Link, conductivity: float, signal: float, flow: float,
                   material: float | None = None, work: float | None = None) -> None:
        """Post the world's mark for a tube."""
        self._post(agent, link, encode_world(round_, conductivity, signal, flow, material, work))

    def post_city(self, agent: str, round_: int, city: int, link: Link, conductivity: float) -> None:
        """Post a city's chosen conductivity for one of its tubes."""
        self._post(agent, link, encode_city(round_, city, conductivity))

    def read(self, since: str, round_: int) -> dict[Link, TubeReading]:
        """
        Read every tube's marks for a round.

        Parameters
        ----------
        since : str
            The instant the round began (from :meth:`mark_round`).
        round_ : int
            The round; marks naming another round are not counted.

        Returns
        -------
        dict
            Each tube's reading, by its pair of cities.

        Raises
        ------
        BoardError
            If the read is refused, a mark cannot be read, or the kernel's count of agents on a tube disagrees
            with the marks that name the round.
        """
        reply = self._call("query_project_history", {"project_id": self.project_id, "query_type": "opinions",
                                                     "since": since})
        if reply.get("success") is not True:
            raise BoardError(f"read of the board refused: {reply}")
        if "total_subjects" in reply and int(reply["total_subjects"]) != len(reply.get("data") or []):
            raise BoardError(f"the read returned {len(reply.get('data') or [])} of {reply['total_subjects']} subjects")
        tubes: dict[Link, TubeReading] = {}
        for entry in reply.get("data") or []:
            match = _SUBJECT.match(str(entry.get("subject") or ""))
            if match is None:
                continue
            link = (int(match.group(1)), int(match.group(2)))
            reading = TubeReading()
            authors: set[str] = set()
            for row in entry.get("opinions") or []:
                text = str(row.get("what") or "")
                world, city = _WORLD.match(text), _CITY.match(text)
                if world is None and city is None:
                    raise BoardError(f"{subject(link)}: unreadable mark {text!r}")
                if world is not None and int(world.group(1)) == round_:
                    reading.conductivity, reading.signal, reading.flow = (
                        float(world.group(2)), float(world.group(3)), float(world.group(4)))
                    if world.group(5) is not None:
                        reading.material, reading.work = float(world.group(5)), float(world.group(6))
                    authors.add(str(row.get("agent_id")))
                elif city is not None and int(city.group(1)) == round_:
                    reading.cities[int(city.group(2))] = float(city.group(3))
                    authors.add(str(row.get("agent_id")))
            if int(entry.get("count") or 0) != len(authors):
                raise BoardError(f"{subject(link)}: the kernel counts {entry.get('count')} agents since {since}, "
                                 f"but {len(authors)} marks name round {round_}")
            tubes[link] = reading
        return tubes
