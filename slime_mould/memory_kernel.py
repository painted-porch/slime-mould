"""
A board kept in memory, for free baselines that run the same board code as a real Marcus kernel.

It answers the three tools the board uses (``register_agent``, ``give_opinion`` and
``query_project_history`` for opinions) as the kernel does: opinions kept in order,
grouped by subject, each group counting its distinct agents. Time is a counter, so
"since" is the count at a round's start. It stands in for the kernel only where the
kernel itself is not what is being measured; every claim about the board's behaviour
rests on runs against the real kernel.
"""

from __future__ import annotations

import threading
from typing import Any

from slime_mould.board import LinkBoard


class MemoryKernel:
    """The three board tools, answered in memory."""

    def __init__(self) -> None:
        self.opinions: list[dict[str, Any]] = []
        self.registered: dict[str, str] = {}
        self.clock = 0
        self.lock = threading.Lock()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """Answer one tool call."""
        with self.lock:
            if name == "register_agent":
                self.registered[arguments["agent_id"]] = arguments["project_id"]
                return {"success": True}
            if name == "give_opinion":
                if arguments["agent_id"] not in self.registered:
                    return {"success": False, "error": "not registered"}
                self.clock += 1
                self.opinions.append({"agent_id": arguments["agent_id"], "subject": arguments["subject"],
                                      "what": arguments["what"], "at": self.clock})
                return {"success": True}
            if name == "query_project_history":
                since = int(arguments.get("since") or 0)
                groups: dict[str, list[dict[str, Any]]] = {}
                for o in self.opinions:
                    if o["at"] >= since:
                        groups.setdefault(o["subject"], []).append(o)
                data = [{"subject": s, "count": len({r["agent_id"] for r in rows}),
                         "opinions": [{"agent_id": r["agent_id"], "what": r["what"]} for r in rows]}
                        for s, rows in groups.items()]
                return {"success": True, "data": data, "total_subjects": len(data)}
            return None

    def board(self, agent: str, role: str, project_id: str = "memory") -> LinkBoard:
        """Register an agent and return its board session."""
        b = LinkBoard(self, project_id, clock=lambda: str(self.clock + 1))
        b.register(agent, role)
        return b
