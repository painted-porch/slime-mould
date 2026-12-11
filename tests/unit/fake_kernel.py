"""
A stand-in for a Marcus kernel's opinion tools, shared by the unit tests.
"""

import threading
from typing import Any


class FakeKernel:
    """Keeps opinions in order and groups them by subject, counting distinct agents, as the kernel does."""

    def __init__(self) -> None:
        self.opinions: list[dict[str, Any]] = []
        self.registered: dict[str, str] = {}
        self.clock = 0
        self.lock = threading.Lock()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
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
