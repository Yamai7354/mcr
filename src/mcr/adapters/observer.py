"""Queue public metadata after commit. Drain explicitly outside the cognitive step."""

from collections import deque
from datetime import datetime


class Outbox:
    def __init__(self, session):
        if not session:
            raise ValueError("Supply a stable session ID")
        self.session = session
        self._pending = deque()

    @property
    def pending(self):
        return len(self._pending)

    def enqueue(self, entry, *, fallback_time):
        actor = entry["instance"]
        when = entry.get("clock", {}).get("world")
        self._pending.append(
            dict(
                source_system="mcr",
                source_event_id=f"{self.session}/{actor}/{entry['entry']}",
                session_id=self.session,
                source_event_type=entry["kind"],
                category="cognition",
                occurred_at=datetime.fromisoformat(when) if when else fallback_time,
                safe_payload={
                    "instance": actor,
                    "step": entry.get("step"),
                    "entry": entry["entry"],
                },
            )
        )

    def flush(self, service):
        while self._pending:
            item = self._pending[0]
            result = service.record(**item)
            if result.status not in ("admitted", "duplicate"):
                raise RuntimeError(f"Observer returned {result.status}")
            self._pending.popleft()
