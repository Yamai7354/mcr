"""Scoped exceptions to usual patterns. Design: docs/phase-4-contracts.md C1."""

from datetime import datetime

from mcr.beliefs import same_value
from mcr.records import Claim, Topic
from mcr.state import State


def matching(state: State, topic: Topic, scope: str, now: datetime | None) -> dict | None:
    found = []
    for item in state.exceptions.values():
        if item.get("status") != "held":
            continue
        if item.get("subject") != topic.subject or item.get("attribute") != topic.attribute:
            continue
        if item.get("scope") and item.get("scope") != scope:
            continue
        if not state.is_live(item["source"]):
            continue
        until = item.get("until")
        if until and now is not None and datetime.fromisoformat(until) <= now:
            continue
        found.append(item)
    found.sort(key=lambda item: state.observations[item["source"]].number)
    return found[-1] if found else None


def expected(state: State, claim: Claim, scope: str) -> bool:
    """Whether a usual claim still applies here. An exception can withhold it."""
    exception = matching(state, claim.topic, scope, state.now)
    if exception is None:
        return True
    return same_value(exception.get("instead"), claim.value)
