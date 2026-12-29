"""Return conditions: when something that waits should come back. Design: docs/time.md."""

from collections.abc import Collection
from datetime import datetime

from mcr.beliefs import holds
from mcr.records import After, AllOf, Changes, Claim, Condition, Holds, Mentions
from mcr.state import State


def occurrences_due(condition: After, now: datetime) -> int:
    if now < condition.at:
        return 0
    return 1 if condition.every is None else 1 + (now - condition.at) // condition.every


def is_true(
    state: State,
    origin: str,
    condition: Condition,
    new_observations: Collection[str],
    changed: Collection[object],
) -> bool:
    match condition:
        case After():
            return condition.at <= state.time
        case Holds():
            return holds(state, condition.claim)
        case Changes():
            return condition.topic in changed and origin not in new_observations
        case Mentions():
            return any(
                mentions(state, id_, condition.text) for id_ in new_observations if id_ != origin
            )
        case AllOf():
            return all(
                is_true(state, origin, inner, new_observations, changed)
                for inner in condition.conditions
            )


def mentions(state: State, observation_id: str, text: str) -> bool:
    item = state.observations[observation_id].input
    wanted = text.casefold()
    subjects = [claim.subject.casefold() for claim in item.claims or ()]
    return wanted in item.content.casefold() or wanted in subjects


def describe(condition: Condition) -> str:
    match condition:
        case Holds():
            return say(condition.claim)
        case Changes():
            return f"{condition.topic.subject} {condition.topic.attribute} changed"
        case Mentions():
            return f"{condition.text} was mentioned"
        case AllOf():
            return " and ".join(describe(inner) for inner in condition.conditions)
        case After():
            return f"{condition.at.isoformat()} came"


def say(claim: Claim) -> str:
    return f"{claim.subject} {claim.attribute} is {claim.value}"
