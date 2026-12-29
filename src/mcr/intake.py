"""Deciding what to do with each input a host sends: accept, ignore or refuse."""

import math
from collections.abc import Iterable
from typing import Any

from mcr.records import (
    ACTIVE_GOAL,
    After,
    AllOf,
    Claim,
    Condition,
    GoalRequest,
    Input,
    IntakeOutcome,
    IntakeResult,
    Mentions,
    Observation,
    ThoughtRequest,
)
from mcr.state import State
from mcr.thoughts import exists


def receive(state: State, item: Input) -> IntakeResult:
    """Record one input. Its effect on beliefs and goals is applied afterwards."""
    reasons = _problems(state, item)
    known = state.by_ref.get(item.ref)
    if not reasons and known and not _same_message(state.observations[known].input, item):
        reasons = [f"source ID {item.source_id} was already used for different content"]
    if reasons:
        result = IntakeResult(state.steps, item, IntakeOutcome.REJECTED, reasons=tuple(reasons))
    elif known:
        result = IntakeResult(state.steps, item, IntakeOutcome.DUPLICATE, known)
    else:
        result = IntakeResult(state.steps, item, IntakeOutcome.ACCEPTED, _accept(state, item).id)
    state.intake.append(result)
    return result


def _accept(state: State, item: Input) -> Observation:
    assert item.captured_at is not None  # checked by _time_problems
    number = len(state.observations) + 1
    about = item.happened_at or item.captured_at
    if item.interprets and not item.happened_at:
        about = min(state.observations[state.by_ref[ref]].about for ref in item.interprets)
    observation = Observation(
        id=f"{state.instance_id}/o{number}",
        number=number,
        step=state.steps,
        arrived_at=state.time,
        about=about,
        input=item,
    )
    state.observations[observation.id] = observation
    state.last_arrival = state.time
    state.by_ref[item.ref] = observation.id
    for ref in item.interprets:
        original = state.by_ref[ref]
        state.read_by[original] = (*state.read_by.get(original, ()), observation.id)
    return observation


def review_unread(state: State, observation_id: str) -> None:
    """Work out again what is unread, for an observation and everything it bears on.

    If a reading turns out wrong and nothing replaces it, the words are unread once more.
    """
    observation = state.observations[observation_id]
    item = observation.input
    for ref in (*item.undoes, *item.interprets):
        review_unread(state, state.by_ref[ref])
    is_plain_words = item.claims is None and not _says_something_structured(item)
    has_reading = any(state.is_live(id_) for id_ in state.read_by.get(observation_id, ()))
    if is_plain_words and not has_reading and state.is_live(observation_id):
        state.unread.add(observation_id)
    else:
        state.unread.discard(observation_id)


def _says_something_structured(item: Input) -> bool:
    return bool(
        item.claims
        or item.undoes
        or item.interprets
        or item.goals
        or item.thoughts
        or item.withdraws
        or item.retells
    )


def _problems(state: State, item: Input) -> list[str]:
    problems = [
        f"{name} is missing"
        for name in ("actor", "source", "source_id", "scope")
        if not getattr(item, name).strip()
    ]
    if item.actor.strip() and item.actor != state.instance_id:
        problems.append(f"addressed to {item.actor}, not {state.instance_id}")
    problems += _time_problems(state, item)
    if not item.content.strip() and not _says_something_structured(item):
        problems.append("has no content, claims, correction, goal, thought or telling")
    problems += _claim_problems(item.claims or ())
    for verb, refs in (("corrects", item.undoes), ("interprets", item.interprets)):
        problems += [
            f"{verb} {ref.source} {ref.id}, which was never received"
            for ref in refs
            if ref not in state.by_ref
        ]
    for request in item.goals:
        problems += _goal_problems(request)
    for thought in item.thoughts:
        problems += _thought_problems(state, thought)
    if item.retells:
        if state.account(item.retells) is None:
            problems.append(f"retells {item.retells}, which does not exist")
        if item.claims or item.interprets:
            problems.append("a telling cannot bring claims, because it proves nothing")
    if item.channel not in ("", "sensory", "evidence", "control"):
        problems.append('channel must be "sensory", "evidence" or "control"')
    for goal_id in item.withdraws:
        history = state.goals.get(goal_id)
        if history is None:
            problems.append(f"withdraws {goal_id}, which does not exist")
        elif history[-1].status not in ACTIVE_GOAL:
            problems.append(f"withdraws {goal_id}, which is already {history[-1].status}")
    return problems


def _time_problems(state: State, item: Input) -> list[str]:
    if item.captured_at is None:
        return ["captured_at is missing"]
    times = {"captured_at": item.captured_at, "happened_at": item.happened_at}
    naive = [name for name, time in times.items() if time and time.tzinfo is None]
    if naive:
        return [f"{name} needs a time zone" for name in naive]
    problems = []
    if item.captured_at > state.time:
        problems.append("captured_at is later than the current world time")
    if item.happened_at and item.happened_at > item.captured_at:
        problems.append("happened_at is later than captured_at")
    return problems


def _claim_problems(claims: Iterable[Claim]) -> list[str]:
    problems = []
    seen = set()
    for claim in claims:
        name = f"{claim.subject}, {claim.attribute}"
        if not claim.subject.strip() or not claim.attribute.strip():
            problems.append("a claim needs both a subject and an attribute")
        if isinstance(claim.value, float) and not math.isfinite(claim.value):
            problems.append(f"the claim about {name} is not a finite number")
        elif not isinstance(claim.value, str | int | float):
            problems.append(f"the claim about {name} needs text, a number, true or false")
        if claim.topic in seen:
            problems.append(f"makes two claims about {name}")
        seen.add(claim.topic)
    return problems


def _goal_problems(request: GoalRequest) -> list[str]:
    problems = [] if request.aim.strip() else ["a goal needs an aim"]
    for claims in (request.done_when, request.because, request.impossible_when):
        problems += _claim_problems(claims)
    if any(not option.effect.kind.strip() for option in request.options):
        problems.append("an option needs a kind of effect")
    if request.expires_at is not None and request.expires_at.tzinfo is None:
        problems.append("times in a goal need a time zone")
    return problems + _condition_problems(request.return_when)


def _thought_problems(state: State, request: ThoughtRequest) -> list[str]:
    problems = []
    if not (request.says.strip() or request.asks or request.suggests or request.about):
        problems.append("a thought needs to say, ask, suggest or connect something")
    problems += [
        f"a thought is about {id_}, which does not exist"
        for id_ in request.about
        if not exists(state, id_)
    ]
    if request.goal_id and request.goal_id not in state.goals:
        problems.append(f"a thought serves {request.goal_id}, which does not exist")
    problems += [
        f"a thought doubts {topic.subject} {topic.attribute}, about which nothing is believed"
        for topic in request.doubts
        if state.belief(topic) is None
    ]
    if request.suggests and not request.suggests.effect.kind.strip():
        problems.append("an option needs a kind of effect")
    return problems + _condition_problems(request.return_when)


def _condition_problems(conditions: tuple[Condition, ...]) -> list[str]:
    problems = []
    times: list[Any] = []
    for condition in _flatten(conditions):
        if isinstance(condition, After):
            times.append(condition.at)
            if condition.every is not None and condition.every.total_seconds() <= 0:
                problems.append("a repeating condition needs a positive interval")
        if isinstance(condition, Mentions) and not condition.text.strip():
            problems.append("a condition on a mention needs text")
    if any(
        isinstance(inner, After) and inner.every
        for condition in conditions
        if isinstance(condition, AllOf)
        for inner in _flatten(condition.conditions)
    ):
        problems.append("a repeating condition cannot be combined with others")
    if any(time.tzinfo is None for time in times):
        problems.append("times in a condition need a time zone")
    return problems


def _flatten(conditions: Iterable[Condition]) -> Iterable[Condition]:
    for condition in conditions:
        if isinstance(condition, AllOf):
            yield from _flatten(condition.conditions)
        else:
            yield condition


def _same_message(first: Input, second: Input) -> bool:
    """Whether a repeated source ID is the same message delivered again.

    The capture time may differ, because some senders stamp each delivery.
    """
    ignored = {"captured_at", "claims"}
    names = [name for name in vars(first) if name not in ignored]
    return all(getattr(first, n) == getattr(second, n) for n in names) and _typed(
        first.claims
    ) == _typed(second.claims)


def _typed(claims: tuple[Claim, ...] | None) -> list[tuple[type, Claim]] | None:
    """Keeps true apart from 1."""
    return None if claims is None else [(type(claim.value), claim) for claim in claims]
