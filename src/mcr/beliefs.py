"""Working out beliefs from evidence. Design: docs/core.md, "How current evidence is chosen"."""

from collections.abc import Iterable
from itertools import takewhile

from mcr.records import (
    LIVE_THOUGHT,
    Belief,
    BeliefChange,
    BeliefKind,
    BeliefStatus,
    Claim,
    ClaimValue,
    Observation,
    Reliance,
    StopCause,
    Thought,
    Topic,
)
from mcr.state import State


def apply(state: State, observation_id: str) -> None:
    """Revise every belief that an accepted observation bears on."""
    observation = state.observations[observation_id]
    for ref in observation.input.undoes:
        target = state.by_ref[ref]
        state.corrected_by[target] = (*state.corrected_by.get(target, ()), observation_id)
        if ref in observation.input.never_happened:
            state.repaired_by[target] = (*state.repaired_by.get(target, ()), observation_id)
    retracted = _topics_corrected_by(state, observation)
    asserted = {claim.topic for claim in observation.input.claims or ()}
    for topic in asserted:
        state.evidence[topic] = (*state.evidence.get(topic, ()), observation_id)
    for topic in sorted(retracted | asserted):
        _revise(state, topic, observation.id, is_correction=topic in retracted)


def reconsider(state: State, topic: Topic, thought_id: str) -> None:
    """Work a belief out again because a thought started or stopped casting doubt on it."""
    _revise(state, topic, thought_id, is_correction=False)


def doubters(state: State, topic: Topic) -> list[str]:
    """Its own thoughts that cast doubt on a belief nothing new is known about."""
    return [
        thought.id
        for thought in state.current_thoughts()
        if topic in thought.request.doubts
        and (thought.status in LIVE_THOUGHT or thought.stopped is StopCause.ACCEPTED)
        and not is_news_since(state, topic, thought)
    ]


def is_news_since(state: State, topic: Topic, thought: Thought) -> bool:
    """Whether anyone has said for certain, since the thought was formed, how things are."""
    formed = state.thoughts[thought.id][0].step
    return any(
        state.is_live(id_)
        and state.observations[id_].step > formed
        and not _claim(state.observations[id_], topic).tentative
        for id_ in state.evidence.get(topic, ())
    )


def holds(state: State, claim: Claim) -> bool:
    """Whether the claim is believed without question."""
    belief = state.belief(claim.topic)
    return (
        belief is not None
        and belief.status is BeliefStatus.HELD
        and same_value(belief.value, claim.value)
    )


def is_contradicted(state: State, claim: Claim) -> bool:
    """Whether the instance has reason to think the claim false. Not knowing is no reason."""
    belief = state.belief(claim.topic)
    if belief is None or belief.status is BeliefStatus.IN_QUESTION:
        return False
    return not same_value(belief.value, claim.value)


def rely_on(state: State, topics: Iterable[Topic]) -> tuple[Reliance, ...]:
    """The beliefs about some topics, exactly as they stand now."""
    found = [state.belief(topic) for topic in dict.fromkeys(topics)]
    return tuple(Reliance(b.id, b.revision, b.topic, b.value, b.status) for b in found if b)


def changed_since(state: State, relied: Reliance) -> Belief | None:
    """The belief as it is now, if it no longer says what was relied on.

    More evidence for the same value is a new revision, and changes nothing that matters.
    """
    belief = state.belief(relied.topic)
    assert belief is not None  # beliefs are never deleted
    unchanged = belief.status is relied.status and same_value(belief.value, relied.value)
    return None if unchanged else belief


def same_value(first: ClaimValue | None, second: ClaimValue | None) -> bool:
    """Equality that keeps true apart from 1."""
    return isinstance(first, bool) == isinstance(second, bool) and first == second


def speaker(state: State, observation: Observation) -> str:
    """Who said it. For a reading, that is whoever spoke the words, not whoever read them."""
    for ref in observation.input.interprets:
        return speaker(state, state.observations[state.by_ref[ref]])
    return observation.input.source


def _topics_corrected_by(state: State, observation: Observation) -> set[Topic]:
    """Topics whose evidence this changes, including any that an undone correction frees."""
    topics = set()
    for ref in observation.input.undoes:
        target = state.observations[state.by_ref[ref]]
        topics |= {claim.topic for claim in target.input.claims or ()}
        topics |= _topics_corrected_by(state, target)
        for reading in state.read_by.get(target.id, ()):
            topics |= {claim.topic for claim in state.observations[reading].input.claims or ()}
    return topics


def _revise(state: State, topic: Topic, cause: str, is_correction: bool) -> None:
    """Work the belief out again from all live evidence, so arrival order cannot matter."""
    previous = state.belief(topic)
    value, support, against = _weigh(state, topic)
    if against or (value is not None and doubters(state, topic)):
        status = BeliefStatus.IN_QUESTION
    elif value is None:
        status = BeliefStatus.UNSUPPORTED
    else:
        status = BeliefStatus.HELD
    sets = tuple(frozenset({observation.id}) for observation in support)
    opposing = tuple(observation.id for observation in against)

    if previous is None:
        change = BeliefChange.FORMED
    elif (previous.status, previous.support, previous.against) == (status, sets, opposing):
        return
    elif same_value(previous.value, value):
        change = BeliefChange.SUPPORT
    else:
        change = BeliefChange.CORRECTED if is_correction else BeliefChange.UPDATED

    state.add_belief(
        Belief(
            id=previous.id if previous else f"{state.instance_id}/b{len(state.beliefs) + 1}",
            revision=previous.revision + 1 if previous else 1,
            topic=topic,
            value=value,
            status=status,
            kind=_kind(state, support),
            support=sets,
            against=opposing,
            change=change,
            because=cause,
            step=state.steps,
            stays_local=bool(previous and previous.stays_local)
            or any(o.input.stays_local for o in (*support, *against)),
        )
    )


def _weigh(
    state: State, topic: Topic
) -> tuple[ClaimValue | None, list[Observation], list[Observation]]:
    """The value to hold, what supports it, and what casts doubt on it.

    The most recent moment wins. Support is the unbroken run of agreement up to it, so an
    earlier spell with the same value does not count. Tentative claims never set the value.
    They cast doubt if they differ and are at least as recent.
    """
    live = [state.observations[id_] for id_ in state.evidence.get(topic, ()) if state.is_live(id_)]
    live.sort(key=lambda observation: (observation.about, observation.number), reverse=True)
    certain = [o for o in live if not _claim(o, topic).tentative]
    if not certain:
        return None, [], live

    moment = certain[0].about
    latest = [o for o in certain if o.about == moment]
    value = _claim(min(latest, key=lambda o: o.number), topic).value

    def agrees(observation: Observation) -> bool:
        return same_value(_claim(observation, topic).value, value)

    support = [o for o in latest if agrees(o)]
    support += takewhile(agrees, certain[len(latest) :])
    support = _independent(state, support)
    tentative = [o for o in live if _claim(o, topic).tentative and o.about >= moment]
    against = [o for o in latest + tentative if not agrees(o)]
    return (
        value,
        sorted(support, key=lambda o: o.number),
        sorted(against, key=lambda o: o.number),
    )


def _independent(state: State, observations: list[Observation]) -> list[Observation]:
    """Readings of the same words are one source. Repetition is not corroboration."""
    seen: set[tuple] = set()
    kept = []
    for observation in observations:
        key = observation.input.interprets or (observation.input.ref,)
        if key in seen:
            continue
        seen.add(key)
        kept.append(observation)
    return kept


def _claim(observation: Observation, topic: Topic) -> Claim:
    return next(claim for claim in observation.input.claims or () if claim.topic == topic)


def _kind(state: State, support: list[Observation]) -> BeliefKind | None:
    if not support:
        return None
    first_hand = any(speaker(state, o) == state.instance_id for o in support)
    return BeliefKind.OBSERVED if first_hand else BeliefKind.TOLD
