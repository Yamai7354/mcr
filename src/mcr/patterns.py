"""General beliefs: what is usually so, and the times it was not. Design: docs/memory.md.

A pattern rests on several episodes and names every exception it knows. It never stands in
for what is believed now, and a correction reaches it by the same rule as any other belief.
"""

from mcr.beliefs import same_value
from mcr.records import (
    BeliefStatus,
    Claim,
    Generalize,
    Observation,
    Pattern,
    Unlike,
)
from mcr.state import State


def generalize(state: State, request: Generalize) -> Pattern:
    """Form or extend a pattern. Raises ValueError if the episodes do not bear out a new one.

    A known pattern can lose its majority as more episodes come in. It is then no longer held.
    """
    # One that is no longer held keeps its ID, and its episodes still count if it returns.
    previous = next(reversed(state.patterns.get(request.topic, ())), None)
    episodes = set(request.episodes)
    for id_ in episodes:
        claim = _claim(state, id_, request)
        if claim is None:
            raise ValueError(f"{id_} says nothing about {' '.join(request.topic)}")
        if claim.tentative:
            raise ValueError(f"{id_} is only tentative, and cannot support a pattern")
        if not state.is_live(id_):
            raise ValueError(f"{id_} was corrected, and cannot support a pattern")
    is_known = previous is not None and same_value(previous.value, request.value)
    if is_known:
        episodes |= _episodes(previous)
    pattern = _build(state, request, previous, episodes, request.reason)
    if pattern.status is not BeliefStatus.HELD and not is_known:
        raise ValueError(f"most episodes do not show {' '.join(request.topic)} {request.value}")
    state.add_pattern(pattern)
    return pattern


def review(state: State, observation: Observation) -> None:
    """Work patterns out again after a correction, or after one is undone."""
    if not observation.input.undoes:
        return
    for previous in list(state.current_patterns()):
        request = Generalize(previous.topic, previous.value, (), f"because of {observation.id}")
        pattern = _build(state, request, previous, _episodes(previous), request.reason)
        if (pattern.support, pattern.unlike) != (previous.support, previous.unlike):
            state.add_pattern(pattern)


def _build(
    state: State,
    request: Generalize,
    previous: Pattern | None,
    episodes: set[str],
    reason: str,
) -> Pattern:
    ordered = sorted((state.observations[id_] for id_ in episodes), key=lambda o: o.number)
    live = [o for o in ordered if state.is_live(o.id)]

    def agrees(observation: Observation) -> bool:
        claim = _claim(state, observation.id, request)
        return claim is not None and same_value(claim.value, request.value)

    support = [o for o in live if agrees(o)]
    others = [o for o in live if not agrees(o)]
    moments = {o.about for o in support}
    is_borne_out = len(moments) >= 2 and len(moments) > len({o.about for o in others})
    return Pattern(
        id=previous.id if previous else f"{state.instance_id}/k{len(state.patterns) + 1}",
        revision=previous.revision + 1 if previous else 1,
        topic=request.topic,
        value=request.value,
        status=BeliefStatus.HELD if is_borne_out else BeliefStatus.UNSUPPORTED,
        support=tuple(o.id for o in support),
        unlike=tuple(_unlike(state, o, support, request) for o in others),
        set_aside=tuple(o.id for o in ordered if o not in live),
        because=reason,
        step=state.steps,
        stays_local=bool(previous and previous.stays_local)
        or any(o.input.stays_local for o in live),
    )


def _unlike(
    state: State, observation: Observation, support: list[Observation], request: Generalize
) -> Unlike:
    """An exception, with everything true that time and in none of the ordinary episodes."""
    ordinary = [(c.topic, type(c.value), c.value) for o in support for c in o.input.claims or ()]
    claim = _claim(state, observation.id, request)
    assert claim is not None  # checked when it was added
    return Unlike(
        observation_id=observation.id,
        value=claim.value,
        when=tuple(
            c
            for c in observation.input.claims or ()
            if c.topic != request.topic
            and not c.tentative
            and (c.topic, type(c.value), c.value) not in ordinary
        ),
    )


def _claim(state: State, observation_id: str, request: Generalize) -> Claim | None:
    claims = state.observations[observation_id].input.claims or ()
    return next((claim for claim in claims if claim.topic == request.topic), None)


def _episodes(pattern: Pattern) -> set[str]:
    return {*pattern.support, *pattern.set_aside, *(u.observation_id for u in pattern.unlike)}
