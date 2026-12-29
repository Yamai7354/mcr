"""Choosing what a decision gets to see. Design: docs/memory.md, "Recall".

Modules suggest records and say how they found them. The core ranks the suggestions, keeps
what fits, and records why everything else was left out. How easily something came to mind
and how well it is supported stay two separate numbers.
"""

from collections.abc import Iterable

from mcr.beliefs import holds, same_value, speaker
from mcr.memory import Memory
from mcr.records import BeliefStatus, Claim, Recall, Recalled, Unlike
from mcr.state import State

_TOO_WEAK = 0.05
HOLDS_BACK = 0.5
"""The most that a conflicting record can weaken another. It can never hide it entirely."""


def check(recall: Recall, is_reachable: bool) -> None:
    """Refuse a suggestion the individual could not have had."""
    if not is_reachable:
        raise ValueError(f"{recall.record_id} is not within reach")
    if not -HOLDS_BACK <= recall.activation <= 1:
        raise ValueError(f"the activation of {recall.record_id} is not from {-HOLDS_BACK} to 1")


def select(state: State, memory: Memory) -> None:
    """Rank what was suggested and keep what fits."""
    found: dict[str, list[Recall]] = {}
    for recall in state.suggested:
        found.setdefault(recall.record_id, []).append(recall)
    activations = {id_: _combine(r.activation for r in recalls) for id_, recalls in found.items()}
    limit = memory.settings.context
    strong = {id_ for id_, activation in activations.items() if activation >= _TOO_WEAK}
    covered = _stood_for(state, strong)
    order = sorted(found, key=lambda i: (i not in strong, i in covered, -activations[i], i))
    for place, id_ in enumerate(order):
        weighed = [r for r in found[id_] if not r.problem]
        problem = next((r.problem for r in found[id_] if r.problem), "")
        if id_ not in strong:
            left_out = problem or "too weak"
        elif place < limit:
            left_out = ""
        else:
            left_out = f"over the limit of {limit}"
            left_out += f", and {covered[id_]} stands for it" if id_ in covered else ""
        state.recalled.append(
            Recalled(
                record_id=id_,
                activation=round(activations[id_], 6),
                routes=tuple(dict.fromkeys(r.route for r in weighed)),
                cues=tuple(dict.fromkeys(r.cue for r in weighed)),
                evidence=_evidence(state, id_),
                standing=standing(state, id_),
                included=not left_out,
                left_out=left_out,
                problem=problem,
            )
        )
        if not left_out:
            memory.refresh(state, id_)


def _stood_for(state: State, recalled: set[str]) -> dict[str, str]:
    """Episodes a recalled pattern already sums up. They take places last, or a dozen ordinary
    days would crowd out the one that was different."""
    patterns = [p for p in state.current_patterns() if p.id in recalled and p.status == "held"]
    different = {unlike.observation_id for p in patterns for unlike in p.unlike}
    return {id_: p.id for p in patterns for id_ in p.support if id_ not in different}


def _combine(activations: Iterable[float]) -> float:
    """Several routes to one record help each other and never pass 1. Conflict weakens it."""
    missing, held_back = 1.0, 0.0
    for activation in activations:
        if activation >= 0:
            missing *= 1 - activation
        else:
            held_back = max(held_back, -activation)
    return (1 - missing) * (1 - held_back)


def _evidence(state: State, record_id: str) -> int:
    """How many different sources stand behind it. Being recalled never adds one."""
    if record_id in state.observations:
        record_id = state.episode_of(record_id)
        support = {record_id} if state.is_live(record_id) else set()
    else:
        belief = next((b for b in state.current_beliefs() if b.id == record_id), None)
        pattern = state.pattern_by_id(record_id)
        support = {i for group in belief.support for i in group} if belief else set()
        support |= set(pattern.support) if pattern else set()
    return len({speaker(state, state.observations[id_]) for id_ in support})


def standing(state: State, record_id: str) -> str:
    """Whether it still says how things are. Recall may bring back what no longer does."""
    observation = state.observations.get(record_id)
    if observation is None:
        belief = next((b for b in state.current_beliefs() if b.id == record_id), None)
        return belief.status if belief and belief.status is not BeliefStatus.HELD else "current"
    if observation.input.retells and state.is_live(record_id):
        return standing(state, state.episode_of(record_id))
    if not state.is_live(record_id):
        return "corrected"
    if any(
        (belief := state.belief(claim.topic)) and not same_value(belief.value, claim.value)
        for claim in observation.input.claims or ()
    ):
        return "superseded"
    return "current"


def warning(state: State, claim: Claim) -> Unlike | None:
    """A recalled exception that speaks against relying on a claim here and now.

    It counts only if everything special about that time is so again, and nothing newer
    shows what the thing itself is like now.
    """
    pattern = state.pattern(claim.topic)
    if pattern is None:
        return None
    in_view = {recalled.record_id for recalled in state.recalled if recalled.included}
    for unlike in pattern.unlike:
        if (
            unlike.observation_id in in_view
            and not same_value(unlike.value, claim.value)
            and unlike.when
            and all(holds(state, condition) for condition in unlike.when)
            and _latest(state, [claim]) < _latest(state, unlike.when)
        ):
            return unlike
    return None


def _latest(state: State, claims: Iterable[Claim]) -> float:
    beliefs = [state.belief(claim.topic) for claim in claims]
    support = {id_ for b in beliefs if b for group in b.support for id_ in group}
    return max((state.observations[id_].about.timestamp() for id_ in support), default=0.0)
