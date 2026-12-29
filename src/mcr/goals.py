"""Opening, closing and waking goals. Design: docs/core.md, "Goals", and docs/time.md.

A goal closes only for a recorded cause. Losing interest or running out of time to think is
not one of them.
"""

from collections.abc import Collection
from dataclasses import replace

from mcr.beliefs import holds, is_contradicted
from mcr.conditions import describe, is_true, mentions, occurrences_due, say
from mcr.memory import Memory, is_commitment, topics_of
from mcr.records import (
    ACTIVE_GOAL,
    After,
    Belief,
    Claim,
    Goal,
    GoalStatus,
    Mentions,
    ProposalStatus,
    Wake,
)
from mcr.state import State

EXPIRED = "expired"


def apply(state: State, observation_id: str) -> None:
    """Open and withdraw the goals that an accepted observation asks for."""
    item = state.observations[observation_id].input
    for goal_id in item.withdraws:
        goal = state.goals[goal_id][-1]
        if goal.status in ACTIVE_GOAL:
            _change(state, goal, GoalStatus.WITHDRAWN, "withdrawn", ((observation_id,),))
    for request in item.goals:
        number = len(state.goals) + 1
        waits = bool(request.return_when)
        state.add_goal(
            Goal(
                id=f"{state.instance_id}/g{number}",
                number=number,
                revision=1,
                request=request,
                origin=observation_id,
                status=GoalStatus.WAITING if waits else GoalStatus.OPEN,
                cause="asked for",
                evidence=(),
                occurrence=0,
                opened_at=state.time,
                step=state.steps,
            )
        )


def review(state: State) -> None:
    """Close or reopen goals according to what is now believed."""
    for goal in list(state.current_goals()):
        if goal.status is GoalStatus.WITHDRAWN or goal.cause == EXPIRED:
            continue
        if goal.status in (GoalStatus.MET, GoalStatus.UNATTAINABLE) and _still_stands(state, goal):
            continue
        status, cause, evidence = _judge(state, goal)
        if status is not goal.status:
            _change(state, goal, status, cause, evidence)


def wake(state: State, new_observations: Collection[str], memory: Memory) -> None:
    """Expire goals whose time ran out, then fire the conditions that have come true.

    A new observation can bring a forgotten goal back first, which still counts as needing help.
    """
    forgotten = {g.id for g in state.current_goals() if not memory.in_mind(state, g.id)}
    _remember(state, new_observations, memory)
    for goal in list(state.current_goals()):
        expires_at = goal.request.expires_at
        if goal.status in ACTIVE_GOAL and expires_at and expires_at <= state.time:
            _change(state, goal, GoalStatus.LAPSED, EXPIRED, ())
    changed = {change.topic for change in state.changes if isinstance(change, Belief)}
    for goal in list(state.current_goals()):
        for index, condition in enumerate(goal.request.return_when):
            current = state.goals[goal.id][-1]
            trigger = f"{goal.id}/{index}"
            if isinstance(condition, After):
                _fire_timer(state, current, condition, trigger, memory, forgotten)
            elif current.status is GoalStatus.WAITING and is_true(
                state, current.origin, condition, new_observations, changed
            ):
                _fire(state, current, trigger, "woken: " + describe(condition), memory, forgotten)
    for goal in list(state.current_goals()):
        if goal.status is GoalStatus.OPEN and not memory.in_mind(state, goal.id):
            _notice_forgotten(state, goal, memory)


def _notice_forgotten(state: State, goal: Goal, memory: Memory) -> None:
    """An open goal is due already, so having forgotten it matters now."""
    if goal.id in state.missed:
        return
    trigger = f"{goal.id}/open#{state.steps}"
    if memory.forgets(goal):
        _miss(state, goal, trigger)
    else:
        _tell(state, Wake(trigger, goal.id, "still open", unaided=False), memory)
        memory.refresh(state, goal.id)


def _unaided(goal: Goal, memory: Memory, forgotten: Collection[str]) -> bool | None:
    return goal.id not in forgotten if memory.is_on else None


def _miss(state: State, goal: Goal, trigger: str) -> None:
    state.missed[goal.id] = trigger
    state.wakes.append(Wake(trigger, goal.id, "missed: forgotten", unaided=False))


def _tell(state: State, wake: Wake, memory: Memory) -> None:
    state.wakes.append(wake)
    if wake.unaided is False and memory.settings.commitments == "reminded":
        state.due_reminders.append(wake)


def _remember(state: State, new_observations: Collection[str], memory: Memory) -> None:
    """Something that touches on a forgotten goal brings it back."""
    if not memory.is_on:
        return
    for goal in list(state.current_goals()):
        if memory.in_mind(state, goal.id) or not is_commitment(goal):
            continue
        cues = {claim.subject for claim in topics_of(goal)}
        cues |= {c.text for c in goal.request.return_when if isinstance(c, Mentions)}
        if not any(mentions(state, id_, cue) for id_ in new_observations for cue in cues):
            continue
        memory.refresh(state, goal.id)
        trigger = state.missed.pop(goal.id, None)
        if trigger is None:
            continue
        state.wakes.append(Wake(trigger, goal.id, "remembered late", unaided=False))
        if goal.status is not GoalStatus.OPEN:
            occurrence = int(trigger.rpartition("#")[2]) if "#" in trigger else goal.occurrence
            again = replace(goal, occurrence=occurrence, opened_at=state.time)
            _change(state, again, GoalStatus.OPEN, "remembered late", ())


def _judge(state: State, goal: Goal) -> tuple[GoalStatus, str, tuple[tuple[str, ...], ...]]:
    request = goal.request
    met = _evidence_that_it_is_met(state, goal)
    if met:
        return GoalStatus.MET, "completion evidence held", met
    if not state.is_live(goal.origin):
        return GoalStatus.LAPSED, "the request itself was corrected", ()
    for claim in request.because:
        if is_contradicted(state, claim):
            return GoalStatus.LAPSED, f"no longer believed: {say(claim)}", ()
    if request.impossible_when and all(holds(state, c) for c in request.impossible_when):
        evidence = tuple(_support(state, claim) for claim in request.impossible_when)
        return GoalStatus.UNATTAINABLE, "evidence that it cannot be done", evidence
    if goal.status in ACTIVE_GOAL:
        return goal.status, goal.cause, goal.evidence
    reopened = "reason restored" if goal.status is GoalStatus.LAPSED else "evidence retracted"
    return GoalStatus.OPEN, reopened, ()


def _evidence_that_it_is_met(state: State, goal: Goal) -> tuple[tuple[str, ...], ...]:
    if not goal.request.done_when:
        return tuple(
            (proposal.id,)
            for proposal in state.current_proposals()
            if proposal.goal_id == goal.id
            and proposal.occurrence == goal.occurrence
            and proposal.status is ProposalStatus.DONE
            and proposal.effect in [option.effect for option in goal.request.options]
        )
    if not all(holds(state, claim) for claim in goal.request.done_when):
        return ()
    groups = tuple(_support(state, claim) for claim in goal.request.done_when)
    if goal.occurrence and not any(
        state.observations[id_].about >= goal.opened_at for group in groups for id_ in group
    ):
        return ()  # evidence from last time does not show that it was done again
    return groups


def _still_stands(state: State, goal: Goal) -> bool:
    """A closed goal reopens when its evidence was wrong, not when the world moves on."""
    return all(
        any(id_ in state.proposals or state.is_live(id_) for id_ in group)
        for group in goal.evidence
    )


def _fire_timer(
    state: State,
    goal: Goal,
    condition: After,
    trigger: str,
    memory: Memory,
    forgotten: Collection[str],
) -> None:
    due = occurrences_due(condition, state.time)
    fired = goal.occurrence if condition.every else 0
    while f"{trigger}#{fired}" in state.consumed:
        fired += 1
    if due <= fired:
        return
    # Consume every occurrence that passed, and act once for all of them.
    state.consumed |= {f"{trigger}#{n}" for n in range(fired, due)}
    missed = due - fired - 1
    cause = f"due, after missing {missed}" if missed else "due"
    last = f"{trigger}#{due - 1}"
    if goal.status is GoalStatus.WAITING:
        _fire(state, goal, last, cause, memory, forgotten)
    elif condition.every and goal.status in (GoalStatus.MET, GoalStatus.OPEN):
        if memory.forgets(goal) and not memory.in_mind(state, goal.id):
            _miss(state, goal, last)
            return
        again = replace(goal, occurrence=due - 1, opened_at=state.time)
        _change(state, again, GoalStatus.OPEN, cause, ())
        _tell(state, Wake(last, goal.id, "due again", _unaided(goal, memory, forgotten)), memory)
        memory.refresh(state, goal.id)
    else:
        state.wakes.append(Wake(last, goal.id, f"suppressed: goal already {goal.status}"))


def _fire(
    state: State,
    goal: Goal,
    trigger: str,
    cause: str,
    memory: Memory,
    forgotten: Collection[str],
) -> None:
    state.consumed.add(trigger)
    if memory.forgets(goal) and not memory.in_mind(state, goal.id):
        _miss(state, goal, trigger)
        return
    _change(state, goal, GoalStatus.OPEN, cause, ())
    _tell(state, Wake(trigger, goal.id, "opened", _unaided(goal, memory, forgotten)), memory)
    memory.refresh(state, goal.id)


def _support(state: State, claim: Claim) -> tuple[str, ...]:
    belief = state.belief(claim.topic)
    assert belief is not None  # only asked about claims that hold
    return tuple(sorted(id_ for group in belief.support for id_ in group))


def _change(
    state: State,
    goal: Goal,
    status: GoalStatus,
    cause: str,
    evidence: tuple[tuple[str, ...], ...],
) -> None:
    state.add_goal(
        replace(
            goal,
            revision=goal.revision + 1,
            status=status,
            cause=cause,
            evidence=evidence,
            step=state.steps,
        )
    )
