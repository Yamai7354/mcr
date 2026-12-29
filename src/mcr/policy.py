"""The default decision policy. It uses rules only, so it needs no model.

Goals are taken by importance, then deadline, then age. The first one with something useful to
do decides the step, and what was thought of the others is recorded.
"""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import NamedTuple

from mcr import proposals, recall
from mcr.beliefs import holds, speaker
from mcr.exceptions import expected
from mcr.memory import Memory, topics_of
from mcr.records import (
    PENDING,
    REVISABLE,
    Belief,
    BeliefStatus,
    Candidate,
    CaughtBy,
    Decision,
    DecisionKind,
    Effect,
    Goal,
    GoalStatus,
    Option,
    Proposal,
    ProposalStatus,
    Thought,
    ThoughtStatus,
    Topic,
    Unlike,
)
from mcr.state import State
from mcr.thoughts import why_withheld

ASK = "ask"
_NEVER = datetime.max.replace(tzinfo=UTC)


class _Plan(NamedTuple):
    kind: DecisionKind
    reason: str
    effect: Effect | None = None
    topics: tuple[Topic, ...] = ()
    needs_confirmed: tuple[str, ...] = ()
    replaces: Proposal | None = None
    thought_id: str = ""


class _Way(NamedTuple):
    """One thing that could be done for a goal, and the thought it came from, if any."""

    option: Option
    thought: Thought | None = None


def decide(state: State, memory: Memory) -> Decision:
    open_goals = [goal for goal in state.current_goals() if goal.status is GoalStatus.OPEN]
    open_goals.sort(
        key=lambda goal: (
            -goal.request.importance,
            goal.request.expires_at or _NEVER,
            goal.number,
        )
    )
    in_mind = [goal for goal in open_goals if memory.in_mind(state, goal.id)]
    for goal in in_mind:
        _bring_to_mind(state, goal, memory)
        _heed_warnings(state, goal)
    plans = [(goal, _plan(state, goal)) for goal in in_mind]
    candidates = tuple(Candidate(goal.id, plan.kind, plan.reason) for goal, plan in plans)
    candidates += tuple(
        Candidate(goal.id, DecisionKind.WAIT, "forgotten")
        for goal in open_goals
        if goal not in in_mind
    )
    for goal, plan in plans:
        if plan.effect is None:
            continue
        if plan.replaces:
            proposals.change(
                state,
                plan.replaces,
                ProposalStatus.OBSOLETE,
                plan.reason,
                caught_by=CaughtBy.COGNITION,
            )
        proposal = proposals.draft(
            state,
            goal,
            plan.effect,
            plan.topics,
            plan.needs_confirmed,
            plan.reason,
            plan.thought_id,
        )
        return Decision(plan.kind, plan.reason, goal.id, proposal.id, candidates)
    reason = "nothing useful to do now" if plans else "no open goals"
    return Decision(DecisionKind.WAIT, reason, candidates=candidates)


def _bring_to_mind(state: State, goal: Goal, memory: Memory) -> None:
    """Weighing a goal uses it and the beliefs it names, and so keeps them within reach."""
    beliefs = [state.belief(claim.topic) for claim in topics_of(goal)]
    for record_id in dict.fromkeys([goal.id, *(b.id for b in beliefs if b)]):
        memory.refresh(state, record_id)


def _heed_warnings(state: State, goal: Goal) -> None:
    """Drop an earlier plan if something that came to mind now speaks against it."""
    for proposal in list(state.current_proposals()):
        if proposal.goal_id != goal.id or proposal.status not in REVISABLE:
            continue
        for option, _ in _ways(state, goal):
            warning = next(_warnings(state, option), None)
            if option.effect == proposal.effect and warning:
                proposals.change(
                    state,
                    proposal,
                    ProposalStatus.OBSOLETE,
                    _explain(warning),
                    caught_by=CaughtBy.COGNITION,
                )
                break


def _ways(state: State, goal: Goal) -> list[_Way]:
    """What was asked for first, then what the individual thought of itself."""
    ideas = [
        _Way(thought.request.suggests, thought)
        for thought in state.current_thoughts()
        if thought.status is ThoughtStatus.DELIBERATING
        and thought.request.goal_id == goal.id
        and thought.request.suggests
    ]
    return [*map(_Way, goal.request.options), *ideas]


def _warnings(state: State, option: Option) -> Iterator[Unlike]:
    return filter(None, (recall.warning(state, claim) for claim in option.relies_on))


def _explain(unlike: Unlike) -> str:
    when = " and ".join(f"{c.subject} {c.attribute} was {c.value}" for c in unlike.when)
    return f"{unlike.observation_id} went differently when {when}, as now"


def _plan(state: State, goal: Goal) -> _Plan:
    for_goal = [p for p in state.current_proposals() if p.goal_id == goal.id]
    for proposal in for_goal:
        if proposal.status in PENDING - REVISABLE:
            return _wait(f"{proposal.id} is {proposal.status}")
    tried = [p for p in for_goal if p.occurrence == goal.occurrence]

    doubt = next(_doubts(state, goal), None)
    if doubt:
        return _ask(state, goal, doubt, tried)

    actions = [p for p in tried if p.effect.kind != ASK]
    pending = next((p for p in actions if p.status in REVISABLE), None)
    ended = [p for p in actions if p.status not in PENDING]
    if any(p.status is ProposalStatus.DONE and not p.thought_id for p in ended):
        return _wait("done, waiting for evidence that it worked")
    ways = _ways(state, goal)
    withheld = {w.thought.id: why_withheld(state, w.thought) for w in ways if w.thought}
    usable = [
        way
        for way in ways
        if all(
            holds(state, claim) and expected(state, claim, _scope(state))
            for claim in way.option.relies_on
        )
        and not _is_used_up(way, ended)
        and not (way.thought and withheld[way.thought.id])
    ]
    best = next((way for way in usable if not any(_warnings(state, way.option))), None)
    better = usable[: usable.index(best)] if best else usable
    heeded = [warning for way in better for warning in _warnings(state, way.option)]

    if pending:
        rank = [way.option.effect for way in ways].index
        if best is None or rank(best.option.effect) >= rank(pending.effect):
            return _wait(f"{pending.id} is {pending.status}")
        return _act(goal, best, DecisionKind.REVISE, "a better option opened", heeded, pending)
    because = "".join(f", because {_explain(warning)}" for warning in heeded[:1])
    if best is None:
        held_back = "".join(f". {id_} is withheld: {why}" for id_, why in withheld.items() if why)
        return _wait(f"no option is available{because}{held_back}")
    if best.thought:
        because = f"{best.thought.id} may help. {best.thought.why}{because}"
        earlier = [p for p in ended if p.thought_id == best.thought.id]
        if earlier:
            because += f". Tried before in {earlier[-1].id}, which {earlier[-1].status}"
        return _act(goal, best, DecisionKind.PROPOSE, because, heeded)
    if any(p.effect != best.option.effect for p in ended):
        return _act(
            goal, best, DecisionKind.REVISE, f"an earlier option is closed{because}", heeded
        )
    return _act(goal, best, DecisionKind.PROPOSE, f"best available option{because}", heeded)


def _scope(state: State) -> str:
    if not state.observations:
        return ""
    return next(reversed(state.observations.values())).input.scope


def _is_used_up(way: _Way, ended: list[Proposal]) -> bool:
    """Whether this was tried and should not be tried again.

    An idea of one's own may be tried again after a failure, once something brings it back.
    """
    for proposal in ended:
        if proposal.effect != way.option.effect:
            continue
        is_same_idea = way.thought and proposal.thought_id == way.thought.id
        if proposal.status is ProposalStatus.DONE:
            return True
        if not is_same_idea and proposal.status in (
            ProposalStatus.REJECTED,
            ProposalStatus.FAILED,
        ):
            return True
    return False


def _doubts(state: State, goal: Goal) -> Iterator[Belief]:
    """Beliefs in question that this goal turns on."""
    request = goal.request
    claims = [*request.because, *request.done_when, *request.impossible_when]
    claims += [claim for option in request.options for claim in option.relies_on]
    for topic in dict.fromkeys(claim.topic for claim in claims):
        belief = state.belief(topic)
        if belief and belief.status is BeliefStatus.IN_QUESTION:
            yield belief


def _ask(state: State, goal: Goal, doubt: Belief, tried: list[Proposal]) -> _Plan:
    for proposal in tried:
        if proposal.effect.kind == ASK and any(
            (relied.belief_id, relied.revision) == (doubt.id, doubt.revision)
            for relied in proposal.relies_on
        ):
            return _wait(f"asked about it in {proposal.id}, which is {proposal.status}")
    name = f"{doubt.topic.subject} {doubt.topic.attribute}"
    if doubt.against:
        doubter = state.observations[doubt.against[-1]]
        suggested = next(c.value for c in doubter.input.claims or () if c.topic == doubt.topic)
        held = "unknown" if doubt.value is None else doubt.value
        question = f"Is {name} {suggested}? I have it as {held}."
    else:  # its own thought casts the doubt, so ask whoever said it last
        doubter = state.observations[max(next(iter(s)) for s in doubt.support)]
        question = f"Is {name} still {doubt.value}?"
    return _Plan(
        DecisionKind.ASK,
        f"{name} is in question",
        Effect(ASK, question, affects=speaker(state, doubter)),
        (doubt.topic,),
    )


def _act(
    goal: Goal,
    way: _Way,
    kind: DecisionKind,
    reason: str,
    heeded: list[Unlike],
    replaces: Proposal | None = None,
) -> _Plan:
    """A choice made because of an exception also rests on what made it apply."""
    option = way.option
    claims = [*option.relies_on, *goal.request.because]
    claims += [claim for warning in heeded for claim in warning.when]
    topics = tuple(dict.fromkeys(claim.topic for claim in claims))
    thought_id = way.thought.id if way.thought else ""
    return _Plan(kind, reason, option.effect, topics, option.needs_confirmed, replaces, thought_id)


def _wait(reason: str) -> _Plan:
    return _Plan(DecisionKind.WAIT, reason)
