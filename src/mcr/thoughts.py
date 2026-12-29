"""The life of a thought, from candidate to settled. Design: docs/cognition.md.

A thought and the goal it serves move independently. Nothing here can close a goal: losing the
urge to think about something, or finding it very important, is not evidence.
"""

import re
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from mcr.beliefs import (
    holds,
    is_contradicted,
    is_news_since,
    reconsider,
    same_value,
    speaker,
)
from mcr.conditions import describe, is_true, mentions, occurrences_due, say
from mcr.contracts import Effort
from mcr.memory import Memory, topics_of
from mcr.records import (
    ACTIVE_GOAL,
    LIVE_THOUGHT,
    After,
    AllOf,
    Attention,
    Belief,
    BeliefChange,
    BeliefStatus,
    Changes,
    Condition,
    Develop,
    Goal,
    GoalStatus,
    Mentions,
    Observation,
    Proposal,
    ProposalStatus,
    Stop,
    StopCause,
    TakeUp,
    Thought,
    ThoughtRequest,
    ThoughtStatus,
    Topic,
    Weight,
)
from mcr.state import State

STRONG = 0.5
"""From here on, a reason for or against counts as strong enough to conflict with another."""
_REST = timedelta(minutes=10)
"""After a return that led nowhere. Doubled each time, so that thinking cannot go in circles."""
_LONGEST_REST = timedelta(days=30)
_COMES_BACK_AT = 0.5
"""How strongly one of its records must be recalled for a thought to come back by itself."""
_FORGOTTEN_AFTER = 4
"""Half-lives after which a dormant thought that serves no goal is dropped."""
_FADES = timedelta(days=1)
"""How long a candidate that nobody attends to lasts."""
QUIET = timedelta(minutes=10)
"""After this long without a word, speaking up interrupts nobody."""
_MODULES_MAY = (
    StopCause.ACCEPTED,
    StopCause.AVOIDED,
    StopCause.INTERRUPTED,
    StopCause.NO_PERMISSION,
)
_NEVER = datetime.max.replace(tzinfo=UTC)


def form(state: State, module_id: str, request: ThoughtRequest) -> None:
    """Add a candidate. Finding the same thought again does not make it new."""
    if not request.about:
        raise ValueError("a thought must be about at least one record")
    for id_ in request.about:
        if not exists(state, id_):
            raise ValueError(f"cannot form a thought about {id_}, which does not exist")
    if request.goal_id and request.goal_id not in state.goals:
        raise ValueError(f"there is no goal {request.goal_id}")
    for topic in request.doubts:
        if state.belief(topic) is None:
            raise ValueError(f"nothing is believed about {topic.subject} {topic.attribute}")
    if request.analogy and request.analogy.memory not in request.about:
        raise ValueError("an analogy must be about the memory it was taken from")
    if any(_is_same(thought.request, request) for thought in state.current_thoughts()):
        return
    failed = request.analogy.fails_because if request.analogy else ""
    number = len(state.thoughts) + 1
    state.add_thought(
        Thought(
            id=f"{state.instance_id}/t{number}",
            number=number,
            revision=1,
            request=request,
            formed_by=module_id,
            formed_at=state.time,
            status=ThoughtStatus.SETTLED if failed else ThoughtStatus.CANDIDATE,
            why=failed or "formed",
            stopped=StopCause.UNFIT if failed else None,
            step=state.steps,
            at=state.time,
            return_when=request.return_when or tuple(_whatever_it_is_about(state, request)),
            stays_local=any(state.stays_local(id_) for id_ in (*request.about, request.goal_id))
            or any(state.beliefs[topic][-1].stays_local for topic in request.doubts),
        )
    )
    _reconsider_doubts(state, state.thoughts[f"{state.instance_id}/t{number}"][-1])


def stop(state: State, request: Stop) -> None:
    """Let a module stop a thought. The return conditions stay armed, and no goal changes."""
    if request.thought_id not in state.thoughts:
        raise ValueError(f"there is no thought {request.thought_id}")
    if request.cause not in _MODULES_MAY:
        raise ValueError(f"a module cannot stop a thought as {request.cause}")
    thought = state.thoughts[request.thought_id][-1]
    if thought.status not in LIVE_THOUGHT:
        return
    if request.cause is StopCause.ACCEPTED:
        _arm(state, thought)
        change(state, thought, ThoughtStatus.SETTLED, request.why, stopped=request.cause)
    else:
        _park(state, thought, request.cause, request.why)


def take_up(state: State, request: TakeUp) -> None:
    """Think about it again with nothing new. That is no news, so it renews no interest."""
    if request.thought_id not in state.thoughts:
        raise ValueError(f"there is no thought {request.thought_id}")
    thought = state.thoughts[request.thought_id][-1]
    if thought.status is ThoughtStatus.DORMANT:
        change(
            state,
            thought,
            ThoughtStatus.CANDIDATE,
            request.why,
            stopped=None,
            came_back_by="itself",
        )


def develop(state: State, request: Develop) -> None:
    """Give a thought its suggestion. Whether to act on it is decided elsewhere."""
    if request.thought_id not in state.thoughts:
        raise ValueError(f"there is no thought {request.thought_id}")
    thought = state.thoughts[request.thought_id][-1]
    if thought.request.suggests or not thought.request.goal_id:
        raise ValueError(f"{thought.id} has a suggestion already, or serves no goal")
    if thought.status in LIVE_THOUGHT:
        developed = replace(thought.request, suggests=request.suggests)
        status = ThoughtStatus.CANDIDATE
        thought = change(state, thought, status, request.why, stopped=None, request=developed)
        _consider(state, thought)


def review(state: State) -> None:
    """Cancel thoughts that lost their ground, and take up again what is open once more."""
    for thought in list(state.current_thoughts()):
        reason, record = _lost_ground(state, thought)
        if thought.status in LIVE_THOUGHT and reason:
            change(
                state,
                thought,
                ThoughtStatus.SETTLED,
                reason,
                stopped=StopCause.OBSOLETE,
                because=record,
            )
        elif (
            thought.status in LIVE_THOUGHT
            and thought.request.doubts
            and _is_answered(state, thought)
        ):
            change(
                state,
                thought,
                ThoughtStatus.SETTLED,
                "everything it put in question has been looked at",
                stopped=StopCause.ANSWERED,
                because=state.beliefs[thought.request.doubts[-1]][-1].id,
            )
        elif thought.status is ThoughtStatus.DELIBERATING:
            _follow(state, thought)
        elif thought.stopped is StopCause.OBSOLETE and not reason:
            _park(state, thought, StopCause.SCHEDULED, "what it rested on is back")
        elif thought.stopped is StopCause.ANSWERED and not _is_answered(state, thought):
            change(
                state,
                thought,
                ThoughtStatus.CANDIDATE,
                "what answered it no longer stands",
                stopped=None,
                because="",
            )


def _follow(state: State, thought: Thought) -> None:
    """What became of the suggestion. Being heard is not proof that it was useful."""
    proposal = proposal_of(state, thought)
    if proposal and proposal.status is ProposalStatus.DONE:
        change(
            state,
            thought,
            ThoughtStatus.SETTLED,
            f"{proposal.id} was carried out",
            stopped=StopCause.ANSWERED,
            because=proposal.id,
        )
    elif proposal and proposal.status is ProposalStatus.REJECTED:
        if is_declined(state, thought):
            why = f"{proposal.id} was declined"
            _arm(state, thought)
            change(
                state,
                thought,
                ThoughtStatus.SETTLED,
                why,
                stopped=StopCause.ACCEPTED,
                because=proposal.id,
            )
    elif proposal and proposal.status is ProposalStatus.FAILED and proposal.step >= thought.step:
        _park(state, thought, StopCause.INTERRUPTED, f"{proposal.id} failed: {proposal.reason}")


def proposal_of(state: State, thought: Thought) -> Proposal | None:
    """The latest proposal that came from this thought."""
    found = [p for p in state.current_proposals() if p.thought_id == thought.id]
    return found[-1] if found else None


def is_declined(state: State, thought: Thought) -> bool:
    """The host said no, and nothing that matters to it has changed since."""
    proposal = proposal_of(state, thought)
    if proposal is None or proposal.status is not ProposalStatus.REJECTED:
        return False
    topics = {c.topic for c in topics_of(state.goals[proposal.goal_id][-1])}
    topics |= {relied.topic for relied in proposal.relies_on}
    return not any(
        belief.step > proposal.step and belief.change is not BeliefChange.SUPPORT
        for topic in topics
        for belief in state.beliefs.get(topic, ())
    )


def why_withheld(state: State, thought: Thought) -> str:
    """Why this idea should not be offered at this moment, or nothing.

    Whether it is still true and wanted is checked for every proposal. This is about manners.
    """
    if is_declined(state, thought):
        return "it was declined, and nothing has changed"
    heard = _heard(state, thought)
    if not heard or state.time - heard[-1].arrived_at >= QUIET:
        return ""
    latest = [o for o in heard if o.step == heard[-1].step]
    if any(_is_relevant(state, thought, o.id) for o in latest):
        return ""
    return f"it would interrupt: {latest[-1].id} is about something else"


def next_opening(state: State, thought: Thought) -> datetime | None:
    """When an idea that would interrupt now can be offered after all."""
    if thought.status is not ThoughtStatus.DELIBERATING or not why_withheld(state, thought):
        return None
    if is_declined(state, thought):
        return None
    return _heard(state, thought)[-1].arrived_at + QUIET


def _heard(state: State, thought: Thought) -> list[Observation]:
    """What others have said where the goal belongs."""
    goal = state.goals[thought.request.goal_id][-1]
    scope = state.observations[goal.origin].input.scope
    return [
        o
        for o in state.observations.values()
        if o.input.scope == scope and speaker(state, o) not in (state.instance_id, "reminder")
    ]


def _said_by_another(state: State, thought: Thought) -> tuple[str, str] | None:
    """Who has already contributed this idea, in the same words or the same claims."""
    suggests = thought.request.suggests
    if suggests is None:
        return None
    content = _plain(suggests.effect.content)
    since = state.observations.get(thought.origin)
    for observation in state.observations.values():
        who = speaker(state, observation)
        is_earlier = (
            observation.number <= since.number if since else observation.step <= thought.step
        )
        if is_earlier or who == state.instance_id or not state.is_live(observation.id):
            continue
        said = observation.input.claims or ()
        if (content and content in _plain(observation.input.content)) or any(
            claim.topic == new.topic and same_value(claim.value, new.value)
            for claim in said
            for new in suggests.contributes
        ):
            return who, observation.id
    return None


def _plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def wake(state: State, new_observations: Collection[str], memory: Memory) -> None:
    """Bring back thoughts whose return condition came true, and drop those long forgotten."""
    changed = {c.topic: c.because for c in state.changes if isinstance(c, Belief)}
    forgotten_after = timedelta(days=memory.settings.half_life_days) * _FORGOTTEN_AFTER
    for thought in list(state.current_thoughts()):
        waits = thought.status is ThoughtStatus.DORMANT or thought.stopped is StopCause.ACCEPTED
        if not waits or is_declined(state, thought):
            continue
        found = (
            _matched(state, thought, new_observations, changed)
            or _due(state, thought)
            or _stands_again(state, thought)
        )
        if found:
            why, cue = found
            _come_back(state, thought, "condition", why, cue)
        elif not thought.request.goal_id and state.time - thought.at >= forgotten_after:
            change(state, thought, ThoughtStatus.DROPPED, "nothing brought it back")


def associate(state: State) -> None:
    """Bring back dormant thoughts because something called up what they are about.

    That is either something new, or a memory its own mind wandered to.
    """
    wandered_to = {r.record_id for r in state.recalled if "wander" in r.routes}
    new = {o.id for o in _new_observations(state)} | wandered_to
    strength = {
        r.record_id: (r.activation, next(iter(new.intersection(r.cues))))
        for r in state.recalled
        if r.included and new.intersection(r.cues)
    }
    for thought in list(state.current_thoughts()):
        if thought.status is not ThoughtStatus.DORMANT or thought.step == state.steps:
            continue
        found = [(id_, *strength[id_]) for id_ in thought.request.about if id_ in strength]
        found = [
            item
            for item in found
            if item[1] >= _COMES_BACK_AT and (item[0] != item[2] or item[0] in wandered_to)
        ]
        if found:
            id_, _, cue = max(found, key=lambda item: item[1])
            _come_back(state, thought, "recall", f"{cue} brought {id_} to mind", cue)


def _come_back(state: State, thought: Thought, by: str, why: str, cue: str) -> None:
    is_loose = bool(cue) and not _is_relevant(state, thought, cue)
    if is_loose and thought.rests_until and state.time < thought.rests_until:
        return
    change(
        state,
        thought,
        ThoughtStatus.CANDIDATE,
        why,
        stopped=None,
        cue=cue,
        came_back_by=by,
        returns=thought.returns + 1,
    )


def weigh(state: State, weight: Weight) -> None:
    if weight.thought_id not in state.thoughts:
        raise ValueError(f"there is no thought {weight.thought_id}")
    if not -1 <= weight.amount <= 1:
        raise ValueError(f"the weight {weight.source} is not between -1 and 1")
    state.weights.append(weight)


def attend(
    state: State, memory: Memory, effort: Effort, *, places_limit: int | None = None
) -> tuple[Attention, ...]:
    """Choose which candidates get attention, then ask of each whether anything can be done."""
    weights: dict[str, tuple[Weight, ...]] = {}
    for weight in state.weights:
        weights[weight.thought_id] = (*weights.get(weight.thought_id, ()), weight)
    busy = [t for t in state.current_thoughts() if t.status is ThoughtStatus.DELIBERATING]
    places = (memory.settings.working if places_limit is None else places_limit) - len(busy)
    candidates = [t for t in state.current_thoughts() if is_waiting(t)]
    candidates.sort(key=lambda t: _order(state, t, weights.get(t.id, ())))
    results = []
    for place, thought in enumerate(candidates):
        own = weights.get(thought.id, ())
        conflict = _strongest(own, 1) >= STRONG and _strongest(own, -1) >= STRONG
        reason = _why_first(state, thought, own)
        beat = tuple(t.id for t in candidates[place + 1 :])
        attended = False
        if place >= places:
            reason = f"no place left among {memory.settings.working}"
            if state.time - thought.at >= _FADES:
                change(state, thought, ThoughtStatus.DROPPED, "never attended to, and faded")
        elif not effort.spend(1):
            reason = "no effort left"
            if thought.stopped is not StopCause.NO_BUDGET:
                _park(state, thought, StopCause.NO_BUDGET, reason)
        else:
            attended = True
            thought = change(
                state,
                thought,
                ThoughtStatus.ATTENDED,
                reason,
                effort=thought.effort + 1,
                stopped=None,
            )
            _consider(state, thought)
        results.append(Attention(thought.id, attended, reason, beat, own, conflict))
    return tuple(results)


def is_waiting(thought: Thought) -> bool:
    """Ready for attention now, including what only lacked the effort last time."""
    return thought.status is ThoughtStatus.CANDIDATE or thought.stopped is StopCause.NO_BUDGET


def _is_answered(state: State, thought: Thought) -> bool:
    if thought.request.doubts:
        return all(is_news_since(state, topic, thought) for topic in thought.request.doubts)
    if not thought.request.asks:
        return True
    belief = state.belief(thought.request.asks)
    return belief is not None and belief.status is BeliefStatus.HELD


def _order(state: State, thought: Thought, weights: tuple[Weight, ...]) -> tuple:
    """Goals and deadlines first. Then the single strongest reason, never a total."""
    goal = _goal(state, thought)
    is_open = goal is not None and goal.status in ACTIVE_GOAL
    return (
        not is_open,
        -(goal.request.importance if goal and is_open else 0),
        (goal.request.expires_at if goal and is_open else None) or _NEVER,
        -_strongest(weights, 1),
        _strongest(weights, -1),
        -thought.at.timestamp(),
        thought.number,
    )


def _strongest(weights: Iterable[Weight], sign: int) -> float:
    return max((sign * w.amount for w in weights if sign * w.amount > 0), default=0.0)


def _why_first(state: State, thought: Thought, weights: tuple[Weight, ...]) -> str:
    goal = _goal(state, thought)
    if goal and goal.status in ACTIVE_GOAL:
        reason = f"it serves {goal.id}"
    else:
        reason = "it is on its mind"
    strongest = max(weights, key=lambda w: w.amount, default=None)
    if strongest and strongest.amount > 0:
        reason += f", and {strongest.source}: {strongest.why}"
    return reason


def _consider(state: State, thought: Thought) -> None:
    """Could a next step change anything? Rules only."""
    request = thought.request
    if request.asks:
        if _is_answered(state, thought):
            belief = state.belief(request.asks)
            assert belief is not None
            change(
                state,
                thought,
                ThoughtStatus.SETTLED,
                f"{request.asks.subject} {request.asks.attribute} is {belief.value}",
                stopped=StopCause.ANSWERED,
                because=belief.id,
            )
            return
        _park(state, thought, StopCause.NO_EVIDENCE, "nothing known answers it yet")
        return
    cue = thought.cue or thought.origin
    if thought.cue in state.unread:
        _park(state, thought, StopCause.NO_EVIDENCE, f"{thought.cue} is not understood yet")
        return
    if thought.cue and not _is_relevant(state, thought, cue):
        count = thought.false_matches + 1
        rest = min(_REST * 2 ** min(count - 1, 20), _LONGEST_REST)
        _park(
            state,
            thought,
            StopCause.DISPLACED,
            f"{cue} has nothing to do with it",
            false_matches=count,
            rests_until=state.time + rest,
        )
        return
    goal = _goal(state, thought)
    is_the_moment = goal is not None and goal.status is GoalStatus.OPEN
    if is_the_moment and request.suggests is None and _is_relevant(state, thought, cue):
        _park(state, thought, StopCause.UNDEVELOPED, f"it may help with {goal.id}, but not how")
    elif request.suggests is None or goal is None:
        _park(state, thought, StopCause.SCHEDULED, "nothing to do about it now")
    elif not all(holds(state, claim) for claim in request.suggests.relies_on):
        _park(state, thought, StopCause.NO_EVIDENCE, "what it relies on is not known to be so")
    elif not is_the_moment or not _is_relevant(state, thought, cue):
        _park(state, thought, StopCause.SCHEDULED, f"not the moment for {goal.id}")
    else:
        change(
            state,
            thought,
            ThoughtStatus.DELIBERATING,
            f"it may help with {goal.id}",
            false_matches=0,
            rests_until=None,
        )


def _is_relevant(state: State, thought: Thought, cue: str) -> bool:
    """Whether what was said names what the thought is for. Matching a condition is not enough.

    It also counts if the goal, in its own words, names what the cue is about.
    """
    if cue not in state.observations:
        return True
    words = [cue, *_words_read(state, cue)]
    goal = _goal(state, thought)
    aim = f" {_plain(goal.request.aim)} " if goal else ""
    if any(f" {_plain(c.subject)} " in aim for c in state.observations[cue].input.claims or ()):
        return True
    return any(
        mentions(state, id_, subject)
        for id_ in words
        for subject in _subjects(state, thought.request)
    )


def _subjects(state: State, request: ThoughtRequest) -> set[str]:
    """What it is for. Without a goal, what it is about."""
    subjects = {request.asks.subject} if request.asks else set()
    if request.suggests:
        subjects |= {claim.subject for claim in request.suggests.relies_on}
    if request.goal_id:
        return subjects | {c.subject for c in topics_of(state.goals[request.goal_id][-1])}
    for id_ in request.about:
        if id_ in state.observations:
            subjects |= {c.subject for c in state.observations[id_].input.claims or ()}
    return subjects


def _park(state: State, thought: Thought, cause: StopCause, why: str, **more: object) -> None:
    """Dormancy needs a cause and a way back. Without a way back, let it go."""
    if not thought.return_when and cause is not StopCause.NO_BUDGET:
        change(state, thought, ThoughtStatus.DROPPED, f"{why}, and nothing would bring it back")
        return
    _arm(state, thought)
    change(state, thought, ThoughtStatus.DORMANT, why, stopped=cause, because="", **more)


def _arm(state: State, thought: Thought) -> None:
    """From now on, only something that becomes true brings it back, not what is already so."""
    for index, condition in enumerate(thought.return_when):
        trigger = f"{thought.id}/{index}"
        if isinstance(condition, After):
            state.consumed |= {
                f"{trigger}#{n}" for n in range(occurrences_due(condition, state.time))
            }
        elif not _is_event(condition):
            is_so = is_true(state, thought.origin, condition, (), ())
            (state.consumed.add if is_so else state.consumed.discard)(trigger)


def _is_event(condition: Condition) -> bool:
    """Whether it can only be true at the moment something arrives."""
    if isinstance(condition, AllOf):
        return any(map(_is_event, condition.conditions))
    return isinstance(condition, Changes | Mentions)


def _lost_ground(state: State, thought: Thought) -> tuple[str, str]:
    goal = _goal(state, thought)
    if goal and goal.status not in ACTIVE_GOAL:
        return f"goal {goal.id} is {goal.status}: {goal.cause}", goal.id
    for id_ in thought.request.about:
        if id_ in state.observations and not state.is_live(id_):
            return f"{id_} was corrected", id_
    said = _said_by_another(state, thought)
    if said:
        return f"{said[0]} has already said it", said[1]
    for claim in thought.request.suggests.relies_on if thought.request.suggests else ():
        if is_contradicted(state, claim):
            belief = state.belief(claim.topic)
            assert belief is not None
            return f"no longer believed: {say(claim)}", belief.because
    return "", ""


def _due(state: State, thought: Thought) -> tuple[str, str] | None:
    """Conditions that came true with nobody saying anything. Missed occurrences count once."""
    found = None
    for index, condition in enumerate(thought.return_when):
        trigger = f"{thought.id}/{index}"
        if isinstance(condition, After):
            due = occurrences_due(condition, state.time)
            triggers = {f"{trigger}#{n}" for n in range(due)}
        elif _is_event(condition):
            continue
        elif is_true(state, thought.origin, condition, (), ()):
            triggers = {trigger}
        else:
            state.consumed.discard(trigger)
            continue
        if triggers - state.consumed:
            state.consumed |= triggers
            found = (describe(condition), "")
    return found


def _stands_again(state: State, thought: Thought) -> tuple[str, str] | None:
    """A doubt about the answer was lifted, so nothing new was said that could bring it back."""
    if thought.request.asks and thought.stopped is StopCause.NO_EVIDENCE:
        if _is_answered(state, thought):
            return "the doubt about its answer is gone", ""
    return None


def _matched(
    state: State, thought: Thought, new: Collection[str], changed: Mapping[Topic, str]
) -> tuple[str, str] | None:
    """The condition that something new met, preferring news that is to the point."""
    found = []
    for id_ in new:
        because_of_it = {topic for topic, because in changed.items() if because == id_}
        found += [
            (describe(condition), id_)
            for condition in thought.return_when
            if _is_event(condition)
            and is_true(state, thought.origin, condition, [id_], because_of_it)
        ]
        if thought.cue and thought.cue in _words_read(state, id_):
            found.append((f"{thought.cue} is understood now", id_))
    found.sort(key=lambda item: not _is_relevant(state, thought, item[1]))
    return found[0] if found else None


def _words_read(state: State, reading: str) -> set[str]:
    return {state.by_ref[ref] for ref in state.observations[reading].input.interprets}


def next_times(state: State, thought: Thought) -> Iterator[datetime]:
    if thought.status is not ThoughtStatus.DORMANT:
        return
    for condition in thought.return_when:
        if not isinstance(condition, After):
            continue
        if condition.at > state.time:
            yield condition.at
        elif condition.every:
            passed = (state.time - condition.at) // condition.every + 1
            yield condition.at + passed * condition.every


def _whatever_it_is_about(state: State, request: ThoughtRequest) -> Iterator[Condition]:
    if request.asks:
        yield Changes(request.asks)
    for topic in request.doubts:
        yield Changes(topic)
    for subject in sorted(_subjects(state, request)):
        yield Mentions(subject)


def _new_observations(state: State) -> list[Observation]:
    return [o for o in state.observations.values() if o.step == state.steps]


def _goal(state: State, thought: Thought) -> Goal | None:
    history = state.goals.get(thought.request.goal_id)
    return history[-1] if history else None


def _is_same(first: ThoughtRequest, second: ThoughtRequest) -> bool:
    def key(request: ThoughtRequest) -> tuple:
        return (
            request.form,
            None if request.says or request.asks else frozenset(request.about),
            request.says,
            request.goal_id,
            request.asks,
            None if request.says else request.suggests,
            frozenset(request.doubts),
            request.analogy and request.analogy.memory,
        )

    return key(first) == key(second)


def exists(state: State, id_: str) -> bool:
    return (
        id_ in state.observations
        or id_ in state.goals
        or id_ in state.thoughts
        or any(b.id == id_ for b in state.current_beliefs())
        or state.pattern_by_id(id_) is not None
    )


def change(
    state: State, thought: Thought, status: ThoughtStatus, why: str, **more: object
) -> Thought:
    revised = replace(
        thought,
        revision=thought.revision + 1,
        status=status,
        why=why,
        step=state.steps,
        at=state.time,
        **more,
    )
    state.add_thought(revised)
    _reconsider_doubts(state, revised)
    return revised


def _reconsider_doubts(state: State, thought: Thought) -> None:
    for topic in thought.request.doubts:
        reconsider(state, topic, thought.id)
