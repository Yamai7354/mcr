"""thinking.initiation: asking for time to think, and choosing what to do with it.

It cannot take time, only ask for it and say why. What it asks about over and over with nothing
new comes back later each time. Theories T2 and T9. Design: docs/time.md, "Thinking on its own
initiative".
"""

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.modules.motivation import progress, wondered_about
from mcr.records import (
    BeliefStatus,
    OpportunityReason,
    OpportunityRequest,
    OpportunityStatus,
    Recall,
    Space,
    StopCause,
    TakeUp,
    Thought,
    ThoughtForm,
    ThoughtRequest,
    ThoughtStatus,
    Want,
    WorkStatus,
)
from mcr.thoughts import is_waiting
from mcr.view import RecordType

_SOON = timedelta(days=1)
_LONGEST_REST = timedelta(days=30)
_REMEMBERS = 200
"""For how many subjects it knows when it last thought about them."""
_COULD_ASK_AGAIN = (WorkStatus.FAILED, WorkStatus.DROPPED, WorkStatus.STALE)
_FIRST_GUESS = 20
"""Effort to ask for until it knows what such a step takes."""


@dataclass(frozen=True)
class _Idea:
    """Something it could do with free time."""

    reason: OpportunityReason
    about: str
    hopes_to: str
    basis: str
    """What it rests on. While this stays the same, thinking again has nothing new to go on."""
    inference: int = 0
    before: datetime | None = None
    cost_of_waiting: float = 0.0

    @property
    def key(self) -> str:
        return _key(self.reason, self.about)


class Initiation:
    def __init__(self, setup: ModuleSetup) -> None:
        settings = setup.settings
        self._rest = timedelta(minutes=float(settings["rest_minutes"]))
        self._wander_rest = timedelta(hours=float(settings["wander_every_hours"]))
        self._most_in_a_row = int(settings["most_in_a_row"])

    def run(self, context: StepContext) -> None:
        granted = _answered(context, OpportunityStatus.GRANTED)
        if context.phase is Phase.RECALL:
            self._begin(context, granted)
            context.provided["wander"] = True
        else:
            self._look_back(context, granted)
            self._look_ahead(context)

    def close(self) -> None:
        pass

    def _begin(self, context: StepContext, granted: list[OpportunityRequest]) -> None:
        """Use the time for what it was given for."""
        context.state["wandered_to"] = ""
        for request in granted:
            if request.reason in (OpportunityReason.UNFINISHED, OpportunityReason.CURIOSITY):
                context.thoughts.append(
                    TakeUp(request.about, f"there was time for it: {request.id}")
                )
            elif request.reason is OpportunityReason.WANDER:
                start = _somewhere(context)
                if start:
                    context.state["wandered_to"] = start
                    context.recalled.append(Recall(start, 1.0, "wander", start))

    def _look_back(self, context: StepContext, granted: list[OpportunityRequest]) -> None:
        state = context.state
        rests = state.setdefault("rests", {})
        for request in (*granted, *_answered(context, OpportunityStatus.REFUSED)):
            entry = rests.get(_key(request.reason, request.about))
            if entry and entry["from"] == request.wanted_from.isoformat():
                entry["count"] += 1
                rest = self._base(request.reason) * 2 ** min(entry["count"], 20)
                entry["from"] = (context.now + min(rest, _LONGEST_REST)).isoformat()
        if context.view.has_news:
            state["in_a_row"] = 0
        elif _was_given_time(context):
            state["in_a_row"] = state.get("in_a_row", 0) + 1
        for request in granted:
            state.setdefault("cost", {})[request.reason] = context.effort.used
        start = state.get("wandered_to")
        if start:
            found = _association(context, start)
            context.notes.append({"what": "wandered", "from": start, "to": found})
            if found:
                context.thoughts.append(
                    ThoughtRequest(ThoughtForm.ASSOCIATION, about=(start, found), imagined=True)
                )

    def _look_ahead(self, context: StepContext) -> None:
        """Ask for the most pressing thing of each kind, or decline."""
        if context.state.get("in_a_row", 0) >= self._most_in_a_row:
            why = f"{self._most_in_a_row} opportunities in a row with nothing from outside"
            context.notes.append({"what": "declined", "because": why})
            return
        chosen: dict[OpportunityReason, tuple[tuple, Want]] = {}
        for idea in _ideas(context):
            if not context.effort.spend(1):
                context.notes.append({"what": "declined", "because": "no effort left to choose"})
                break
            want = self._want(context, idea)
            order = (-idea.cost_of_waiting, want.wanted_from, idea.key)
            if idea.before and idea.before <= want.wanted_from:
                continue
            if idea.reason not in chosen or order < chosen[idea.reason][0]:
                chosen[idea.reason] = order, want
        else:
            if not chosen:
                why = "nothing is worth the time"
                context.notes.append({"what": "declined", "because": why})
        context.wants.extend(want for _, want in chosen.values())

    def _want(self, context: StepContext, idea: _Idea) -> Want:
        rests = context.state["rests"]
        entry = rests.get(idea.key)
        if entry is None or entry["basis"] != idea.basis:
            rests.pop(idea.key, None)
            start = (context.now + self._base(idea.reason)).isoformat()
            entry = rests[idea.key] = {"basis": idea.basis, "count": 0, "from": start}
            for key in list(rests)[:-_REMEMBERS]:
                del rests[key]
        return Want(
            idea.reason,
            idea.about,
            idea.hopes_to,
            wanted_from=datetime.fromisoformat(entry["from"]),
            wanted_before=idea.before,
            effort=context.state.get("cost", {}).get(idea.reason, _FIRST_GUESS),
            inference=idea.inference,
            cost_of_waiting=idea.cost_of_waiting,
        )

    def _base(self, reason: OpportunityReason) -> timedelta:
        return self._wander_rest if reason is OpportunityReason.WANDER else self._rest


def _ideas(context: StepContext) -> Iterator[_Idea]:
    view = context.view
    for thought in view.thoughts:
        yield from _unfinished(context, thought)
        yield from _curious(context, thought)
    surprises = context.given.get("reflection", ())
    if surprises:
        yield _Idea(
            OpportunityReason.REFLECTION,
            surprises[0],
            f"find what {len(surprises)} surprises have in common",
            basis=" ".join(surprises),
            inference=1,
        )
    staged = [h.record_id for h in view.holdings if h.space is Space.STAGED]
    loose = [*view.backlog, *(staged if len(staged) * 2 >= view.capacity(Space.STAGED) else ())]
    if loose:
        yield _Idea(
            OpportunityReason.MAINTENANCE,
            loose[0],
            f"find a place for {len(loose)} loose memories",
            basis=hashlib.sha256(" ".join(sorted(loose)).encode()).hexdigest(),
        )
    if len(view.observations) > 1:
        latest = view.observations[-1].id
        yield _Idea(OpportunityReason.WANDER, "", "see where a memory leads", basis=latest)


def _unfinished(context: StepContext, thought: Thought) -> Iterator[_Idea]:
    """A thought that a goal still needs. Without a goal nothing is left undone."""
    goal = next((g for g in context.view.goals if g.id == thought.request.goal_id), None)
    if goal is None:
        return
    if is_waiting(thought):
        hopes_to, inference = "give it the attention it waits for", 0
    elif thought.status is ThoughtStatus.DORMANT and thought.stopped in (
        StopCause.UNDEVELOPED,
        StopCause.INTERRUPTED,
    ):
        asked = [w for w in context.view.work if w.request.about == thought.id]
        if asked and asked[-1].status not in _COULD_ASK_AGAIN:
            return  # an answer is on its way, or it came and nothing has changed since
        hopes_to, inference = "work out how it could help", 1
    else:
        return
    before = goal.request.expires_at
    left = max(timedelta(), before - context.now) if before else _SOON
    yield _Idea(
        OpportunityReason.UNFINISHED,
        thought.id,
        hopes_to,
        basis=f"{thought.cue} {thought.request.suggests is None}",
        inference=inference,
        before=before,
        cost_of_waiting=round(max(0.0, 1 - left / _SOON), 3),
    )


def _curious(context: StepContext, thought: Thought) -> Iterator[_Idea]:
    """A question that is becoming answerable."""
    if thought.status is not ThoughtStatus.DORMANT:
        return
    topic = thought.request.asks or wondered_about(thought)
    belief = context.view.belief(topic) if topic else None
    if topic is None or belief is None:
        return
    if belief.status is BeliefStatus.IN_QUESTION or progress(context.view, topic) > 0:
        yield _Idea(
            OpportunityReason.CURIOSITY,
            thought.id,
            f"understand {topic.subject} {topic.attribute} better",
            basis=f"{belief.id} {belief.revision}",
        )


def _answered(context: StepContext, status: OpportunityStatus) -> list[OpportunityRequest]:
    """Its own requests that got this answer. Only those of this step were just granted."""
    return [
        r
        for r in context.view.requests
        if r.asked_by == INITIATION.id
        and r.status is status
        and (status is not OpportunityStatus.GRANTED or r.step == context.step)
    ]


def _was_given_time(context: StepContext) -> bool:
    """Whether this step exists because of its own thinking. A due reminder is no such reason."""
    return any(
        r.status is OpportunityStatus.GRANTED
        and r.step == context.step
        and r.reason is not OpportunityReason.DUE
        for r in context.view.requests
    )


def _somewhere(context: StepContext) -> str:
    """A memory at random, the easily remembered ones more often."""
    view = context.view
    return _draw(context, {o.id: view.strength(o.id) for o in view.observations})


def _association(context: StepContext, start: str) -> str:
    """Something that the start called up, other than what it says itself."""
    beliefs = {b.id for b in context.view.beliefs}
    led_to = {
        r.record_id: r.activation
        for r in context.view.recalled
        if r.included and start in r.cues and r.record_id not in beliefs | {start}
    }
    return _draw(context, led_to)


def _draw(context: StepContext, weights: dict[str, float]) -> str:
    """One of them by chance, in proportion to its weight. The same again on replay."""

    def key(record_id: str) -> float:
        seed = f"{context.instance_id} {context.step} {record_id}"
        chance = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8]) + 1
        return -math.log(chance / (2**64 + 1)) / max(0.01, weights[record_id])

    return min(weights, key=key, default="")


def _key(reason: OpportunityReason, about: str) -> str:
    return f"{reason} {about}".strip()


INITIATION = ModuleSpec(
    id="thinking.initiation",
    version="1.0",
    phases=(Phase.RECALL, Phase.MAINTAIN),
    build=Initiation,
    provides=frozenset({"wander"}),
    uses=frozenset({"reflection"}),
    reads=frozenset(
        {
            RecordType.OBSERVATIONS,
            RecordType.BELIEFS,
            RecordType.GOALS,
            RecordType.THOUGHTS,
            RecordType.MEMORY,
            RecordType.RECALL,
            RecordType.REQUESTS,
            RecordType.WORK,
        }
    ),
    settings={
        "rest_minutes": Setting(
            10.0, "How long to wait before thinking about something, doubled after each time"
        ),
        "wander_every_hours": Setting(6.0, "The same for letting the mind wander"),
        "most_in_a_row": Setting(5, "Opportunities it may cause itself with no news in between"),
    },
)
