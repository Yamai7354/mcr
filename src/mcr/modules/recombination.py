"""thinking.recombination: borrowing a way of doing something from a distant memory. Theory T11.

Pairs are chosen by rule: an open goal nobody has an answer to, and a memory of something else
that has a role in common with it. A text model then works out the mapping and what must hold.
The result is imagined. A failed one is kept with its reason. Design: docs/cognition.md.
"""

import hashlib
from collections.abc import Iterator
from datetime import timedelta
from typing import Any, NamedTuple

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.memory import topics_of
from mcr.modules.asking import may_ask_again, name, quote, show, written_object
from mcr.records import (
    Analogy,
    Belief,
    BeliefStatus,
    Goal,
    GoalStatus,
    Observation,
    ThoughtForm,
    ThoughtRequest,
    Work,
    WorkRequest,
    WorkStatus,
)
from mcr.view import RecordType

_LONGEST = 300
"""Longer pieces of an answer, in characters, are not used."""
_MOST_PIECES = 6

_ASKS = """\
Does the way things work in the memory suggest a way to reach the goal? The two are about
different things, so say what stands for what, and what would have to be true for it to work.
Most pairs have nothing to offer. Answer with one JSON object and nothing else.
If it carries over: {"idea": "one short sentence", "mapping": {"in the memory": "for the goal"}, \
"needs": ["something that must be true"]}
If it does not: {"idea": "", "mapping": {}, "needs": [], "why_not": "a few words"}"""


class _Pair(NamedTuple):
    goal: Goal
    memory: Observation


class Recombination:
    def __init__(self, setup: ModuleSetup) -> None:
        self._most = int(setup.settings["per_goal"])
        self._pairing = str(setup.settings["pairing"])
        if self._pairing not in ("shared", "random"):
            raise ValueError('pairing must be "shared" or "random"')
        self._first_retry = timedelta(minutes=float(setup.settings["retry_minutes"]))

    def run(self, context: StepContext) -> None:
        tried = context.state.setdefault("tried", {})
        self._use_answers(context, tried)
        for goal in context.view.goals:
            if goal.status is not GoalStatus.OPEN or goal.request.options:
                continue
            if not context.effort.spend(1):
                return
            pair = self._next(context, goal, tried.setdefault(goal.id, {}))
            if pair:
                self._ask(context, pair, tried[goal.id])

    def close(self) -> None:
        pass

    def _next(self, context: StepContext, goal: Goal, tried: dict[str, Any]) -> _Pair | None:
        """The pair being worked on, or else a new one. One at a time for each goal."""
        for memory_id, prompt in tried.items():
            memory = context.view.observation(memory_id)
            if prompt and memory:
                return _Pair(goal, memory)
        if len(tried) >= self._most:
            return None
        memories = [m for m in self._ranked(context, goal) if m.id not in tried]
        return _Pair(goal, memories[0]) if memories else None

    def _ranked(self, context: StepContext, goal: Goal) -> list[Observation]:
        """Memories of other things. The one that shares most roles with the goal comes first."""
        known = _known(context, goal)
        subjects = {claim.subject for claim in topics_of(goal)} | {b.topic.subject for b in known}
        roles = {claim.attribute for claim in topics_of(goal)} | {b.topic.attribute for b in known}
        similarity = context.given.get("similarity")
        distant = []
        for memory in context.view.observations:
            claims = memory.input.claims or ()
            if memory.id == goal.origin or not claims or context.view.was_corrected(memory.id):
                continue
            if any(claim.subject in subjects for claim in claims):
                continue
            alike = similarity.between(goal.id, memory.id) if similarity else None
            if alike is not None and alike >= similarity.alike_from:
                continue
            distant.append((len({c.attribute for c in claims} & roles), memory))
        if self._pairing == "random":
            return [m for _, m in sorted(distant, key=lambda d: _shuffled(goal.id, d[1].id))]
        shared = [item for item in distant if item[0]]
        return [m for _, m in sorted(shared, key=lambda item: (-item[0], -item[1].number))]

    def _ask(self, context: StepContext, pair: _Pair, tried: dict[str, Any]) -> None:
        request = _question(pair, _known(context, pair.goal))
        earlier = [w for w in context.work if w.request.prompt == request.prompt]
        if may_ask_again(earlier, context.now, self._first_retry):
            context.questions.append(request)
        tried[pair.memory.id] = request.prompt

    def _use_answers(self, context: StepContext, tried: dict[str, dict[str, Any]]) -> None:
        answers = {w.request.prompt: w for w in context.work if w.status is WorkStatus.ANSWERED}
        for goal_id, pairs in tried.items():
            for memory_id, prompt in pairs.items():
                work = answers.get(prompt) if prompt else None
                if work is None or not context.effort.spend(1):
                    continue
                pairs[memory_id] = ""
                found, problem = _understand(work, memory_id)
                context.notes.append(
                    {
                        "what": "recombined",
                        "work": work.id,
                        "goal": goal_id,
                        "memory": memory_id,
                        "unusable_because": problem,
                    }
                )
                if found:
                    idea, analogy = found
                    context.thoughts.append(
                        ThoughtRequest(
                            ThoughtForm.STATEMENT,
                            about=(goal_id, memory_id),
                            says=idea,
                            goal_id=goal_id,
                            imagined=True,
                            analogy=analogy,
                        )
                    )


def _understand(work: Work, memory_id: str) -> tuple[tuple[str, Analogy] | None, str]:
    found = written_object(work) or {}
    idea, mapping, needs = found.get("idea"), found.get("mapping"), found.get("needs")
    if not (isinstance(idea, str) and isinstance(mapping, dict) and isinstance(needs, list)):
        return None, "the answer has the wrong shape"
    pairs = tuple(mapping.items())
    texts = [idea, *needs, *(text for pair in pairs for text in pair)]
    if any(not isinstance(text, str) or len(text) > _LONGEST for text in texts):
        return None, "a piece of the answer is not a short text"
    if len(pairs) > _MOST_PIECES or len(needs) > _MOST_PIECES:
        return None, f"more than {_MOST_PIECES} pieces"
    why_not = ""
    if not idea.strip():
        why_not = str(found.get("why_not") or "no reason given")[:_LONGEST]
    elif not pairs or not needs:
        why_not = "it does not say what stands for what, or what must hold"
    return (idea.strip(), Analogy(memory_id, pairs, tuple(needs), why_not)), ""


def _known(context: StepContext, goal: Goal) -> list[Belief]:
    """What is held about the things the goal names."""
    aim = f" {goal.request.aim.casefold()} "
    subjects = {claim.subject for claim in topics_of(goal)}
    return [
        b
        for b in context.view.beliefs
        if b.status is BeliefStatus.HELD
        and (b.topic.subject in subjects or f" {b.topic.subject.casefold()} " in aim)
    ]


def _question(pair: _Pair, known: list[Belief]) -> WorkRequest:
    lines = [f"The goal: {quote(pair.goal.request.aim)}"]
    if known:
        lines += ["What is known about it:"]
        lines += [f"- {name(b.topic)} is {show(b.value)}" for b in known]
    lines += ["A memory of something else:", *_told_by(pair.memory), "", _ASKS]
    return WorkRequest(
        role="generate",
        prompt="\n".join(lines),
        about=pair.memory.id,
        includes=(pair.goal.id,),
        relies_on=tuple(b.topic for b in known),
        deadline=pair.goal.request.expires_at,
    )


def _told_by(memory: Observation) -> Iterator[str]:
    if memory.input.content:
        yield f"- {quote(memory.input.content)}"
    for claim in memory.input.claims or ():
        yield f"- {name(claim.topic)} was {show(claim.value)}"


def _shuffled(goal_id: str, memory_id: str) -> str:
    """An order with no meaning in it that comes out the same on replay."""
    return hashlib.sha256(f"{goal_id} {memory_id}".encode()).hexdigest()


RECOMBINATION = ModuleSpec(
    id="thinking.recombination",
    version="1.0",
    phases=(Phase.MAINTAIN,),
    build=Recombination,
    uses=frozenset({"similarity"}),
    services=frozenset({"generate"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.BELIEFS, RecordType.GOALS}),
    settings={
        "per_goal": Setting(3, "How many memories it tries for one goal, successful or not"),
        "pairing": Setting(
            "shared", '"shared" picks memories with a role in common, "random" is for comparison'
        ),
        "retry_minutes": Setting(
            5.0, "Wait after a service failure, doubled after each further failure"
        ),
    },
)
