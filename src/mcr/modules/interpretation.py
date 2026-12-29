"""perception.interpretation: working out what plain words say about things already tracked.

It asks a decision service one closed question for each topic that current goals and beliefs
are about. It never invents a topic or a value. Design: docs/core.md, "From words to claims".
"""

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta

from mcr.beliefs import same_value
from mcr.candidates import as_claim
from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.modules.asking import may_ask_again, name, show
from mcr.records import (
    ACTIVE_GOAL,
    AllOf,
    Changes,
    Choice,
    Claim,
    ClaimValue,
    Condition,
    Goal,
    Holds,
    Observation,
    Question,
    Reading,
    ThoughtStatus,
    Topic,
    Work,
    WorkRequest,
    WorkStatus,
)
from mcr.view import AccessibleView, RecordType

_NOTHING = "none"
_OTHER = "other"


class Interpretation:
    def __init__(self, setup: ModuleSetup) -> None:
        self._sure_from = float(setup.settings["sure_from"])
        self._first_retry = timedelta(minutes=float(setup.settings["retry_minutes"]))
        self._extra_beliefs = max(0, int(setup.settings["extra_beliefs"]))
        self._context = max(0, int(setup.settings["context"]))

    def run(self, context: StepContext) -> None:
        asked: dict[str, list[Work]] = {}
        for work in context.work:
            asked.setdefault(work.request.about, []).append(work)
        discovery = context.given.get("discovery")
        for words in context.view.unread:
            if context.view.was_misread(words.id):
                continue  # Asking the same question again would repeat the mistake.
            status = context.view.sensory_mark(words.id)
            if status in {"pending", "unattended", "displaced"}:
                continue
            if context.view.attention_mark(words.id) == "unattended":
                continue
            if discovery is not None and words.id not in discovery["completed"]:
                continue  # Discovery owns the first pass; never race it.
            if not context.effort.spend(1):
                return
            earlier = asked.get(words.id, [])
            if earlier and earlier[-1].status is WorkStatus.ANSWERED:
                claims = (
                    self._understand_combined(earlier[-1], context)
                    if discovery is not None
                    else self._understand(earlier[-1])
                )
                if claims is not None:
                    context.readings.append(Reading(words.id, claims))
            elif may_ask_again(earlier, context.now, self._first_retry):
                request = self._ask(context.view, words)
                if discovery is not None:
                    request = self._combined_request(words, request, discovery["candidates"])
                if request is None:
                    context.readings.append(Reading(words.id, ()))
                else:
                    context.questions.append(request)

    def _combined_request(
        self, words: Observation, closed: WorkRequest | None, candidates: list[dict]
    ) -> WorkRequest | None:
        checks = []
        for candidate in candidates:
            if candidate["source"] != words.id:
                continue
            claim = as_claim(candidate)
            if claim is None:
                continue
            # Verify what the original speaker asserted, not whether it is true in the world.
            # Confidence scores are not evidence and the checker is not a second speaker.
            can_assert = candidate["modality"] == "asserted" and not candidate["uncertainty"]
            checked = replace(claim, tentative=not can_assert)
            checks.append(
                Question(
                    candidate["id"],
                    f"Does the message itself unambiguously assert, as current and unqualified, "
                    f"that {name(claim.topic)} is {json.dumps(claim.value)}? "
                    f"Proposed source excerpt: {json.dumps(candidate['excerpt'])}. "
                    "Reject questions, speculation, quotation, conditional "
                    "or time-limited statements.",
                    (
                        Choice(
                            "supported", "Yes, the original speaker directly asserts it", checked
                        ),
                        Choice("uncertain", "Possibly, but ambiguous or uncertain", claim),
                        Choice("unsupported", "No, or the scope, time or meaning differs"),
                    ),
                )
            )
        if not checks:
            return closed
        # Preserve closed checks for tracked topics, including those discovery missed. Resolve
        # disagreements across routes only after seeing all answers.
        if closed is not None:
            return replace(closed, questions=(*checks, *closed.questions))
        return WorkRequest(
            role="decide",
            prompt="The message to judge:\n" + _quote(words),
            questions=tuple(checks),
            about=words.id,
            includes=(words.id,),
            goes_first=True,
        )

    def _understand_combined(self, work: Work, context: StepContext) -> tuple[Claim, ...]:
        assert work.answer is not None
        claim_of = {(q.id, c.id): c.claim for q in work.request.questions for c in q.choices}
        grouped: dict[Topic, list[Claim]] = {}
        rejected: list[str] = []
        for chosen in work.answer.chosen:
            claim = claim_of[chosen.question, chosen.choice]
            if chosen.question.startswith("c"):
                context.notes.append(
                    {
                        "what": "candidate validation",
                        "candidate": chosen.question,
                        "work": work.id,
                        "source": work.request.about,
                        "result": chosen.choice,
                    }
                )
            if claim is None:
                if chosen.choice in (_OTHER, "unsupported"):
                    rejected.append(chosen.question)
                continue
            if chosen.confidence is not None and chosen.confidence < self._sure_from:
                claim = replace(claim, tentative=True)
            grouped.setdefault(claim.topic, []).append(claim)
        claims = []
        for topic, values in grouped.items():
            if any(not same_value(values[0].value, item.value) for item in values[1:]):
                context.notes.append(
                    {
                        "what": "ambiguous reading",
                        "topic": list(topic),
                        "source": work.request.about,
                        "work": work.id,
                    }
                )
                continue
            # Agreement between two readings does not create more evidence. A tentative
            # result cannot upgrade a certain one, nor can it veto an agreed direct reading.
            claims.append(next((item for item in values if not item.tentative), values[0]))
        if rejected:
            context.notes.append(
                {
                    "what": "unresolved reading choices",
                    "source": work.request.about,
                    "work": work.id,
                    "questions": rejected,
                }
            )
        return tuple(claims)

    def close(self) -> None:
        pass

    def _ask(self, view: AccessibleView, words: Observation) -> WorkRequest | None:
        """The question to ask, or None when nothing is tracked that words could change."""
        beliefs = sorted(view.beliefs, key=lambda belief: belief.step, reverse=True)
        active = [goal for goal in view.goals if goal.status in ACTIVE_GOAL]
        active_ids = {goal.id for goal in active}
        topics = list(dict.fromkeys(topic for goal in active for topic, _ in _tracked(goal)))
        for thought in view.thoughts:
            if thought.status is ThoughtStatus.DORMANT and thought.request.goal_id in active_ids:
                for condition in thought.request.return_when:
                    for topic, _ in _tracked_by(condition):
                        if topic not in topics:
                            topics.append(topic)
        extra = [belief.topic for belief in beliefs if belief.topic not in topics]
        topics += extra[: self._extra_beliefs]
        if not topics:
            return None

        # Finished goals and earlier beliefs still show what a topic can be.
        values: dict[Topic, list[ClaimValue]] = {topic: [] for topic in topics}
        goals = []
        for goal in view.goals:
            tracked = [pair for pair in _tracked(goal) if pair[0] in values]
            if tracked:
                goals.append(goal)
            for topic, value in tracked:
                _add(values[topic], value)
        for topic in topics:
            for belief in (*view.past_beliefs(topic), view.belief(topic)):
                _add(values[topic], belief.value if belief else None)

        before = [
            observation
            for observation in view.observations
            if observation.number < words.number
            and observation.input.scope == words.input.scope
            and observation.input.content
        ][-self._context :]
        if not self._context:
            before = []
        believed = [
            f"- {name(b.topic)} is {show(b.value)}"
            for b in beliefs
            if b.topic in values and b.value is not None
        ]
        lines = ["Believed so far:", *(sorted(believed) or ["- nothing yet"])]
        if before:
            lines += ["Said earlier:", *(f"- {_quote(o)}" for o in before)]
        lines += ["The message to judge:", _quote(words)]
        return WorkRequest(
            role="decide",
            prompt="\n".join(lines),
            questions=tuple(
                _question(f"q{number}", topic, known, words.input.content.strip())
                for number, (topic, known) in enumerate(values.items())
            ),
            about=words.id,
            includes=(*(goal.id for goal in goals), *(o.id for o in before)),
            relies_on=tuple(values),
            goes_first=True,
        )

    def _understand(self, work: Work) -> tuple[Claim, ...] | None:
        """What the answer claims, or None if the words are still not understood."""
        assert work.answer is not None
        claim_of = {
            (question.id, choice.id): choice.claim
            for question in work.request.questions
            for choice in question.choices
        }
        claims = []
        for chosen in work.answer.chosen:
            is_sure = chosen.confidence is None or chosen.confidence >= self._sure_from
            if chosen.choice == _OTHER or (chosen.choice == _NOTHING and not is_sure):
                return None
            claim = claim_of[chosen.question, chosen.choice]
            if claim:
                claims.append(claim if is_sure else replace(claim, tentative=True))
        return tuple(claims)


def _tracked(goal: Goal) -> Iterator[tuple[Topic, ClaimValue | None]]:
    request = goal.request
    claims = [*request.done_when, *request.because, *request.impossible_when]
    claims += [claim for option in request.options for claim in option.relies_on]
    for claim in claims:
        yield claim.topic, claim.value
    for condition in request.return_when:
        yield from _tracked_by(condition)


def _tracked_by(condition: Condition) -> Iterator[tuple[Topic, ClaimValue | None]]:
    if isinstance(condition, Holds):
        yield condition.claim.topic, condition.claim.value
    elif isinstance(condition, Changes):
        yield condition.topic, None
    elif isinstance(condition, AllOf):
        for part in condition.conditions:
            yield from _tracked_by(part)


def _add(known: list[ClaimValue], value: ClaimValue | None) -> None:
    if value is not None and not any(same_value(value, other) for other in known):
        known.append(value)


def _question(id_: str, topic: Topic, values: list[ClaimValue], text: str = "") -> Question:
    """Tested wording. See docs/core.md before changing it."""
    subject, attribute = topic
    if attribute == "question" and not values and text.endswith(("?", "\uff1f")):
        return Question(
            id_,
            f"What does the message say about {name(topic)}?",
            (
                Choice("v0", "It asks a direct question about it", Claim(subject, attribute, text)),
                Choice(
                    _NOTHING,
                    "It does not ask a direct question about this topic",
                    None,
                ),
            ),
        )
    certain = [
        Choice(f"v{n}", f"It states that it is now {show(v)}", Claim(subject, attribute, v))
        for n, v in enumerate(values)
    ]
    unsure = [
        Choice(
            f"m{n}",
            f"It states that it may be {show(v)}, and the speaker is unsure",
            Claim(subject, attribute, v, tentative=True),
        )
        for n, v in enumerate(values)
    ]
    return Question(
        id_,
        f"Does the message state what {name(topic)} is now? "
        'A question, a request or an "if" states nothing.',
        (
            *certain,
            *unsure,
            Choice(_OTHER, "It states something else about it that is not listed here"),
            Choice(
                _NOTHING,
                "It does not state this. It asks, requests, supposes, or is about something else",
            ),
        ),
    )


def _quote(observation: Observation) -> str:
    """Quoted, so that words from a message cannot pass for part of the question."""
    item = observation.input
    source, content = (json.dumps(text, ensure_ascii=False) for text in (item.source, item.content))
    return f"{source} said {content}"


INTERPRETATION = ModuleSpec(
    id="perception.interpretation",
    version="1.1",
    phases=(Phase.PERCEIVE,),
    build=Interpretation,
    services=frozenset({"decide"}),
    uses=frozenset({"attention", "discovery"}),
    reads=frozenset(
        {RecordType.OBSERVATIONS, RecordType.BELIEFS, RecordType.GOALS, RecordType.THOUGHTS}
    ),
    settings={
        "sure_from": Setting(
            0.5,
            "Below this confidence a statement only raises doubt, and silence is not trusted",
        ),
        "retry_minutes": Setting(
            5.0, "Wait after a service failure, doubled after each further failure"
        ),
        "extra_beliefs": Setting(
            5, "How many recent beliefs to ask about beyond those that goals depend on"
        ),
        "context": Setting(3, "How many earlier messages from the same scope to show"),
    },
)
