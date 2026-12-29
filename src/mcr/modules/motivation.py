"""thinking.motivation: needs, curiosity and what it has come to like. Design: docs/cognition.md.

Each need gives its own reason and they are never added up. Curiosity follows what is becoming
predictable, so it soon tires of noise. Preferences come only from choices that had outcomes.
"""

from collections.abc import Iterator
from datetime import timedelta
from itertools import pairwise

from mcr.beliefs import same_value
from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.learning import Development
from mcr.records import (
    ACTIVE_GOAL,
    LIVE_THOUGHT,
    BeliefStatus,
    Changes,
    ClaimValue,
    Lesson,
    Stop,
    StopCause,
    Thought,
    ThoughtForm,
    ThoughtRequest,
    ThoughtStatus,
    Topic,
    Weight,
)
from mcr.thoughts import is_waiting
from mcr.view import AccessibleView, RecordType

_INTEREST = "interest"
_LOOKS_BACK = 8
"""How many observations of a topic curiosity compares, half against half."""
_TIRED_AFTER = 4


class Motivation:
    def __init__(self, setup: ModuleSetup) -> None:
        self._restless_after = timedelta(hours=float(setup.settings["restless_after_hours"]))
        self._curious_from = float(setup.settings["curious_from"])

    def run(self, context: StepContext) -> None:
        if context.phase is Phase.APPRAISE:
            self._weigh(context)
        else:
            self._remember_choices(context)
            self._learn_from_outcomes(context)
            self._wonder(context)

    def close(self) -> None:
        pass

    def _weigh(self, context: StepContext) -> None:
        for thought in context.view.thoughts:
            if not is_waiting(thought):
                continue
            if not context.effort.spend(1):
                return
            context.weights.extend(self._needs(context, thought))
            topic = wondered_about(thought)
            if topic:
                gain = progress(context.view, topic)
                if gain <= 0:
                    why = "nothing more is becoming clear"
                    context.thoughts.append(Stop(thought.id, StopCause.ACCEPTED, why))
                    continue
                why = f"{_name(topic)} is becoming predictable"
                context.weights.append(Weight(thought.id, "curiosity", gain, why))
            liked = context.learned.get(f"{_INTEREST}/{_subject(context.view, thought)}")
            if liked and round(liked.value, 3) > 0:
                why = "thinking about this has paid off before"
                context.weights.append(Weight(thought.id, "preference", liked.value, why))

    def _needs(self, context: StepContext, thought: Thought) -> Iterator[Weight]:
        """What each need says about this thought, with the object that sustains the need."""
        for goal in context.view.goals:
            if goal.id == thought.request.goal_id and goal.status in ACTIVE_GOAL:
                amount = min(1.0, (context.now - goal.opened_at) / self._restless_after)
                if amount:
                    yield Weight(thought.id, "need/finish", amount, f"{goal.id} is still open")
        asks = thought.request.asks
        belief = context.view.belief(asks) if asks else None
        if belief and belief.status is BeliefStatus.IN_QUESTION:
            why = f"{_name(belief.topic)} is in question"
            yield Weight(thought.id, "need/understand", 0.6, why)
        if thought.false_matches:
            amount = min(1.0, thought.false_matches / _TIRED_AFTER)
            why = f"it led nowhere {thought.false_matches} times"
            yield Weight(thought.id, "need/rest", -amount, why)

    def _wonder(self, context: StepContext) -> None:
        """Turn doubt, or something that is getting clearer, into a question of its own."""
        for belief in context.view.beliefs:
            # Reflection may have changed one in the last step, after this module had its turn.
            if belief.step < context.step - 1:
                continue
            if not context.effort.spend(1):
                return
            if belief.status is BeliefStatus.IN_QUESTION:
                says = f"Which is right about {_name(belief.topic)}?"
                context.thoughts.append(
                    ThoughtRequest(ThoughtForm.QUESTION, (belief.because,), says, asks=belief.topic)
                )
            elif progress(context.view, belief.topic) >= self._curious_from:
                says = f"What makes {_name(belief.topic)} what it is?"
                context.thoughts.append(
                    ThoughtRequest(
                        ThoughtForm.QUESTION,
                        (belief.because,),
                        says,
                        return_when=(Changes(belief.topic),),
                    )
                )

    def _remember_choices(self, context: StepContext) -> None:
        """A choice is attending to one thing while something else had to wait."""
        choices: dict[str, list[str]] = context.state.setdefault("choices", {})
        given_up = [
            t.id
            for t in context.view.thoughts
            if t.status is ThoughtStatus.CANDIDATE and not _is_brand_new(context, t)
        ]
        for thought in context.view.thoughts:
            was_attended = thought.step == context.step and thought.effort
            if given_up and was_attended and thought.stopped is not StopCause.NO_BUDGET:
                choices[thought.id] = given_up

    def _learn_from_outcomes(self, context: StepContext) -> None:
        choices: dict[str, list[str]] = context.state["choices"]
        beliefs = {belief.id: belief for belief in context.view.beliefs}
        for thought in context.view.thoughts:
            subject = _subject(context.view, thought)
            if thought.id not in choices or not subject:
                continue
            answer = beliefs.get(thought.because)
            if thought.stopped is StopCause.ANSWERED and answer:
                if answer.status is not BeliefStatus.HELD:
                    continue  # the answer is in doubt, and the question is about to reopen
                [episode] = answer.support[-1]
                lesson = Lesson(f"{_INTEREST}/{subject}", 1.0, episode, (answer.topic,))
            elif thought.stopped is StopCause.DISPLACED:
                lesson = Lesson(f"{_INTEREST}/{subject}", 0.0, thought.cue)
            elif thought.status in LIVE_THOUGHT:
                continue
            else:
                del choices[thought.id]
                continue
            if not context.view.was_corrected(lesson.episode):
                context.lessons.append(lesson)
            context.notes.append(
                {
                    "what": "outcome of a choice",
                    "thought": thought.id,
                    "given_up": choices.pop(thought.id),
                    "toward": lesson.toward,
                }
            )


def _is_brand_new(context: StepContext, thought: Thought) -> bool:
    """Formed by a module after attention was given out, so it never took part."""
    from_input = thought.formed_by == context.instance_id
    return thought.revision == 1 and thought.step == context.step and not from_input


def progress(view: AccessibleView, topic: Topic) -> float:
    """How much better the last value now predicts the next one than it used to.

    What never changes and what always changes both give nothing.
    """
    values = _values(view, topic)[-_LOOKS_BACK:]
    if len(values) < _LOOKS_BACK:
        return 0.0
    misses = [not same_value(a, b) for a, b in pairwise(values)]
    half = len(misses) // 2
    earlier, later = misses[:half], misses[-half:]
    return max(0.0, sum(earlier) / half - sum(later) / half)


def _values(view: AccessibleView, topic: Topic) -> list[ClaimValue]:
    return [
        claim.value
        for observation in view.observations
        if not view.was_corrected(observation.id)
        for claim in observation.input.claims or ()
        if claim.topic == topic and not claim.tentative
    ]


def wondered_about(thought: Thought) -> Topic | None:
    """For a question this module asked out of curiosity, what it is curious about."""
    if thought.formed_by != MOTIVATION.id or thought.request.asks:
        return None
    return next(c.topic for c in thought.return_when if isinstance(c, Changes))


def _subject(view: AccessibleView, thought: Thought) -> str:
    if thought.request.asks:
        return thought.request.asks.subject
    origin = view.observation(thought.origin)
    return next((c.subject for c in (origin.input.claims if origin else None) or ()), "")


def _name(topic: Topic) -> str:
    return f"{topic.subject} {topic.attribute}"


MOTIVATION = ModuleSpec(
    id="thinking.motivation",
    version="1.0",
    phases=(Phase.APPRAISE, Phase.MAINTAIN),
    build=Motivation,
    reads=frozenset(
        {RecordType.THOUGHTS, RecordType.GOALS, RecordType.BELIEFS, RecordType.OBSERVATIONS}
    ),
    develops={_INTEREST: Development(rate=0.3, half_life=timedelta(days=60))},
    settings={
        "restless_after_hours": Setting(48.0, "How long until an open goal nags at full strength"),
        "curious_from": Setting(0.3, "How much clearer something must be getting to wonder at it"),
    },
)
