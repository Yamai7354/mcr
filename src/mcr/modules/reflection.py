"""thinking.reflection: looking for an assumption that several expectations shared.

When things that had been settled turn out differently, with nothing on record connecting them,
it asks whether one unstated assumption was behind them, and what else rests on it. Those
beliefs, and no others, are then in question. Design: docs/cognition.md, theory T4.
"""

from datetime import datetime, timedelta
from itertools import pairwise
from typing import NamedTuple

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.modules.asking import may_ask_again, name, show, written_object
from mcr.records import (
    Belief,
    BeliefChange,
    BeliefStatus,
    ThoughtForm,
    ThoughtRequest,
    Topic,
    Work,
    WorkRequest,
    WorkStatus,
)
from mcr.view import AccessibleView, RecordType

_ASKS = """\
Is there one specific fact about these people, places or things that nobody stated, that would
have made all of the failed expectations reasonable, and that is probably no longer so? A
general remark, such as that routines are kept, does not count.
If there is, which of the other beliefs would also be doubtful without that fact? Name only
those that depend on it directly. Most of them usually have nothing to do with it.
Answer with one JSON object and nothing else:
{"assumption": "one short sentence", "rests_on_it": ["b2"]}
If there is no such assumption: {"assumption": "", "rests_on_it": []}"""


class _Surprise(NamedTuple):
    before: Belief
    now: Belief


class Reflection:
    def __init__(self, setup: ModuleSetup) -> None:
        self._enough = max(2, int(setup.settings["enough"]))
        self._settled = timedelta(days=float(setup.settings["settled_days"]))
        self._window = timedelta(days=float(setup.settings["window_days"]))
        self._shows = int(setup.settings["shows"])
        self._most = int(setup.settings["most"])
        self._only_when_quiet = bool(setup.settings["only_when_quiet"])
        self._first_retry = timedelta(minutes=float(setup.settings["retry_minutes"]))

    def run(self, context: StepContext) -> None:
        self._use_answers(context)
        surprises = self._surprises(context)
        if len(surprises) < self._enough or not context.effort.spend(1):
            return
        key = sorted(f"{s.now.id}/{s.now.value}" for s in surprises)
        looked_at = context.state.setdefault("looked_at", [])
        if any(set(key) <= set(earlier["key"]) for earlier in looked_at if earlier["done"]):
            return
        others = self._others(context.view, surprises)
        if not others:
            return
        # Whoever plans idle time can see that there is something to reflect on.
        context.provided["reflection"] = tuple(s.now.id for s in surprises)
        if self._only_when_quiet and context.view.has_news:
            return
        asked = next((e for e in looked_at if e["key"] == key), None)
        ids = asked["prompts"] if asked else []
        earlier_work = [w for w in context.work if w.request.prompt in ids]
        if not may_ask_again(earlier_work, context.now, self._first_retry):
            if earlier_work[-1].status is not WorkStatus.FAILED:
                del context.provided["reflection"]
            return
        del context.provided["reflection"]
        request = _ask(surprises, others)
        context.questions.append(request)
        if asked is None:
            looked_at.append(asked := {"key": key, "prompts": [], "about": [], "done": False})
        asked["prompts"] = [request.prompt]
        asked["about"] = [s.now.because for s in surprises]
        asked["topics"] = [list(b.topic) for b in others]
        del looked_at[:-20]

    def close(self) -> None:
        pass

    def _use_answers(self, context: StepContext) -> None:
        for asked in context.state.get("looked_at", []):
            if asked["done"]:
                continue
            answered = [
                w
                for w in context.work
                if w.request.prompt in asked["prompts"] and w.status is WorkStatus.ANSWERED
            ]
            if not answered or not context.effort.spend(1):
                continue
            asked["done"] = True
            topics = [Topic(*topic) for topic in asked["topics"]]
            premise, doubted, why_not = self._understand(answered[-1], topics)
            context.notes.append(
                {
                    "what": "reflected",
                    "work": answered[-1].id,
                    "premise": premise,
                    "reopens": [list(topic) for topic in doubted],
                    "nothing_because": why_not,
                }
            )
            if doubted:
                context.thoughts.append(
                    ThoughtRequest(
                        ThoughtForm.STATEMENT,
                        about=tuple(dict.fromkeys(asked["about"])),
                        says=premise,
                        imagined=True,
                        doubts=tuple(doubted),
                    )
                )

    def _understand(self, work: Work, topics: list[Topic]) -> tuple[str, list[Topic], str]:
        found = written_object(work) or {}
        premise, named = found.get("assumption"), found.get("rests_on_it")
        if not isinstance(premise, str) or not isinstance(named, list):
            return "", [], "the answer was unusable"
        if not premise.strip():
            return "", [], "no shared assumption was found"
        by_id = {f"b{n}": topic for n, topic in enumerate(topics, 1)}
        if any(id_ not in by_id for id_ in map(str, named)):
            return premise, [], "it named something that was not shown"
        doubted = [by_id[id_] for id_ in dict.fromkeys(map(str, named))]
        if not doubted:
            return premise, [], "nothing else rests on it"
        if len(doubted) > self._most:
            return premise, [], f"it would put more than {self._most} beliefs in question"
        return premise, doubted, ""

    def _surprises(self, context: StepContext) -> list[_Surprise]:
        """Settled beliefs that lately turned out differently, with no link on record."""
        found = []
        for belief in context.view.beliefs:
            if belief.status is not BeliefStatus.HELD:
                continue
            history = [*context.view.past_beliefs(belief.topic), belief]
            changes = [
                (before, now)
                for before, now in pairwise(history)
                if now.change in (BeliefChange.UPDATED, BeliefChange.CORRECTED)
                and before.value is not None
                and now.value is not None
            ]
            if len(changes) != 1:
                continue  # What keeps changing was never an expectation.
            before, now = changes[0]
            since = _when(context.view, before)
            until = _when(context.view, now)
            if since is None or until is None:
                continue
            if until - since >= self._settled and context.now - until <= self._window:
                found.append(_Surprise(before, now))
        unconnected: list[_Surprise] = []
        for surprise in found:
            if not any(_is_linked(surprise, other) for other in unconnected):
                unconnected.append(surprise)
        return unconnected

    def _others(self, view: AccessibleView, surprises: list[_Surprise]) -> list[Belief]:
        """What else is held, the longest settled first. They have the most to lose."""
        changed = {s.now.id for s in surprises}
        held = [
            b
            for b in view.beliefs
            if b.status is BeliefStatus.HELD and b.value is not None and b.id not in changed
        ]
        return held[: self._shows]


def _when(view: AccessibleView, belief: Belief) -> datetime | None:
    """Since when the value has been believed: the earliest record that supports it."""
    seen = [view.observation(id_) for group in belief.support for id_ in group]
    return min((o.about for o in seen if o), default=None)


def _is_linked(first: _Surprise, second: _Surprise) -> bool:
    """Whether ordinary revision already explains that both changed."""

    def behind(surprise: _Surprise) -> set[str]:
        groups = (*surprise.before.support, *surprise.now.support)
        return {surprise.now.because, *(id_ for group in groups for id_ in group)}

    return bool(behind(first) & behind(second))


def _ask(surprises: list[_Surprise], others: list[Belief]) -> WorkRequest:
    lines = ["Expectations that failed lately:"]
    lines += [
        f"- {name(s.now.topic)} was expected to be {show(s.before.value)}, "
        f"and turned out to be {show(s.now.value)}"
        for s in surprises
    ]
    lines += ["Other things still believed:"]
    lines += [f"- b{n}: {name(b.topic)} is {show(b.value)}" for n, b in enumerate(others, 1)]
    return WorkRequest(
        role="generate",
        prompt="\n".join([*lines, "", _ASKS]),
        relies_on=tuple(b.topic for b in (*(s.now for s in surprises), *others)),
    )


REFLECTION = ModuleSpec(
    id="thinking.reflection",
    version="1.0",
    phases=(Phase.MAINTAIN,),
    build=Reflection,
    provides=frozenset({"reflection"}),
    services=frozenset({"generate"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.BELIEFS}),
    settings={
        "enough": Setting(2, "Unconnected surprises needed before it looks for a shared cause"),
        "settled_days": Setting(2.0, "How long something must have been so to be expected"),
        "window_days": Setting(14.0, "How long a surprise counts as recent"),
        "shows": Setting(20, "How many other beliefs it considers at once"),
        "most": Setting(5, "More beliefs than this are never put in question at once"),
        "only_when_quiet": Setting(False, "Reflect only in steps where nothing new came in"),
        "retry_minutes": Setting(
            5.0, "Wait after a service failure, doubled after each further failure"
        ),
    },
)
