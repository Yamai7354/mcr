"""Bringing records to mind from cues, and letting that spread. Design: docs/memory.md, "Recall".

A cue is something new, an open goal, or a memory the mind wandered to. Exact matches come
first, and an exception always comes along with the pattern it belongs to.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.memory import topics_of
from mcr.records import BeliefStatus, GoalStatus, Observation, Pattern, Recall, Topic
from mcr.view import AccessibleView, RecordType

_SAME_TOPIC = 0.8
_SAME_SUBJECT = 0.5
_PATTERN = 0.9
_EXCEPTION_AGAIN = 1.0
"""An exception whose special circumstances are all so again."""
_EXCEPTION = 0.4
_PARTICIPANT = 0.3
_RECENT = 0.1
_KEEP_CUE = 3
"""How many steps something new stays a cue while its comparison is still being worked out."""


@dataclass(frozen=True)
class _Cue:
    id: str
    topics: frozenset[Topic]
    text: str
    is_new: bool

    def names(self, subject: str) -> bool:
        return any(t.subject == subject for t in self.topics) or (
            bool(subject) and subject.casefold() in self.text
        )


class Cued:
    def __init__(self, setup: ModuleSetup) -> None:
        pass

    def run(self, context: StepContext) -> None:
        view = context.view
        waiting = context.state.setdefault("waiting", {})
        for cue in _cues(context, waiting):
            if not context.effort.spend(1):
                return
            for found in (
                *_patterns(view, cue),
                *_beliefs(view, cue),
                *_episodes(view, cue),
                *self._similar(context, cue),
            ):
                strength = 1.0 if found.problem else view.strength(found.record_id)
                if found.record_id != cue.id or found.problem:
                    context.recalled.append(
                        Recall(
                            found.record_id,
                            found.activation * strength,
                            found.route,
                            cue.id,
                            problem=found.problem,
                        )
                    )

    def close(self) -> None:
        pass

    def _similar(self, context: StepContext, cue: _Cue) -> Iterator[Recall]:
        similarity = context.given.get("similarity")
        if similarity is None:
            return
        waiting = context.state["waiting"]
        if not similarity.knows(cue.id):
            if cue.is_new:
                waiting.setdefault(cue.id, context.step)
                yield Recall(cue.id, 0.0, "similar", cue.id, problem="not compared yet")
            return
        waiting.pop(cue.id, None)
        for observation in context.view.observations:
            alike = similarity.between(cue.id, observation.id)
            if alike is None:
                yield Recall(observation.id, 0.0, "similar", cue.id, problem="not compared yet")
            elif alike >= similarity.alike_from:
                above = (alike - similarity.alike_from) / (1 - similarity.alike_from)
                yield Recall(observation.id, _RECENT + above * (1 - _RECENT), "similar", cue.id)


def _cues(context: StepContext, waiting: dict[str, int]) -> Iterator[_Cue]:
    for id_ in [id_ for id_, since in waiting.items() if context.step - since > _KEEP_CUE]:
        del waiting[id_]
    wandered_to = {r.record_id for r in context.view.suggested if r.route == "wander"}
    for observation in context.view.observations:
        is_new = observation.step == context.step or observation.id in waiting
        if is_new or observation.id in wandered_to:
            topics = frozenset(c.topic for c in observation.input.claims or ())
            yield _Cue(observation.id, topics, observation.input.content.casefold(), is_new)
    for goal in context.view.goals:
        if goal.status is GoalStatus.OPEN:
            topics = frozenset(claim.topic for claim in topics_of(goal))
            yield _Cue(goal.id, topics, goal.request.aim.casefold(), False)


def _patterns(view: AccessibleView, cue: _Cue) -> Iterator[Recall]:
    for pattern in view.patterns:
        if pattern.topic not in cue.topics and not cue.names(pattern.topic.subject):
            continue
        yield Recall(pattern.id, _PATTERN, "usual", cue.id)
        for unlike in pattern.unlike:
            if view.observation(unlike.observation_id) is None:
                continue
            again = bool(unlike.when) and all(
                (belief := view.belief(c.topic)) is not None
                and belief.status is BeliefStatus.HELD
                and (type(belief.value), belief.value) == (type(c.value), c.value)
                for c in unlike.when
            )
            activation = _EXCEPTION_AGAIN if again else _EXCEPTION
            yield Recall(unlike.observation_id, activation, "exception", cue.id)


def _beliefs(view: AccessibleView, cue: _Cue) -> Iterator[Recall]:
    for belief in view.beliefs:
        if belief.topic in cue.topics:
            yield Recall(belief.id, _SAME_TOPIC, "named", cue.id)
        elif cue.names(belief.topic.subject):
            yield Recall(belief.id, _SAME_SUBJECT, "named", cue.id)


def _episodes(view: AccessibleView, cue: _Cue) -> Iterator[Recall]:
    latest = {o.id for o in view.observations[-3:]}
    for observation in view.observations:
        claims = observation.input.claims or ()
        if any(claim.topic in cue.topics for claim in claims):
            yield Recall(observation.id, _SAME_TOPIC / 2, "named", cue.id)
        elif any(cue.names(claim.subject) for claim in claims):
            yield Recall(observation.id, _SAME_SUBJECT / 2, "named", cue.id)
        if observation.input.source.casefold() in cue.text.split():
            yield Recall(observation.id, _PARTICIPANT, "participant", cue.id)
        if observation.id in latest:
            yield Recall(observation.id, _RECENT, "recent", cue.id)


class Links:
    """Explicit connections between records, with nothing guessed."""

    def __init__(self, setup: ModuleSetup) -> None:
        pass

    def run(self, context: StepContext) -> None:
        view = context.view
        pairs: dict[str, set[str]] = {}

        def join(first: str, others: Iterable[str]) -> None:
            """What can no longer be brought to mind neither passes activation nor dilutes it."""
            for second in filter(view.can_recall, others):
                pairs.setdefault(first, set()).add(second)
                pairs.setdefault(second, set()).add(first)

        by_topic: dict[Topic, str] = {}
        for belief in view.beliefs:
            by_topic[belief.topic] = belief.id
            join(belief.id, (id_ for group in belief.support for id_ in group))
            join(belief.id, belief.against)
        for pattern in view.patterns:
            join(pattern.id, _members(pattern))
            if pattern.topic in by_topic:
                join(pattern.id, [by_topic[pattern.topic]])
        for goal in view.goals:
            named = {claim.topic for claim in topics_of(goal)}
            join(goal.id, (by_topic[topic] for topic in sorted(named & by_topic.keys())))
        _join_sources(view.observations, join)
        for observation in view.observations:
            told = view.as_told(observation.id)
            if told:
                join(observation.id, [told.episode])
        context.provided["links"] = {id_: tuple(sorted(o)) for id_, o in pairs.items()}

    def close(self) -> None:
        pass


def _members(pattern: Pattern) -> Iterable[str]:
    return (*pattern.support, *(unlike.observation_id for unlike in pattern.unlike))


def _join_sources(observations: tuple[Observation, ...], join) -> None:
    by_ref = {o.input.ref: o.id for o in observations}
    for observation in observations:
        refs = (*observation.input.undoes, *observation.input.interprets)
        join(observation.id, (by_ref[ref] for ref in refs if ref in by_ref))


class Spreading:
    """Passes activation along links. Each hop halves it and divides it among the links."""

    def __init__(self, setup: ModuleSetup) -> None:
        self._hops = int(setup.settings["hops"])
        self._passes_on = float(setup.settings["passes_on"])
        self._origins = int(setup.settings["origins"])
        if not 0 <= self._passes_on < 1:
            raise ValueError("passes_on must be from 0 to below 1, or activation would grow")

    def run(self, context: StepContext) -> None:
        links = context.given["links"]
        view = context.view
        start: dict[str, float] = {}
        for recall in view.suggested:
            start[recall.record_id] = max(start.get(recall.record_id, 0.0), recall.activation)
        strongest = sorted(start, key=lambda i: (-start[i], i))[: self._origins]
        for origin in strongest:
            here = {origin: start[origin]}
            for _ in range(self._hops):
                if not context.effort.spend(1):
                    return
                further: dict[str, float] = {}
                for id_ in sorted(here):
                    neighbors = links.get(id_, ())
                    for neighbor in neighbors:
                        share = here[id_] * self._passes_on / len(neighbors)
                        further[neighbor] = further.get(neighbor, 0.0) + share
                for id_, activation in sorted(further.items()):
                    if id_ != origin and view.can_recall(id_):
                        context.recalled.append(Recall(id_, activation, "spread", origin))
                here = further

    def close(self) -> None:
        pass


_READS = frozenset(
    {
        RecordType.OBSERVATIONS,
        RecordType.BELIEFS,
        RecordType.PATTERNS,
        RecordType.GOALS,
        RecordType.MEMORY,
        RecordType.RECALL,
    }
)

CUED = ModuleSpec(
    id="recall.cued",
    version="1.0",
    phases=(Phase.RECALL,),
    build=Cued,
    provides=frozenset({"recall"}),
    uses=frozenset({"similarity", "wander"}),
    reads=_READS,
)

LINKS = ModuleSpec(
    id="relations.links",
    version="1.0",
    phases=(Phase.RECALL,),
    build=Links,
    provides=frozenset({"links"}),
    reads=_READS | {RecordType.ACCOUNTS},
)

SPREADING = ModuleSpec(
    id="recall.spreading",
    version="1.0",
    phases=(Phase.RECALL,),
    build=Spreading,
    requires=frozenset({"recall", "links"}),
    uses=frozenset({"wander"}),
    reads=_READS,
    settings={
        "hops": Setting(2, "How many links activation may cross"),
        "origins": Setting(12, "How many of the strongest records activation spreads from"),
        "passes_on": Setting(0.5, "The share of activation passed on at each hop, below 1"),
    },
)
