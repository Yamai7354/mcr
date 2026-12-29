"""Finding what is usual, and judging what is on its way out. Design: docs/memory.md.

Everything here works by rules. An exception is never let go while its pattern is in mind.
"""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import (
    Claim,
    ClaimValue,
    Generalize,
    Hold,
    LetGo,
    Observation,
    Space,
    Topic,
)
from mcr.view import AccessibleView, RecordType


class Consolidation:
    def __init__(self, setup: ModuleSetup) -> None:
        self._enough = int(setup.settings["pattern_after"])

    def run(self, context: StepContext) -> None:
        episodes = _episodes(context.view)
        waiting = context.state.setdefault("topics", [])
        for observation in episodes:
            if observation.number > context.state.get("up_to", 0):
                for claim in observation.input.claims or ():
                    if list(claim.topic) not in waiting:
                        waiting.append(list(claim.topic))
        if episodes:
            newest = max(o.number for o in episodes)
            context.state["up_to"] = max(newest, context.state.get("up_to", 0))
        while waiting and context.effort.spend(1):
            self._find_pattern(context, Topic(*waiting.pop(0)), episodes)
        self._judge_backlog(context, {Topic(*topic) for topic in waiting})

    def close(self) -> None:
        pass

    def _find_pattern(
        self, context: StepContext, topic: Topic, episodes: list[Observation]
    ) -> None:
        said = [(o, c) for o in episodes for c in o.input.claims or () if c.topic == topic]
        said = [(o, c) for o, c in said if not c.tentative]
        said.sort(key=lambda pair: (pair[0].about, pair[0].number))
        known = context.view.pattern(topic)
        if known:
            counted = {*known.support, *(u.observation_id for u in known.unlike)}
            new = [(o, c) for o, c in said if o.id not in counted]
            if not new:
                return
            latest = said[-self._enough :]
            if len({o.about for o, _ in latest}) == self._enough and all(
                _same(c, latest[0][1].value) and not _same(c, known.value) for _, c in latest
            ):
                self._ask(context, topic, latest[0][1].value, latest, "it changed for good")
            else:
                self._ask(context, topic, known.value, new, "more episodes")
            return
        moments: dict[tuple[type, ClaimValue], set] = {}
        for o, c in said:
            moments.setdefault((type(c.value), c.value), set()).add(o.about)
        if not moments:
            return
        most = max(moments, key=lambda value: len(moments[value]))
        others = set().union(*(m for value, m in moments.items() if value != most))
        if len(moments[most]) >= self._enough and len(moments[most]) > len(others):
            self._ask(context, topic, most[1], said, "the same each time")

    def _ask(
        self,
        context: StepContext,
        topic: Topic,
        value: ClaimValue,
        said: list[tuple[Observation, Claim]],
        reason: str,
    ) -> None:
        context.memory.append(Generalize(topic, value, tuple(o.id for o, _ in said), reason))

    def _judge_backlog(self, context: StepContext, unsettled: set[Topic]) -> None:
        """Settle what left unjudged. What is only now joining a pattern waits a step."""
        joining = {id_ for r in context.memory if isinstance(r, Generalize) for id_ in r.episodes}
        for record_id in context.view.backlog:
            observation = context.view.deferred(record_id)
            topics = {c.topic for c in observation.input.claims or ()} if observation else set()
            if topics & unsettled or record_id in joining:
                continue
            if not context.effort.spend(1):
                return
            context.memory.append(_judge(context.view, record_id, observation))


def _judge(view: AccessibleView, record_id: str, observation: Observation | None) -> Hold | LetGo:
    if observation is None:
        return LetGo(record_id, "faded, and a goal that names it would bring it back")
    for pattern in view.patterns:
        if any(unlike.observation_id == record_id for unlike in pattern.unlike):
            return Hold(record_id, Space.SETTLED, f"an exception to {pattern.id}")
    for claim in observation.input.claims or ():
        found = view.pattern(claim.topic)
        if found and record_id in found.support:
            return LetGo(record_id, "one of many like it", carrier=found.id)
    for claim in observation.input.claims or ():
        belief = view.belief(claim.topic)
        if belief and any(record_id in group for group in belief.support):
            return LetGo(record_id, "what it said is known", carrier=belief.id)
    return LetGo(record_id, "no pattern or current belief rests on it")


def _episodes(view: AccessibleView) -> list[Observation]:
    """Everything that can still be compared, including what is waiting to be judged."""
    waiting = [view.deferred(id_) for id_ in view.backlog]
    found = {o.id: o for o in (*view.observations, *waiting) if o is not None}
    return [
        o for o in sorted(found.values(), key=lambda o: o.number) if not view.was_corrected(o.id)
    ]


def _same(claim: Claim, value: ClaimValue) -> bool:
    return type(claim.value) is type(value) and claim.value == value


CONSOLIDATION = ModuleSpec(
    id="memory.consolidation",
    version="1.0",
    phases=(Phase.MAINTAIN,),
    build=Consolidation,
    reads=frozenset(
        {
            RecordType.OBSERVATIONS,
            RecordType.BELIEFS,
            RecordType.PATTERNS,
            RecordType.MEMORY,
        }
    ),
    remembers=True,
    settings={
        "pattern_after": Setting(3, "Episodes at different times needed to form a pattern"),
    },
)
