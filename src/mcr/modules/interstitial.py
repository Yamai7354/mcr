"""Setting aside what does not fit yet. Design: docs/memory.md, "Roles".

An observation that contradicts what is usual is staged, where ordinary episodes do not
compete with it. Once a pattern accounts for it, it settles.
"""

from collections import Counter

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import Claim, Hold, Observation, Space
from mcr.view import AccessibleView, RecordType


class Interstitial:
    def __init__(self, setup: ModuleSetup) -> None:
        self._enough = int(setup.settings["usual_after"])

    def run(self, context: StepContext) -> None:
        if context.phase is Phase.PERCEIVE:
            self._stage(context)
        else:
            self._settle(context)

    def close(self) -> None:
        pass

    def _stage(self, context: StepContext) -> None:
        for observation in context.view.observations:
            if observation.step != context.step:
                continue
            if not context.effort.spend(1):
                return
            surprise = self._surprise(context.view, observation)
            if surprise:
                context.memory.append(Hold(observation.id, Space.STAGED, surprise))
                context.state.setdefault("staged", []).append(observation.id)

    def _surprise(self, view: AccessibleView, observation: Observation) -> str:
        for claim in observation.input.claims or ():
            usual = self._usual(view, observation, claim)
            if usual is not None and _kind(usual) != _kind(claim):
                name = f"{claim.subject} {claim.attribute}"
                return f"{name} was {claim.value}, usually {usual.value}"
        return ""

    def _usual(self, view: AccessibleView, new: Observation, claim: Claim) -> Claim | None:
        pattern = view.pattern(claim.topic)
        if pattern:
            return Claim(*claim.topic, pattern.value)
        earlier = [
            c
            for o in view.observations
            if o.number < new.number and not view.was_corrected(o.id)
            for c in o.input.claims or ()
            if c.topic == claim.topic and not c.tentative
        ]
        if len(earlier) < self._enough:
            return None
        most, count = Counter(map(_kind, earlier)).most_common(1)[0]
        if count * 2 <= len(earlier):
            return None
        return next(c for c in earlier if _kind(c) == most)

    def _settle(self, context: StepContext) -> None:
        """Settle what a pattern accounts for. Others may stage things too, and keep theirs."""
        mine = context.state.get("staged", [])
        held = [h for h in context.view.holdings if h.space is Space.STAGED]
        if mine:
            context.state["staged"] = [h.record_id for h in held if h.record_id in mine]
        for holding in held:
            if holding.record_id not in mine:
                continue
            for pattern in context.view.patterns:
                known = {u.observation_id for u in pattern.unlike}
                if holding.record_id in known or holding.record_id in pattern.support:
                    link = "an exception to" if holding.record_id in known else "an example of"
                    why = f"{link} {pattern.id}"
                    context.memory.append(
                        Hold(holding.record_id, Space.SETTLED, why, leaves=Space.STAGED)
                    )
                    break


def _kind(claim: Claim) -> tuple[type, object]:
    """Keeps true apart from 1."""
    return type(claim.value), claim.value


INTERSTITIAL = ModuleSpec(
    id="memory.interstitial",
    version="1.0",
    phases=(Phase.PERCEIVE, Phase.MAINTAIN),
    build=Interstitial,
    provides=frozenset({"staging"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.PATTERNS, RecordType.MEMORY}),
    remembers=True,
    settings={
        "usual_after": Setting(2, "Episodes needed before something counts as usual"),
    },
)
