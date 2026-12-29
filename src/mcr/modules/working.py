"""Keeping what current goals need directly at hand. Design: docs/memory.md, "Roles"."""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, StepContext
from mcr.memory import topics_of
from mcr.records import GoalStatus, Hold, Space
from mcr.view import RecordType


class Working:
    def __init__(self, setup: ModuleSetup) -> None:
        pass

    def run(self, context: StepContext) -> None:
        view = context.view
        wanted: dict[str, str] = {}
        goals = [goal for goal in view.goals if goal.status is GoalStatus.OPEN]
        for goal in sorted(goals, key=lambda g: (-g.request.importance, g.number)):
            wanted.setdefault(goal.id, "an open goal")
            for claim in topics_of(goal):
                belief = view.belief(claim.topic)
                if belief:
                    wanted.setdefault(belief.id, f"needed for {goal.id}")
        capacity = view.capacity(Space.WORKING)
        if sleep := context.given.get("sleep"):
            capacity = int(capacity * sleep["working_fraction"])
        chosen = dict(list(wanted.items())[:capacity])
        for holding in view.holdings:
            if holding.space is Space.WORKING and holding.record_id not in chosen:
                context.memory.append(
                    Hold(
                        holding.record_id,
                        Space.SETTLED,
                        "no longer needed",
                        leaves=Space.WORKING,
                    )
                )
        context.memory.extend(Hold(id_, Space.WORKING, why) for id_, why in chosen.items())

    def close(self) -> None:
        pass


WORKING = ModuleSpec(
    id="memory.working",
    version="1.0",
    phases=(Phase.SELECT,),
    build=Working,
    reads=frozenset({RecordType.GOALS, RecordType.BELIEFS, RecordType.MEMORY}),
    remembers=True,
    uses=frozenset({"sleep"}),
)
