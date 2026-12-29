"""resources.pressure: environmental, cognitive and computational load as separate signals.

No pressure signal is evidence or authority. Design: docs/phase-4-contracts.md C2.
"""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import ACTIVE_GOAL, LIVE_THOUGHT
from mcr.view import RecordType


class Pressure:
    def __init__(self, setup: ModuleSetup) -> None:
        self._reserve = int(setup.settings["reserve"])
        if self._reserve < 0:
            raise ValueError("reserve must be nonnegative")

    def run(self, context: StepContext) -> None:
        fresh = [o for o in context.view.observations if o.step == context.step]
        novel = [
            o
            for o in fresh
            if not context.view.attention_mark(o.id) or context.view.sensory_mark(o.id) == "pending"
        ]
        unresolved = [
            thought for thought in context.view.thoughts if thought.status in LIVE_THOUGHT
        ]
        goals = [goal for goal in context.view.goals if goal.status in ACTIVE_GOAL]
        artificial = context.given.get("artificial")
        load = 0
        if isinstance(artificial, dict):
            load = int(artificial.get("load", 0))
        # Artificial demand competes for actual effort, not just a displayed score.
        # Preserve a maintenance slice for the core to release at MAINTAIN.
        reserve = min(self._reserve, context.effort.left)
        charged = min(max(0, load), context.effort.left - reserve)
        if not context.effort.spend(charged):
            raise RuntimeError("pressure exceeded available effort")
        context.effort.limit -= reserve
        environmental = {
            "value": len(fresh),
            "unit": "arrivals",
            "novelty": len(novel),
            "source": "host input",
            "at": context.now.isoformat(),
        }
        cognitive = {
            "value": len(unresolved) + len(goals),
            "unit": "unresolved items",
            "charge": len(unresolved),
            "goals": len(goals),
            "source": "thoughts and goals",
            "at": context.now.isoformat(),
        }
        computational = {
            "value": context.effort.used,
            "unit": "effort",
            "left": context.effort.left,
            "backlog": len(
                [
                    o
                    for o in context.view.observations
                    if context.view.sensory_mark(o.id) == "pending"
                ]
            ),
            "reserved": reserve,
            "charged": charged,
            "unserved": max(0, load - charged),
            "artificial": load,
            "source": "scheduler",
            "at": context.now.isoformat(),
        }
        report = {
            "environmental": environmental,
            "cognitive": cognitive,
            "computational": computational,
        }
        context.state["last"] = report
        context.provided["pressure"] = report
        context.notes.append({"what": "pressure", **report})

    def close(self) -> None:
        pass


PRESSURE = ModuleSpec(
    id="resources.pressure",
    version="1.1",
    phases=(Phase.PERCEIVE,),
    build=Pressure,
    provides=frozenset({"pressure"}),
    uses=frozenset({"artificial", "sleep"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.THOUGHTS, RecordType.GOALS}),
    settings={"reserve": Setting(2, "Effort kept for correction and maintenance")},
)
