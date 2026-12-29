"""Goal-specific motive charge and outcome associations from actual host receipts."""

from mcr.beliefs import same_value
from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.data import to_line
from mcr.records import ACTIVE_GOAL, BeliefStatus, GoalStatus, ProposalStatus, Weight
from mcr.thoughts import is_waiting
from mcr.view import RecordType


class Motives:
    def __init__(self, setup: ModuleSetup) -> None:
        self._keep = float(setup.settings["persist"])
        if not 0 <= self._keep <= 1:
            raise ValueError("persist must be between zero and one")

    def run(self, context: StepContext) -> None:
        held = context.state.setdefault("motives", {})
        associations = context.state.setdefault("associations", {})
        outcomes = context.state.setdefault("outcomes", {})
        for proposal in context.view.proposals:
            if proposal.id in outcomes or not proposal.narrator:
                continue
            if proposal.status not in {
                ProposalStatus.DONE,
                ProposalStatus.FAILED,
                ProposalStatus.REJECTED,
            }:
                continue
            if not context.effort.spend(1):
                break
            key = to_line([proposal.goal_id, proposal.effect])
            learning = associations.setdefault(key, {"wins": 0, "losses": 0, "rejections": 0})
            name = {
                ProposalStatus.DONE: "wins",
                ProposalStatus.FAILED: "losses",
                ProposalStatus.REJECTED: "rejections",
            }[proposal.status]
            learning[name] += 1
            outcomes[proposal.id] = {
                "status": proposal.status.value,
                "goal": proposal.goal_id,
                "effect": key,
            }
            context.notes.append(
                {
                    "what": "motive outcome",
                    "proposal": proposal.id,
                    "goal": proposal.goal_id,
                    "outcome": proposal.status.value,
                }
            )
        for goal in context.view.goals:
            if not context.effort.spend(1):
                break
            motive = held.setdefault(
                goal.id, {"id": goal.id, "aim": goal.request.aim, "charge": 1.0, "available": True}
            )

            def satisfied(claim):
                belief = context.view.belief(claim.topic)
                return bool(
                    belief
                    and belief.status is BeliefStatus.HELD
                    and same_value(belief.value, claim.value)
                )

            available = goal.status in ACTIVE_GOAL and (
                not goal.request.options
                or any(
                    all(satisfied(c) for c in option.relies_on) for option in goal.request.options
                )
            )
            done = goal.request.done_when
            progress = sum(satisfied(c) for c in done) / len(done) if done else 0.0
            if goal.status in {GoalStatus.MET, GoalStatus.WITHDRAWN, GoalStatus.LAPSED}:
                charge = 0.0
            elif not available:
                charge = max(self._keep, float(motive["charge"]) * 0.8)
            else:
                charge = max(self._keep, 1.0 - progress)
            motive.update(
                available=available, charge=charge, progress=progress, occurrence=goal.occurrence
            )
        for thought in context.view.thoughts:
            if not is_waiting(thought):
                continue
            motive = held.get(thought.request.goal_id)
            if not motive or not context.effort.spend(1):
                continue
            amount = motive["charge"] if motive["available"] else min(self._keep, motive["charge"])
            if amount:
                context.weights.append(
                    Weight(thought.id, "motive/goal", amount, "unresolved goal-specific motive")
                )
            if thought.request.suggests:
                key = to_line([thought.request.goal_id, thought.request.suggests.effect])
                learned = associations.get(key)
                if learned:
                    wins, losses = learned["wins"], learned["losses"]
                    value = (wins - losses) / (wins + losses + 1)
                    if value:
                        context.weights.append(
                            Weight(
                                thought.id,
                                "motive/outcome",
                                value,
                                "outcomes of this goal and exact effect",
                            )
                        )
        context.provided["motives"] = held
        context.notes.append({"what": "motives", "count": len(held)})

    def close(self) -> None:
        pass


MOTIVES = ModuleSpec(
    id="thinking.motives",
    version="1.1",
    state_version=2,
    phases=(Phase.APPRAISE,),
    build=Motives,
    provides=frozenset({"motives"}),
    reads=frozenset(
        {RecordType.GOALS, RecordType.BELIEFS, RecordType.PROPOSALS, RecordType.THOUGHTS}
    ),
    settings={"persist": Setting(0.4, "Charge retained when an outcome becomes unavailable")},
)
