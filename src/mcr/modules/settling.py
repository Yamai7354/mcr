"""Park stalled considerations without claiming they were resolved."""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import ACTIVE_GOAL, Stop, StopCause, ThoughtStatus
from mcr.view import RecordType


class Settling:
    def __init__(self, setup: ModuleSetup) -> None:
        self._idle = int(setup.settings["idle_steps"])
        if self._idle < 1:
            raise ValueError("idle_steps must be positive")

    def run(self, context: StepContext) -> None:
        ledger = context.state.setdefault("thoughts", {})
        active_goals = {g.id for g in context.view.goals if g.status in ACTIVE_GOAL}
        for thought in context.view.thoughts:
            if not context.effort.spend(1):
                break
            old = ledger.get(thought.id, {})
            signature = [thought.status.value, thought.effort, thought.returns, thought.because]
            changed = old.get("signature") != signature
            since = (
                context.step if changed or context.view.has_news else old.get("since", context.step)
            )
            reason = thought.stopped.value if thought.stopped else thought.why
            status = thought.status.value
            # Only park a waiting candidate with a way back, not an active service request,
            # a goal-critical thought, or an already resolved/settled consideration.
            if (
                thought.status is ThoughtStatus.CANDIDATE
                and thought.return_when
                and thought.request.goal_id not in active_goals
                and context.step - since >= self._idle
            ):
                reason = "no progress across idle opportunities"
                context.thoughts.append(Stop(thought.id, StopCause.INTERRUPTED, reason))
                status = "parking requested"
            if thought.returns > old.get("returns", thought.returns):
                context.notes.append(
                    {
                        "what": "reopened",
                        "thought": thought.id,
                        "because": thought.came_back_by,
                        "cue": thought.cue,
                    }
                )
            ledger[thought.id] = {
                "status": status,
                "reason": reason,
                "since": since,
                "signature": signature,
                "returns": thought.returns,
            }
            context.notes.append(
                {"what": "settling", "thought": thought.id, "status": status, "reason": reason}
            )
        context.provided["settling"] = ledger

    def close(self) -> None:
        pass


SETTLING = ModuleSpec(
    id="thinking.settling",
    version="1.1",
    state_version=2,
    phases=(Phase.MAINTAIN,),
    build=Settling,
    provides=frozenset({"settling"}),
    reads=frozenset({RecordType.THOUGHTS, RecordType.OBSERVATIONS, RecordType.GOALS}),
    settings={"idle_steps": Setting(3, "Unchanged idle opportunities before parking a candidate")},
)
