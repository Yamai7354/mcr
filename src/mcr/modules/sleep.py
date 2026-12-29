"""Optional sleep-like resource redistribution; no fabricated dreams or evidence."""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import ProposalStatus, WorkStatus
from mcr.view import RecordType


class Sleep:
    def __init__(self, setup: ModuleSetup) -> None:
        self._after = int(setup.settings["after_idle"])
        self._share = float(setup.settings["maintenance_share"])
        self._working = float(setup.settings["working_fraction"])
        if self._after < 1 or not 0 <= self._share <= 1 or not 0 <= self._working <= 1:
            raise ValueError("invalid sleep resource settings")

    def run(self, context: StepContext) -> None:
        idle = int(context.state.get("idle", 0))
        was_asleep = bool(context.state.get("asleep"))
        # Committed host receipts and completed service answers are real interruptions,
        # as are external observations. Internal readings and reminders do not wake it.
        interrupted = (
            context.view.has_news
            or any(
                w.step == context.step
                and w.status in {WorkStatus.ANSWERED, WorkStatus.FAILED, WorkStatus.STALE}
                for w in context.view.work
            )
            or any(
                p.step == context.step
                and p.status
                in {ProposalStatus.DONE, ProposalStatus.FAILED, ProposalStatus.REJECTED}
                for p in context.view.proposals
            )
        )
        idle = 0 if interrupted else idle + 1
        asleep = not interrupted and idle >= self._after
        rebound = was_asleep and interrupted
        reserved = int(context.effort.left * self._share) if asleep else 0
        context.effort.limit -= reserved
        result = {
            "asleep": asleep,
            "idle": idle,
            "rebound": rebound,
            "reserved": reserved,
            "working_fraction": self._working if asleep else 1.0,
        }
        context.state.update(result)
        context.provided["sleep"] = result
        if rebound:
            context.notes.append(
                {"what": "woke", "because": "external evidence or a work outcome interrupted rest"}
            )
        elif asleep:
            context.notes.append(
                {
                    "what": "sleep-like",
                    "because": "idle opportunities",
                    "reserved_effort": reserved,
                    "working_fraction": self._working,
                }
            )

    def close(self) -> None:
        pass


SLEEP = ModuleSpec(
    id="resources.sleep",
    version="1.1",
    state_version=2,
    phases=(Phase.PERCEIVE,),
    build=Sleep,
    provides=frozenset({"sleep"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.WORK, RecordType.PROPOSALS}),
    settings={
        "after_idle": Setting(2, "Idle opportunities before sleep-like regime"),
        "maintenance_share": Setting(0.6, "Fraction of available effort reserved for maintenance"),
        "working_fraction": Setting(
            0.5, "Fraction of normal thought and working-memory places during rest"
        ),
    },
)
