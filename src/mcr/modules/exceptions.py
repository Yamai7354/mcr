"""memory.exceptions: keep a scoped, time-bound exception apart from the usual pattern.

Design: docs/phase-4-contracts.md C1. An exception is not a new general rule.
"""

from datetime import datetime, timedelta

from mcr.beliefs import same_value
from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.view import RecordType


class Exceptions:
    def __init__(self, setup: ModuleSetup) -> None:
        self._hours = float(setup.settings["hours"])
        if self._hours <= 0:
            raise ValueError("hours must be positive")

    def run(self, context: StepContext) -> None:
        held: dict[str, dict] = context.state.setdefault("held", {})
        usual: dict[str, dict] = context.state.setdefault("usual", {})
        for observation in context.view.observations:
            if observation.step != context.step:
                continue
            status = context.view.sensory_mark(observation.id)
            if status in {"pending", "unattended", "displaced"}:
                continue
            for claim in observation.input.claims or ():
                if claim.tentative or context.view.was_corrected(observation.id):
                    continue
                key = f"{claim.subject}|{claim.attribute}"
                known = usual.get(key)
                if known is None:
                    usual[key] = {
                        "subject": claim.subject,
                        "attribute": claim.attribute,
                        "value": claim.value,
                        "scope": observation.input.scope,
                        "source": observation.id,
                    }
                    continue
                if same_value(known["value"], claim.value):
                    continue
                number = int(context.state.get("next_id", 1))
                context.state["next_id"] = number + 1
                item = {
                    "id": f"x{number}",
                    "subject": claim.subject,
                    "attribute": claim.attribute,
                    "usual": known["value"],
                    "instead": claim.value,
                    "scope": observation.input.scope,
                    "until": (observation.about + timedelta(hours=self._hours)).isoformat(),
                    "source": observation.id,
                    "status": "held",
                    "hours": self._hours,
                }
                held[item["id"]] = item
                context.notes.append(
                    {
                        "what": "exception",
                        "id": item["id"],
                        "because": "this scope differed from the usual value",
                        "source": observation.id,
                    }
                )
        for item in held.values():
            if item.get("status") != "held":
                continue
            source = context.view.observation(item["source"])
            if item.get("until") and datetime.fromisoformat(item["until"]) <= context.now:
                item["status"] = "expired"
                context.notes.append({"what": "exception expired", "id": item["id"]})
                continue
            if source and context.view.was_corrected(source.id):
                item["status"] = "retracted"
                continue
            if any(
                claim.subject == item["subject"]
                and claim.attribute == item["attribute"]
                and not claim.tentative
                and same_value(claim.value, item["usual"])
                for observation in context.view.observations
                if observation.step == context.step
                and observation.input.scope == item["scope"]
                and context.view.sensory_mark(observation.id)
                not in {"pending", "unattended", "displaced"}
                and not context.view.was_corrected(observation.id)
                for claim in observation.input.claims or ()
            ):
                item["status"] = "reversed"
                context.notes.append(
                    {
                        "what": "exception reversed",
                        "id": item["id"],
                        "because": "the usual value returned",
                    }
                )
        context.provided["exceptions"] = tuple(held.values())

    def close(self) -> None:
        pass


EXCEPTIONS = ModuleSpec(
    id="memory.exceptions",
    version="1.1",
    phases=(Phase.PERCEIVE,),
    build=Exceptions,
    provides=frozenset({"exceptions"}),
    uses=frozenset({"attention"}),
    reads=frozenset({RecordType.OBSERVATIONS}),
    settings={"hours": Setting(24.0, "How long an exception lasts when no end is given")},
)
