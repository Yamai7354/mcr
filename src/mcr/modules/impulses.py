"""Bounded cue-driven influences. No impulse has epistemic or mutation authority."""

import re

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import Weight
from mcr.thoughts import is_waiting
from mcr.view import RecordType

_STOP = {
    "the",
    "a",
    "an",
    "at",
    "to",
    "is",
    "of",
    "and",
    "in",
    "please",
    "look",
    "see",
    "say",
    "tell",
    "not",
    "avoid",
    "do",
    "it",
    "that",
    "this",
}


def focus(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - _STOP


def bias(impulses, kind: str, record_id: str, tokens: set[str]) -> float:
    """Competing influences stay bounded; shared words are only a cue, not a fact."""
    matched = [
        float(i["amplitude"])
        for i in impulses
        if i["kind"] == kind and (i["cue"] == record_id or tokens & set(i.get("focus", [])))
    ]
    return max(-1.0, min(1.0, max([0.0, *matched]) + min([0.0, *matched])))


class Impulses:
    def __init__(self, setup: ModuleSetup) -> None:
        self._decay = float(setup.settings["decay"])
        self._maximum = int(setup.settings["maximum"])
        if not 0 <= self._decay < 1 or self._maximum < 1:
            raise ValueError("invalid impulse bounds")

    def run(self, context: StepContext) -> None:
        active: list[dict] = context.state.setdefault("active", [])
        for impulse in active:
            impulse["amplitude"] = round(float(impulse["amplitude"]) * self._decay, 3)
        active[:] = [
            i
            for i in active
            if abs(i["amplitude"]) >= 0.05
            and context.view.observation(i["cue"]) is not None
            and not context.view.was_corrected(i["cue"])
        ]
        for observation in context.view.observations:
            if observation.step != context.step or context.view.was_corrected(observation.id):
                continue
            if context.view.sensory_mark(observation.id) in {"pending", "unattended", "displaced"}:
                continue
            if context.view.attention_mark(observation.id) == "unattended":
                continue
            if not context.effort.spend(1):
                break
            text = observation.input.content
            words = set(re.findall(r"\w+", text.casefold()))
            kind = (
                "expression"
                if words & {"say", "tell"}
                else ("perceptual" if words & {"look", "see"} else "associative")
            )
            sign = -1 if words & {"not", "avoid"} else 1
            number = context.state.get("next_id", 1)
            context.state["next_id"] = number + 1
            item = {
                "id": f"i{number}",
                "cue": observation.id,
                "kind": kind,
                "amplitude": 0.6 * sign,
                "step": context.step,
                "focus": sorted(
                    focus(text) | {c.subject.casefold() for c in observation.input.claims or ()}
                ),
            }
            active.append(item)
            context.notes.append({"what": "impulse", **item, "authority": "none"})
        active.sort(key=lambda i: (-abs(i["amplitude"]), -i["step"], i["id"]))
        del active[self._maximum :]
        for thought in context.view.thoughts:
            if not is_waiting(thought) or not thought.request.suggests:
                continue
            if not context.effort.spend(1):
                break
            tokens = focus(thought.request.says + " " + thought.request.suggests.effect.content)
            amount = bias(active, "expression", thought.id, tokens)
            # A cue may also explicitly name the observation the thought is about.
            direct = [i for i in active if i["cue"] in thought.request.about]
            if not amount:
                amount = bias(direct, "expression", direct[0]["cue"], tokens) if direct else 0.0
            if amount:
                context.weights.append(
                    Weight(
                        thought.id,
                        "impulse/expression",
                        amount,
                        "a related selected cue influences expression",
                    )
                )
        context.provided["impulses"] = tuple(active)

    def close(self) -> None:
        pass


IMPULSES = ModuleSpec(
    id="thinking.impulses",
    version="1.1",
    state_version=2,
    phases=(Phase.APPRAISE,),
    build=Impulses,
    provides=frozenset({"impulses"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.THOUGHTS}),
    settings={
        "decay": Setting(0.5, "Fraction of signed amplitude left each step"),
        "maximum": Setting(24, "Maximum simultaneous impulse records"),
    },
)
