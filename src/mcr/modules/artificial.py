"""resources.artificial: seeded load schedules that never fabricate experience.

Design: docs/phase-4-contracts.md C2.
"""

import hashlib

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext


class Artificial:
    def __init__(self, setup: ModuleSetup) -> None:
        self._kind = str(setup.settings["kind"])
        self._seed = int(setup.settings["seed"])
        self._peak = int(setup.settings["peak"])
        if self._peak < 0:
            raise ValueError("peak must be nonnegative")
        if self._kind not in {"quiet", "constant", "fluctuating", "cyclical"}:
            raise ValueError('kind must be "quiet", "constant", "fluctuating" or "cyclical"')

    def run(self, context: StepContext) -> None:
        load = self._load(context.step)
        report = {
            "kind": self._kind,
            "seed": self._seed,
            "load": load,
            "unit": "effort",
            "step": context.step,
            "at": context.now.isoformat(),
        }
        context.state["last"] = report
        context.provided["artificial"] = report
        context.notes.append({"what": "artificial load", **report})

    def close(self) -> None:
        pass

    def _load(self, step: int) -> int:
        if self._kind == "quiet":
            return 0
        if self._kind == "constant":
            return self._peak
        digest = hashlib.sha256(f"{self._seed}:{step}".encode()).digest()
        draw = digest[0] / 255
        if self._kind == "fluctuating":
            return round(draw * self._peak)
        # cyclical
        phase = (step + self._seed) % 8
        wave = abs(4 - phase) / 4
        return round(wave * self._peak)


ARTIFICIAL = ModuleSpec(
    id="resources.artificial",
    version="1.0",
    phases=(Phase.PERCEIVE,),
    build=Artificial,
    provides=frozenset({"artificial"}),
    settings={
        "kind": Setting("quiet", 'Load schedule: "quiet", "constant", "fluctuating" or "cyclical"'),
        "seed": Setting(1, "Independent deterministic stream for artificial load"),
        "peak": Setting(4, "Highest artificial effort demand"),
    },
)
