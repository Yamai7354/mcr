"""What a module must declare, and what it is given.

Design: docs/modules.md. Fields described there that nothing can enforce yet
(change requests, random streams) are added by the ticket
that enforces them.
"""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Any, Protocol

from mcr.learning import Development, Quantity
from mcr.records import (
    Develop,
    Lesson,
    MemoryRequest,
    Reading,
    Recall,
    Reconstruct,
    Stop,
    TakeUp,
    ThoughtRequest,
    Want,
    Weight,
    Work,
    WorkRequest,
)
from mcr.view import AccessibleView, RecordType

SettingValue = bool | int | float | str

_MODULE_ID = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*")


class Phase(IntEnum):
    """Phases of a step that modules can join. Numbers follow docs/time.md."""

    PERCEIVE = 4
    RECALL = 5
    APPRAISE = 6
    SELECT = 7
    THINK = 8
    MAINTAIN = 11


@dataclass(frozen=True)
class Setting:
    """A typed module setting. Every setting has a default."""

    default: SettingValue
    description: str

    def convert(self, value: object) -> SettingValue:
        """Return the value in the setting's type, or raise TypeError."""
        expected = type(self.default)
        if type(value) is expected:
            return value
        if expected is float and type(value) is int:
            return float(value)
        raise TypeError(f"expected {expected.__name__}, got {type(value).__name__}")


@dataclass(frozen=True)
class ModuleSetup:
    """Everything a module receives when it is built."""

    instance_id: str
    settings: Mapping[str, SettingValue]
    learning: bool
    """False when the module does not learn, or when the profile freezes development."""
    enabled_modules: frozenset[str] = frozenset()
    """Enabled module IDs, for explicit optional handoffs."""


class Effort:
    """What a step may still spend, counted in operations so that replay is exact."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    @property
    def left(self) -> int:
        return self.limit - self.used

    def spend(self, operations: int) -> bool:
        """Pay before working. False means it cannot be afforded, and nothing was taken."""
        if operations < 0:
            raise ValueError("Effort cannot be given back.")
        if operations > self.left:
            return False
        self.used += operations
        return True


@dataclass(frozen=True)
class StepContext:
    """What a module receives each time it runs."""

    instance_id: str
    step: int
    phase: Phase
    now: datetime
    view: AccessibleView
    effort: "Effort"
    state: dict[str, Any]
    """What this module remembers, as plain JSON data. Change it freely. It is saved when the
    step commits and forgotten if the step fails, so keep nothing in the module object."""
    questions: list[WorkRequest]
    """Append here to ask an inference service something. The answer comes in a later step."""
    work: tuple[Work, ...]
    """The latest revision of everything this module has asked, with any answers."""
    readings: list[Reading]
    """Append here to say what unread words mean. Beliefs are revised as soon as this returns."""
    memory: list[MemoryRequest]
    """Append here to hold a record, let one go or form a pattern. Carried out in order."""
    learned: Mapping[str, Quantity]
    """What this module has learned, by quantity name."""
    lessons: list[Lesson]
    """Append here to learn from an episode. Has no effect while development is frozen."""
    recalled: list[Recall]
    """Append here, in the recall phase only, to suggest what the decision should see."""
    given: Mapping[str, Any]
    """Declared capabilities from this step or the last committed step (`uses_previous`)."""
    provided: dict[str, Any]
    """Fill in capabilities for this step; declared delayed feedback is saved as JSON."""
    notes: list[dict[str, Any]]
    """Append plain JSON data here to leave an explanation in the trace. Nothing reads it back."""
    thoughts: list[ThoughtRequest | Develop | TakeUp | Stop]
    """Append here to form a thought, take one further, take one up again, or stop."""
    accounts: list[Reconstruct]
    """Append here, in the recall phase only, to piece together an episode that has faded."""
    weights: list[Weight]
    """Append here, in the appraise phase only, to say why a thought deserves attention or not."""
    wants: list[Want]
    """Append here, in the maintain phase only, to ask for time to think. It replaces what this
    module asked for before."""


class Module(Protocol):
    """One running cognitive mechanism. It must not start threads, timers or other work."""

    def run(self, context: StepContext) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class ModuleSpec:
    """A module's declaration. Building the module happens only if a profile turns it on."""

    id: str
    version: str
    phases: tuple[Phase, ...]
    build: Callable[[ModuleSetup], Module]
    provides: frozenset[str] = frozenset()
    requires: frozenset[str] = frozenset()
    uses: frozenset[str] = frozenset()
    """Capabilities it benefits from but can run without."""
    uses_previous: frozenset[str] = frozenset()
    """Capabilities read from the previous step. These may form loops."""
    services: frozenset[str] = frozenset()
    """The roles of the inference services it asks. A profile must configure each of them."""
    reads: frozenset[RecordType] = frozenset()
    remembers: bool = False
    """Whether it asks for changes to memory. Any such module turns fading and capacity on."""
    develops: Mapping[str, Development] = field(default_factory=dict)
    """The quantities it learns, and how each may change."""
    state_version: int = 1
    """Raise it when the shape of context.state changes. Older state is then refused."""
    settings: Mapping[str, Setting] = field(default_factory=dict)

    @property
    def learns(self) -> bool:
        return bool(self.develops)

    def __post_init__(self) -> None:
        if not _MODULE_ID.fullmatch(self.id):
            raise ValueError(f'Module ID "{self.id}" must look like "area.name".')
        if not self.phases:
            raise ValueError(f"Module {self.id} declares no phase.")


class Catalog:
    """The modules a host makes available. Being listed here does not turn a module on."""

    def __init__(self, specs: Iterable[ModuleSpec] = ()) -> None:
        self._specs: dict[str, ModuleSpec] = {}
        for spec in specs:
            if spec.id in self._specs:
                raise ValueError(f"Module {spec.id} is in the catalog twice.")
            self._specs[spec.id] = spec

    def __iter__(self) -> Iterator[ModuleSpec]:
        return iter(sorted(self._specs.values(), key=lambda spec: spec.id))

    def get(self, module_id: str) -> ModuleSpec | None:
        return self._specs.get(module_id)

    def providers(self, capability: str) -> list[ModuleSpec]:
        return [spec for spec in self if capability in spec.provides]
