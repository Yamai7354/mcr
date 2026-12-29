"""A small test host. Its modules are real modules that note what happens to them."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime

from mcr import (
    Catalog,
    Claim,
    Development,
    Input,
    Instance,
    ModuleSetup,
    ModuleSpec,
    Outcome,
    Phase,
    Receipt,
    RecordType,
    Setting,
    StepContext,
    parse_profile,
    resolve,
)


@dataclass
class Host:
    """Offers a catalog of noting modules and starts instances from profile text."""

    specs: Iterable[ModuleSpec] = ()
    events: list[tuple[str, str, str]] = field(default_factory=list)
    """(instance, module, what happened)"""
    setups: dict[tuple[str, str], ModuleSetup] = field(default_factory=dict)

    def module(
        self,
        module_id: str,
        *phases: Phase,
        provides: Iterable[str] = (),
        requires: Iterable[str] = (),
        uses: Iterable[str] = (),
        uses_previous: Iterable[str] = (),
        reads: Iterable[RecordType] = (),
        state_version: int = 1,
        services: Iterable[str] = (),
        remembers: bool = False,
        develops: dict[str, Development] | None = None,
        settings: dict[str, Setting] | None = None,
        on_run: Callable[[StepContext], None] = lambda context: None,
        on_build: Callable[[], None] = lambda: None,
    ) -> ModuleSpec:
        def build(setup: ModuleSetup) -> NotingModule:
            on_build()
            self.setups[setup.instance_id, module_id] = setup
            return NotingModule(self, setup.instance_id, module_id, on_run)

        spec = ModuleSpec(
            id=module_id,
            version="1.0",
            phases=phases or (Phase.THINK,),
            build=build,
            provides=frozenset(provides),
            requires=frozenset(requires),
            uses=frozenset(uses),
            uses_previous=frozenset(uses_previous),
            reads=frozenset(reads),
            remembers=remembers,
            develops=develops or {},
            state_version=state_version,
            services=frozenset(services),
            settings=settings or {},
        )
        self.specs = (*self.specs, spec)
        return spec

    def resolve(self, profile: str):
        return resolve(parse_profile(profile), Catalog(self.specs))

    def start(self, profile: str) -> Instance:
        return Instance(self.resolve(profile))


@dataclass
class NotingModule:
    host: Host
    instance_id: str
    module_id: str
    on_run: Callable[[StepContext], None]

    def __post_init__(self) -> None:
        self._note("built")

    def run(self, context: StepContext) -> None:
        self._note(f"ran {context.phase.name.lower()} {context.step}")
        self.on_run(context)

    def close(self) -> None:
        self._note("closed")

    def _note(self, event: str) -> None:
        self.host.events.append((self.instance_id, self.module_id, event))


def at(time: str, day: int = 7) -> datetime:
    return datetime.fromisoformat(f"2027-01-{day:02}T{time}:00+00:00")


def told(source: str, source_id: str, time: str, *claims: Claim, to: str = "ana", **more) -> Input:
    """An input from someone, captured at the given time."""
    fields = {"scope": "workshop", "captured_at": at(time), "claims": claims or None, **more}
    return Input(actor=to, source=source, source_id=source_id, **fields)


def profile(
    *on: str, instance_id: str = "ana", extra: str = "", development: str = "", instance=()
) -> str:
    lines = ["[instance]", f'id = "{instance_id}"']
    if development:
        lines.append(f'development = "{development}"')
    lines += instance
    lines += ["[modules]", *(f'"{module_id}" = "on"' for module_id in on), extra]
    return "\n".join(lines)


class FakeExecutor:
    """Carries out claimed work and may lose the receipt. It remembers what it really did."""

    def __init__(self, instance: Instance) -> None:
        self.instance = instance
        self.done: list[str] = []

    def carry_out(self, time: str, proposal_id: str, lose_receipt: bool = False, **claim):
        claim = {"executor": "shop-bot", "authorized_by": "operator", **claim}
        result = self.instance.claim(at(time), proposal_id, **claim)
        if not result.granted:
            return result, ()
        self.done.append(proposal_id)
        receipt = Receipt(proposal_id, Outcome.DONE, reported_by="shop-bot")
        return result, () if lose_receipt else (receipt,)


def service(role: str, location: str = "local", **more: object) -> str:
    """A [services] table. The address leads nowhere unless one is given."""
    table = {"location": location, "driver": "openai-compatible", **more}
    if "model_env" not in table:
        table.setdefault("model", "test")
    if "endpoint_env" not in table:
        table.setdefault("endpoint", "http://127.0.0.1:9/v1")
    lines = [f"{name} = {json.dumps(value)}" for name, value in table.items()]
    return "\n".join([f"[services.{role}]", *lines])
