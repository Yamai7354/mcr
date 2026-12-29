"""Turning a profile into an exact list of what will run, before anything is built."""

import hashlib
import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass, fields
from graphlib import TopologicalSorter
from importlib.metadata import version
from types import MappingProxyType
from typing import Any, Literal

from mcr.contracts import Catalog, ModuleSpec, SettingValue
from mcr.errors import Problem, ProfileError
from mcr.learning import OnCorrection
from mcr.memory import MemorySettings
from mcr.profile import DEFAULT_BUDGET, Development, Profile, Service


@dataclass(frozen=True)
class ResolvedSetting:
    value: SettingValue
    source: Literal["default", "profile"]


@dataclass(frozen=True)
class ResolvedModule:
    spec: ModuleSpec
    settings: Mapping[str, ResolvedSetting]
    capabilities: Mapping[str, str | None]
    """Each capability it asks for, and the module providing it. None if optional and absent."""


@dataclass(frozen=True)
class ResolvedProfile:
    instance_id: str
    development: Development
    development_source: Literal["default", "profile"]
    reach: int
    reach_source: Literal["default", "profile"]
    on_correction: OnCorrection
    on_correction_source: Literal["default", "profile"]
    perception: str
    perception_source: Literal["default", "profile"]
    memory: MemorySettings
    memory_from_profile: frozenset[str]
    budget: Mapping[str, ResolvedSetting]
    cloud: frozenset[str]
    services: Mapping[str, Service]
    modules: tuple[ResolvedModule, ...]
    """Modules that are on, each after the modules it depends on."""
    off: tuple[str, ...]

    def is_learning(self, module: ResolvedModule) -> bool:
        return module.spec.learns and self.development == "live"

    @property
    def remembers(self) -> bool:
        """Whether any memory module is on. Without one, nothing fades and nothing is full."""
        return any(module.spec.remembers for module in self.modules)

    def record(self) -> dict[str, Any]:
        """Everything that determines what runs, as plain data, with a hash of the whole."""
        data: dict[str, Any] = {
            "instance": self.instance_id,
            "versions": {"mcr": version("mcr"), "python": platform.python_version()},
            "development": {"value": self.development, "source": self.development_source},
            "reach": {"value": self.reach, "source": self.reach_source},
            "on_correction": {"value": self.on_correction, "source": self.on_correction_source},
            "perception": {"value": self.perception, "source": self.perception_source},
            "memory": {
                "on": self.remembers,
                **{
                    f.name: {
                        "value": getattr(self.memory, f.name),
                        "source": "profile" if f.name in self.memory_from_profile else "default",
                    }
                    for f in fields(MemorySettings)
                },
            },
            "budget": {
                name: {"value": limit.value, "source": limit.source}
                for name, limit in sorted(self.budget.items())
            },
            "cloud": sorted(self.cloud),
            "services": {role: vars(service) for role, service in sorted(self.services.items())},
            "modules": [
                {
                    "id": module.spec.id,
                    "version": module.spec.version,
                    "state_version": module.spec.state_version,
                    "phases": [phase.name.lower() for phase in sorted(set(module.spec.phases))],
                    "reads": sorted(module.spec.reads),
                    "services": sorted(module.spec.services),
                    "learning": self.is_learning(module) if module.spec.learns else None,
                    "capabilities": dict(sorted(module.capabilities.items())),
                    "settings": {
                        name: {"value": setting.value, "source": setting.source}
                        for name, setting in sorted(module.settings.items())
                    },
                }
                for module in self.modules
            ],
            "off": list(self.off),
        }
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        data["hash"] = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
        return data


def resolve(profile: Profile, catalog: Catalog) -> ResolvedProfile:
    """Check a profile against a catalog. Raises ProfileError listing every problem found.

    Nothing is ever turned on implicitly, even when only one module could fill a gap.
    """
    problems: list[Problem] = []
    enabled: dict[str, ModuleSpec] = {}
    for module_id, is_on in profile.modules.items():
        spec = catalog.get(module_id)
        if spec is None:
            problems.append(Problem(f'modules."{module_id}"', "no such module is available"))
        elif is_on:
            enabled[module_id] = spec

    settings = _resolve_settings(profile, catalog, problems)
    providers = _find_providers(enabled, problems)
    _check_requirements(enabled, providers, catalog, problems)
    problems += [
        Problem(f'modules."{spec.id}"', f'needs a "{role}" service. Add [services.{role}]')
        for spec in enabled.values()
        for role in sorted(spec.services - profile.services.keys())
    ]
    needs = _dependencies(enabled, providers)
    problems += [_describe_cycle(cycle, needs) for cycle in _find_cycles(needs)]
    if problems:
        raise ProfileError(profile.source, problems)

    modules = tuple(
        ResolvedModule(
            spec=enabled[module_id],
            settings=MappingProxyType(settings[module_id]),
            capabilities=MappingProxyType(
                {name: providers.get(name) for name in _asked_for(enabled[module_id])}
            ),
        )
        for module_id in _dependency_order(needs)
    )
    return ResolvedProfile(
        instance_id=profile.instance_id,
        development=profile.development,
        development_source="default" if profile.development_is_default else "profile",
        reach=profile.reach,
        reach_source="default" if profile.reach_is_default else "profile",
        on_correction=profile.on_correction,
        on_correction_source="default" if profile.on_correction_is_default else "profile",
        perception=profile.perception,
        perception_source="default" if profile.perception_is_default else "profile",
        memory=MemorySettings(**profile.memory),
        memory_from_profile=frozenset(profile.memory),
        budget=MappingProxyType(
            {
                name: ResolvedSetting(profile.budget.get(name, default), source)
                for name, default in DEFAULT_BUDGET.items()
                for source in ("profile" if name in profile.budget else "default",)
            }
        ),
        cloud=profile.cloud,
        services=MappingProxyType(dict(profile.services)),
        modules=modules,
        off=tuple(spec.id for spec in catalog if spec.id not in enabled),
    )


Dependencies = dict[str, dict[str, str]]
"""For each module: the modules it needs in the same step, and how it asked for them."""


def _asked_for(spec: ModuleSpec) -> list[str]:
    return sorted(spec.requires | spec.uses | spec.uses_previous)


def _resolve_settings(
    profile: Profile, catalog: Catalog, problems: list[Problem]
) -> dict[str, dict[str, ResolvedSetting]]:
    resolved = {
        spec.id: {
            name: ResolvedSetting(setting.default, "default")
            for name, setting in spec.settings.items()
        }
        for spec in catalog
    }
    for module_id, values in profile.settings.items():
        spec = catalog.get(module_id)
        if spec is None:
            problems.append(Problem(f'settings."{module_id}"', "no such module is available"))
            continue
        for name, value in values.items():
            path = f'settings."{module_id}".{name}'
            if name not in spec.settings:
                problems.append(Problem(path, "no such setting"))
                continue
            try:
                converted = spec.settings[name].convert(value)
            except TypeError as error:
                problems.append(Problem(path, str(error)))
                continue
            resolved[module_id][name] = ResolvedSetting(converted, "profile")
    return resolved


def _find_providers(enabled: Mapping[str, ModuleSpec], problems: list[Problem]) -> dict[str, str]:
    found: dict[str, list[str]] = {}
    for module_id, spec in sorted(enabled.items()):
        for capability in spec.provides:
            found.setdefault(capability, []).append(module_id)
    for capability, module_ids in sorted(found.items()):
        if len(module_ids) > 1:
            names = ", ".join(module_ids)
            problems.append(
                Problem("modules", f'"{capability}" is provided by {names}. Turn on only one')
            )
    return {capability: module_ids[0] for capability, module_ids in found.items()}


def _check_requirements(
    enabled: Mapping[str, ModuleSpec],
    providers: Mapping[str, str],
    catalog: Catalog,
    problems: list[Problem],
) -> None:
    for module_id, spec in sorted(enabled.items()):
        for capability in sorted(spec.requires - providers.keys()):
            available = ", ".join(provider.id for provider in catalog.providers(capability))
            problems.append(
                Problem(
                    f'modules."{module_id}"',
                    f'requires "{capability}", and nothing turned on provides it. '
                    f"Available providers: {available or 'none'}",
                )
            )


def _dependencies(enabled: Mapping[str, ModuleSpec], providers: Mapping[str, str]) -> Dependencies:
    needs: Dependencies = {}
    for module_id, spec in sorted(enabled.items()):
        needs[module_id] = {}
        for verb, capabilities in (("uses", spec.uses), ("requires", spec.requires)):
            for capability in sorted(capabilities & providers.keys()):
                needs[module_id][providers[capability]] = f'{verb} "{capability}"'
    return needs


def _find_cycles(needs: Dependencies) -> list[list[str]]:
    """Depth-first search. Each cycle is a list of modules where each needs the next."""
    cycles: list[list[str]] = []
    path: list[str] = []
    finished: set[str] = set()

    def visit(module_id: str) -> None:
        if module_id in path:
            cycles.append(path[path.index(module_id) :])
            return
        if module_id in finished:
            return
        path.append(module_id)
        for needed in needs[module_id]:
            visit(needed)
        path.pop()
        finished.add(module_id)

    for module_id in needs:
        visit(module_id)
    return cycles


def _describe_cycle(cycle: list[str], needs: Dependencies) -> Problem:
    steps = [
        f"{module_id} {needs[module_id][needed]} from {needed}"
        for module_id, needed in zip(cycle, cycle[1:] + cycle[:1], strict=True)
    ]
    return Problem(
        "modules",
        "dependency cycle: "
        + "; ".join(steps)
        + '. One of them could declare the other under "uses_previous" to read last step\'s value',
    )


def _dependency_order(needs: Dependencies) -> list[str]:
    """Dependencies first, then by ID, so the order never depends on the profile's layout."""
    sorter = TopologicalSorter(needs)
    sorter.prepare()
    order: list[str] = []
    while sorter.is_active():
        ready = sorted(sorter.get_ready())
        order += ready
        sorter.done(*ready)
    return order
