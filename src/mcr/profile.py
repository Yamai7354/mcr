"""Reading a profile: the TOML file that describes one instance."""

import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import urlsplit

from mcr.errors import Problem, ProfileError
from mcr.learning import OnCorrection
from mcr.memory import Commitments, Layout, MemorySettings

Development = Literal["live", "frozen"]
Perception = Literal["legacy", "sensory"]
Location = Literal["local", "cloud"]

DRIVERS = {
    "decide": ("systemone", "openai-compatible"),
    "generate": ("openai-compatible",),
    "embed": ("openai-compatible",),
}
"""The kinds of inference service, and the ways MCR can talk to each."""

DEFAULT_REACH = 200
DEFAULT_BUDGET = {"effort": 100, "inference_calls": 0}
"""Limits for one step. Without inference calls, model work waits."""

_TABLES = {"instance", "budget", "permissions", "services", "modules", "settings", "memory"}
_INSTANCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class Service:
    """An inference service as the user configured it. Secrets are named here, never stored."""

    role: str
    location: Location
    """Declared, never guessed. A local port can forward to a cloud service."""
    driver: str
    model: str = ""
    model_env: str = ""
    """The environment variable that names the model, if it is not given directly."""
    endpoint: str = ""
    endpoint_env: str = ""
    """The environment variable that holds the endpoint, if it is not given directly."""
    key_env: str = ""
    timeout_seconds: int = 30
    slots: int = 1
    """How many requests may run at once."""
    max_input_characters: int = 12_000
    max_output_tokens: int = 4_000
    reasoning_effort: str = ""
    """How long a model may think before it answers, such as "low". Sent only if given."""


@dataclass(frozen=True)
class Profile:
    """What the user asked for, checked for shape but not yet against a catalog."""

    source: str
    instance_id: str
    development: Development = "live"
    development_is_default: bool = True
    reach: int = DEFAULT_REACH
    """How many recent observations the instance can reach when no memory module decides."""
    reach_is_default: bool = True
    on_correction: OnCorrection = "persist"
    on_correction_is_default: bool = True
    perception: Perception = "legacy"
    """legacy commits on arrival. sensory waits for attention before belief or durable hold."""
    perception_is_default: bool = True
    memory: Mapping[str, Any] = field(default_factory=dict)
    """Only what the profile sets. See MemorySettings."""
    budget: Mapping[str, int] = field(default_factory=dict)
    """Only what the profile sets. See DEFAULT_BUDGET."""
    cloud: frozenset[str] = frozenset()
    """The roles this instance may send to cloud services."""
    services: Mapping[str, Service] = field(default_factory=dict)
    modules: Mapping[str, bool] = field(default_factory=dict)
    settings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def load_profile(path: str | Path) -> Profile:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ProfileError(str(path), [Problem("file", "is not UTF-8 text")]) from error
    return parse_profile(text, source=str(path))


def parse_profile(text: str, source: str = "profile") -> Profile:
    """Parse TOML text. Raises ProfileError listing every problem found."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ProfileError(source, [Problem("file", f"is not valid TOML: {error}")]) from error

    problems: list[Problem] = []
    _reject_unknown(data, _TABLES, "", problems)
    instance = _table(data, "instance", problems)
    _reject_unknown(
        instance,
        {"id", "development", "reach", "on_correction", "perception"},
        "instance.",
        problems,
    )

    instance_id = instance.get("id")
    if not isinstance(instance_id, str) or not _INSTANCE_ID.fullmatch(instance_id):
        problems.append(
            Problem("instance.id", "is required, using letters, digits, hyphens and underscores")
        )

    development = instance.get("development", "live")
    if development not in get_args(Development):
        problems.append(Problem("instance.development", 'must be "live" or "frozen"'))

    reach = instance.get("reach", DEFAULT_REACH)
    if type(reach) is not int or reach < 1:
        problems.append(Problem("instance.reach", "must be a whole number of 1 or more"))

    on_correction = instance.get("on_correction", "persist")
    if on_correction not in get_args(OnCorrection):
        problems.append(
            Problem("instance.on_correction", f"must be {_either(get_args(OnCorrection))}")
        )

    perception = instance.get("perception", "legacy")
    if perception not in get_args(Perception):
        problems.append(Problem("instance.perception", 'must be "legacy" or "sensory"'))

    memory = _table(data, "memory", problems)
    _reject_unknown(memory, {f.name for f in fields(MemorySettings)}, "memory.", problems)
    for name, kind in (("layout", Layout), ("commitments", Commitments)):
        if name in memory and memory[name] not in get_args(kind):
            problems.append(Problem(f"memory.{name}", f"must be {_either(get_args(kind))}"))
    for name in memory.keys() & {
        "sensory",
        "working",
        "staged",
        "settled",
        "context",
        "half_life_days",
    }:
        if type(memory[name]) is not int or memory[name] < 1:
            problems.append(Problem(f"memory.{name}", "must be a whole number of 1 or more"))

    budget = _table(data, "budget", problems)
    _reject_unknown(budget, set(DEFAULT_BUDGET), "budget.", problems)
    for name in DEFAULT_BUDGET.keys() & budget.keys():
        if type(budget[name]) is not int or budget[name] < 0:
            problems.append(Problem(f"budget.{name}", "must be a whole number of 0 or more"))

    permissions = _table(data, "permissions", problems)
    _reject_unknown(permissions, {"cloud"}, "permissions.", problems)
    cloud = permissions.get("cloud", [])
    if not isinstance(cloud, list) or any(role not in DRIVERS for role in cloud):
        problems.append(Problem("permissions.cloud", f"must be a list from {_either(DRIVERS)}"))
        cloud = []
    services = _services(_table(data, "services", problems), problems)

    modules = {
        module_id: position == "on"
        for module_id, position in _table(data, "modules", problems).items()
        if _position_is_valid(module_id, position, problems)
    }

    settings: dict[str, Mapping[str, Any]] = {}
    for module_id, values in _table(data, "settings", problems).items():
        if "." not in module_id:
            problems.append(Problem(f"settings.{module_id}", _QUOTE_HINT))
        elif not isinstance(values, dict):
            problems.append(Problem(f'settings."{module_id}"', "must be a table"))
        else:
            settings[module_id] = values

    if problems:
        raise ProfileError(source, problems)
    return Profile(
        source=source,
        instance_id=instance_id,
        development=development,
        development_is_default="development" not in instance,
        reach=reach,
        reach_is_default="reach" not in instance,
        on_correction=on_correction,
        on_correction_is_default="on_correction" not in instance,
        perception=perception,
        perception_is_default="perception" not in instance,
        memory=memory,
        budget=budget,
        cloud=frozenset(cloud),
        services=services,
        modules=modules,
        settings=settings,
    )


_QUOTE_HINT = 'is not a module ID. Write the full ID in quotes, like "recall.cued"'


def _services(tables: Mapping[str, Any], problems: list[Problem]) -> dict[str, Service]:
    services = {}
    for role, table in tables.items():
        path = f"services.{role}"
        if role not in DRIVERS:
            problems.append(Problem(path, f"must be one of {_either(DRIVERS)}"))
        elif not isinstance(table, dict):
            problems.append(Problem(path, "must be a table"))
        else:
            found = _service_problems(role, table)
            problems += [Problem(f"{path}{name}", text) for name, text in found]
            if not found:
                services[role] = Service(role=role, **table)
    return services


def _service_problems(role: str, table: Mapping[str, Any]) -> list[tuple[str, str]]:
    known = {f.name: f.type for f in fields(Service) if f.name != "role"}
    problems = [
        (f".{n}", "is not supported by this version of MCR") for n in table if n not in known
    ]
    if table.get("location") not in get_args(Location):
        problems.append((".location", f"must be {_either(get_args(Location))}"))
    if table.get("driver") not in DRIVERS[role]:
        problems.append((".driver", f"must be {_either(DRIVERS[role])}"))
    for name in ("model", "model_env", "endpoint", "endpoint_env", "key_env", "reasoning_effort"):
        if not isinstance(table.get(name, ""), str):
            problems.append((f".{name}", "must be text"))
    if bool(table.get("model")) == bool(table.get("model_env")):
        problems.append(("", "needs either model or model_env"))
    for name, kind in known.items():
        if kind is int and name in table and (type(table[name]) is not int or table[name] < 1):
            problems.append((f".{name}", "must be a whole number of 1 or more"))
    if table.get("reasoning_effort") and table.get("driver") != "openai-compatible":
        problems.append((".reasoning_effort", "works only with the openai-compatible driver"))
    endpoint = table.get("endpoint", "")
    if bool(endpoint) == bool(table.get("endpoint_env", "")):
        problems.append(("", "needs either endpoint or endpoint_env"))
    elif endpoint and isinstance(endpoint, str) and not _is_plain_address(endpoint):
        problems.append((".endpoint", "must start with http:// or https:// and contain no login"))
    return problems


def _is_plain_address(endpoint: str) -> bool:
    address = urlsplit(endpoint)
    return (
        address.scheme in ("http", "https")
        and bool(address.hostname)
        and not (address.username or address.password or address.query)
    )


def _either(names: Iterable[str]) -> str:
    return " or ".join(f'"{name}"' for name in names)


def _table(data: Mapping[str, Any], key: str, problems: list[Problem]) -> dict[str, Any]:
    value = data.get(key, {})
    if isinstance(value, dict):
        return value
    problems.append(Problem(key, "must be a table"))
    return {}


def _reject_unknown(
    table: Mapping[str, Any], known: set[str], prefix: str, problems: list[Problem]
) -> None:
    for key in table:
        if key not in known:
            problems.append(Problem(f"{prefix}{key}", "is not supported by this version of MCR"))


def _position_is_valid(module_id: str, position: object, problems: list[Problem]) -> bool:
    path = f'modules."{module_id}"'
    if "." not in module_id:
        problems.append(Problem(f"modules.{module_id}", _QUOTE_HINT))
    elif position == "shadow":
        problems.append(Problem(path, "shadow mode is not supported by this version of MCR"))
    elif position not in ("on", "off"):
        problems.append(Problem(path, 'must be "on" or "off"'))
    else:
        return True
    return False
