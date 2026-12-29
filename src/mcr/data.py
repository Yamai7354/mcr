"""Records as plain JSON data, and back again."""

import json
import math
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from datetime import datetime, timedelta
from enum import Enum
from functools import cache
from types import NoneType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints


def to_data(value: Any) -> Any:
    """Convert a record, or anything made of records, to data that json can write."""
    match value:
        case float() if not math.isfinite(value):
            return {"float": str(value)}  # only ever in refused input, and JSON has no such number
        case None | bool() | int() | float():
            return value
        case Enum():
            return value.value
        case str():
            return value
        case datetime():
            return value.isoformat()
        case timedelta():
            return value.total_seconds()
        case Mapping() if all(isinstance(key, str) for key in value):
            return {key: to_data(item) for key, item in value.items()}
        case Mapping():
            return [[to_data(key), to_data(item)] for key, item in value.items()]
        case set() | frozenset():
            return sorted(to_data(item) for item in value)
        case list() | tuple():
            return [to_data(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_data(getattr(value, field.name)) for field in fields(value)}
    raise TypeError(f"{type(value).__name__} cannot be recorded")


def to_line(value: Any) -> str:
    """One line of JSON, identical for identical data."""
    return json.dumps(
        to_data(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def from_data(expected: Any, data: Any) -> Any:
    """Rebuild a value of the expected type from what to_data() produced."""
    origin, arguments = get_origin(expected), get_args(expected)
    if origin in (Union, UnionType):
        return _from_union(arguments, data)
    if origin is dict:
        key, item = arguments
        pairs = data.items() if isinstance(data, dict) else data
        return {from_data(key, k): from_data(item, v) for k, v in pairs}
    if origin is tuple and arguments[-1] is not Ellipsis:
        return tuple(from_data(kind, item) for kind, item in zip(arguments, data, strict=True))
    if origin in (tuple, list, set, frozenset):
        return origin(from_data(arguments[0], item) for item in data)
    if expected is datetime:
        return datetime.fromisoformat(data)
    if expected is timedelta:
        return timedelta(seconds=data)
    if isinstance(expected, type) and issubclass(expected, Enum):
        return expected(data)
    if isinstance(expected, type) and issubclass(expected, tuple):  # a NamedTuple
        kinds = _hints(expected).values()
        return expected(*(from_data(kind, v) for kind, v in zip(kinds, data, strict=True)))
    if is_dataclass(expected):
        kinds = _hints(expected)
        values = {}
        for item in fields(expected):
            if not item.init:
                continue
            if item.name in data:
                values[item.name] = from_data(kinds[item.name], data[item.name])
            elif item.default is not MISSING:
                values[item.name] = item.default
            elif item.default_factory is not MISSING:
                values[item.name] = item.default_factory()
            else:
                raise KeyError(item.name)
        return expected(**values)
    if expected in (str, int, float, bool):
        return data
    raise TypeError(f"{expected} cannot be read back")


def _from_union(kinds: tuple[Any, ...], data: Any) -> Any:
    if data is None and NoneType in kinds:
        return None
    if isinstance(data, dict) and data.keys() == {"float"}:
        return float(data["float"])
    kinds = tuple(kind for kind in kinds if kind is not NoneType)
    if len(kinds) == 1:
        return from_data(kinds[0], data)
    if isinstance(data, dict):  # records that share a union carry a type tag
        return from_data(next(k for k in kinds if _tag(k) == data["type"]), data)
    return data  # a claim value: text, a number, true or false


def _tag(kind: Any) -> str:
    return next(field.default for field in fields(kind) if field.name == "type")


@cache
def _hints(kind: Any) -> dict[str, Any]:
    return get_type_hints(kind)
