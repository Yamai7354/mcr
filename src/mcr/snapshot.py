"""Saving an instance and opening it again. Design: docs/core.md, "Snapshot, rebuild, external"."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self

from mcr.data import from_data, to_data, to_line
from mcr.resolver import ResolvedProfile
from mcr.state import WITHIN_ONE_EXCHANGE, State

FORMAT = 9
COMPACT = 10
# Frozen schema for compact contribution rows. The quantity is the enclosing key.
_COLUMNS = ("episode", "toward", "setting", "at", "rests_on", "corrected", "withdrawn")


class SnapshotError(Exception):
    """A snapshot cannot be opened. Nothing was started."""


@dataclass(frozen=True)
class Snapshot:
    """A complete, self-contained copy of one instance, as JSON text."""

    text: str

    @classmethod
    def take(cls, state: State, profile: dict[str, Any], *, compact: bool = False) -> Self:
        contents = {
            field.name: _in_order(getattr(state, field.name))
            for field in fields(State)
            if field.name not in WITHIN_ONE_EXCHANGE
        }
        if compact:
            for _, items in contents["learned"]:
                items[:] = [[item[column] for column in _COLUMNS] for item in items]
        return cls(
            to_line(
                {"format": COMPACT if compact else FORMAT, "profile": profile, "state": contents}
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.text, encoding="utf-8")

    def open(self, resolved: ResolvedProfile) -> State:
        """Rebuild the state, after checking that this profile can use it."""
        try:
            data = json.loads(self.text)
        except json.JSONDecodeError as error:
            raise SnapshotError(f"The snapshot is damaged: {error}") from error
        if data["format"] == COMPACT:
            try:
                for name, items in data["state"]["learned"]:
                    items[:] = [
                        dict(zip(_COLUMNS, row, strict=True), quantity=name) for row in items
                    ]
            except (ValueError, KeyError, TypeError) as error:
                raise SnapshotError("Malformed compact contribution table") from error
        elif data["format"] != FORMAT:
            raise SnapshotError(
                f"Snapshot format {data['format']} cannot be read. This version reads {FORMAT}."
            )
        owner = data["state"]["instance_id"]
        if owner != resolved.instance_id:
            raise SnapshotError(f"The snapshot belongs to {owner}, not {resolved.instance_id}.")
        self._check_modules(data, resolved)
        names = data["state"].keys()
        hints = State.__annotations__
        return State(**{name: from_data(hints[name], data["state"][name]) for name in names})

    def _check_modules(self, data: dict[str, Any], resolved: ResolvedProfile) -> None:
        saved = dict(data["state"]["module_state_versions"])
        for module in resolved.modules:
            spec = module.spec
            version = saved.get(spec.id, spec.state_version)
            if version != spec.state_version:
                raise SnapshotError(
                    f"{spec.id} saved its state as version {version} and now "
                    f"reads version {spec.state_version}."
                )


def _in_order(value: Any) -> Any:
    """A table as pairs. Its order says what came first, and JSON objects are written sorted."""
    if isinstance(value, dict):
        return [[to_data(key), to_data(item)] for key, item in value.items()]
    return to_data(value)
