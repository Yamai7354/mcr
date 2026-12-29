"""Reading what an instance recorded about itself.

The core writes one entry for its start and one for every committed exchange with the host.
An entry holds what the host sent and everything that followed, so it can be read, and later
replayed, without the instance. Design: docs/research.md.
"""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Self

FORMAT = 9

Entry = dict[str, Any]


def taken_in(entry: Entry) -> Iterator[Entry]:
    """Everything taken in: from the host, from modules, and reminders from the core."""
    for name in ("received", "readings", "reminders"):
        yield from entry.get(name, ())


class Trace:
    """A private, ordered record of one instance."""

    def __init__(self, lines: Iterable[str]) -> None:
        self._lines = tuple(lines)
        self.entries: tuple[Entry, ...] = tuple(json.loads(line) for line in self._lines)
        for entry in self.entries:
            if entry["format"] != FORMAT:
                raise ValueError(
                    f"Trace format {entry['format']} cannot be read. This version reads {FORMAT}."
                )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls(Path(path).read_text(encoding="utf-8").splitlines())

    def save(self, path: str | Path) -> None:
        """Write one JSON object per line."""
        Path(path).write_text("".join(line + "\n" for line in self._lines), encoding="utf-8")

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def changes(self, record_id: str) -> list[Entry]:
        """Every recorded revision of one record, oldest first."""
        return [
            change
            for entry in self.entries
            for change in entry.get("changes", ())
            if change["id"] == record_id
        ]

    def input(self, observation_id: str) -> Entry:
        """What the host sent that became this observation, with when it arrived."""
        for entry in self.entries:
            for received in taken_in(entry):
                if received["observation_id"] == observation_id:
                    return {**received["input"], "arrived_at": entry["clock"]["world"]}
        raise KeyError(observation_id)
