"""Running a trace again to check that it leads to the same place.

A replay has no executor, so it cannot act on anything. It hands the recorded exchanges to a
fresh instance and compares what that instance records with the original.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from mcr.data import from_data
from mcr.instance import Instance
from mcr.records import Answer, Input, OpportunityStatus, Receipt
from mcr.resolver import ResolvedProfile
from mcr.snapshot import Snapshot
from mcr.trace import Entry, Trace, taken_in


class ReplayError(Exception):
    """A trace cannot be replayed at all, and why."""


@dataclass(frozen=True)
class Replay:
    entries: int
    """How many exchanges were run again."""
    difference: str | None
    """Where the replay first departed from the original, or None if it never did."""


def replay(trace: Trace, resolved: ResolvedProfile, start: Snapshot | None = None) -> Replay:
    """Repeat a trace from its beginning, or from a snapshot taken along the way."""
    _check_complete(trace)
    done = _check_start(trace, start) if start else 0
    _check_profile(trace, resolved, done)
    instance = Instance._resume(resolved, start) if start else Instance(resolved)
    with instance:
        done = done or len(instance.trace)
        for count, entry in enumerate(trace.entries[done:], start=1):
            try:
                _repeat(instance, entry)
            except Exception as error:
                return Replay(count, f"entry {entry['entry']} raised {error!r}")
            [repeated] = Trace(instance._state.trace[-1:])  # reading all of it takes ever longer
            difference = _compare(entry, repeated)
            if difference:
                return Replay(count, f"entry {entry['entry']} differs in {difference}")
        return Replay(len(trace) - done, None)


def _repeat(instance: Instance, entry: Entry) -> None:
    kind = entry["kind"]
    if kind == "restore":
        instance._note_restore()
        return
    now = from_data(datetime, entry["clock"]["world"])
    inputs = [from_data(Input, received["input"]) for received in entry.get("received", ())]
    if kind == "step":
        instance.step(
            now,
            inputs,
            receipts=[from_data(Receipt, result["receipt"]) for result in entry["receipts"]],
            answers=[from_data(Answer, result["answer"]) for result in entry["answers"]],
            may_offer=entry["may_offer"],
            grants=entry["grants"],
            effort=entry["budget"]["effort"][1],
            inference_calls=entry["budget"]["inference_calls"][1],
        )
    elif kind == "claim":
        instance.claim(
            now,
            entry["proposal"],
            executor=entry["executor"],
            authorized_by=entry["authorized_by"],
            inputs=inputs,
            confirmed=entry["confirmed"],
            expect_by=from_data(datetime | None, entry["expect_by"]),
        )
    elif kind == "answer":
        instance.answer_request(
            now,
            entry["request"],
            OpportunityStatus(entry["status"]),
            from_data(datetime | None, entry["until"]),
        )
    else:
        raise ReplayError(f"Entry {entry['entry']} is of an unknown kind, {kind}.")


def _compare(original: Entry, repeated: Entry) -> str:
    names = sorted(original.keys() | repeated.keys())
    return ", ".join(name for name in names if original.get(name) != repeated.get(name))


def _check_start(trace: Trace, start: Snapshot) -> int:
    """Return how many entries the snapshot already contains."""
    before = [json.loads(line) for line in json.loads(start.text)["state"]["trace"]]
    if before != list(trace.entries[: len(before)]):
        raise ReplayError("The snapshot was not taken along the way of this trace.")
    return len(before)


def _check_profile(trace: Trace, resolved: ResolvedProfile, done: int) -> None:
    in_force = [e["profile"]["hash"] for e in trace.entries[:done] if "profile" in e][-1:]
    later = [e["profile"]["hash"] for e in trace.entries[done:] if "profile" in e]
    # Starting exactly at a profile switch (e.g. freezing a trained instance) is
    # reproducible. The prefix belongs to the snapshot, the restore to the new profile.
    if done and done < len(trace) and trace.entries[done]["kind"] == "restore":
        in_force = []
    if set(in_force + later) != {resolved.record()["hash"]}:
        raise ReplayError(
            "The trace was recorded under a different profile, module version or Python version."
        )


def _check_complete(trace: Trace) -> None:
    """Refuse a trace with gaps, naming everything that is missing."""
    for entry in trace:
        if entry.get("kind") == "step":
            required = {"received", "answers", "grants", "budget", "receipts", "may_offer"}
            missing_fields = required - entry.keys()
            if missing_fields:
                raise ReplayError(
                    f"Missing step inputs at entry {entry['entry']}: {sorted(missing_fields)}"
                )
    entries = [entry["entry"] for entry in trace]
    if not entries:
        raise ReplayError("The trace is empty.")
    if any(type(n) is not int or n < 0 for n in entries) or entries != sorted(set(entries)):
        raise ReplayError("Trace entries are duplicated, invalid or out of order.")
    missing = [f"entry {n}" for n, actual in enumerate(entries) if n != actual][:1]
    received = {
        result["observation_id"]
        for entry in trace
        for result in taken_in(entry)
        if result["outcome"] == "accepted"
    }
    known = received | set(_observations_mentioned(trace, trace.entries[0]["instance"]))
    last = max((int(id_.rpartition("/o")[2]) for id_ in known), default=0)
    expected = [f"{trace.entries[0]['instance']}/o{n}" for n in range(1, last + 1)]
    missing += [f"input {id_}" for id_ in expected if id_ not in received]
    if missing:
        raise ReplayError(f"The trace is incomplete. Missing: {', '.join(missing)}.")


def _observations_mentioned(trace: Trace, instance_id: str) -> Iterable[str]:
    prefix = f"{instance_id}/o"

    def walk(value: Any) -> Iterable[str]:
        if isinstance(value, str):
            if value.startswith(prefix) and value.removeprefix(prefix).isdigit():
                yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from walk(item)
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)

    for entry in trace:
        yield from walk(entry.get("changes", []))
