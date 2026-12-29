"""Can someone who was not there tell what happened, and can nobody else read it?"""

import gc
import json
from types import FunctionType, ModuleType

import pytest
from host import Host, at, profile, told

from mcr import Claim, Phase, SourceRef, StepError, Trace

MISSING = Claim("part-7", "status", "missing")
FOUND = Claim("part-7", "status", "found")


def test_a_correction_can_be_reconstructed_from_the_file_alone(tmp_path):
    host = Host()
    host.module("a.looks", Phase.RECALL)
    with host.start(profile("a.looks")) as ana:
        ana.step(at("09:10"), [told("operator", "m1", "09:05", MISSING, happened_at=at("09:00"))])
        ana.step(at("09:20"), [told("bea", "m1", "09:15", MISSING, to="bea")])
        ana.step(
            at("10:30"),
            [told("bea", "m2", "10:00", FOUND, corrects=(SourceRef("operator", "m1"),))],
        )
        ana.trace.save(tmp_path / "ana.jsonl")
        profile_hash = ana.record["hash"]

    trace = Trace.load(tmp_path / "ana.jsonl")
    start, *steps = trace
    assert start["profile"]["hash"] == profile_hash
    assert steps[1]["received"][0]["reasons"] == ["addressed to bea, not ana"]
    assert steps[2]["clock"]["previous"] == at("09:20").isoformat()
    assert steps[2]["modules"] == [{"id": "a.looks", "phase": "recall"}]

    before, after = trace.changes("ana/b1")
    assert (before["value"], after["value"]) == ("missing", "found")
    assert after["change"] == "corrected"
    cause = trace.input(after["because"])
    assert (cause["source"], cause["corrects"]) == ("bea", [["operator", "m1"]])
    assert (cause["captured_at"], cause["arrived_at"]) == (
        at("10:00").isoformat(),
        at("10:30").isoformat(),
    )
    original = trace.input(before["because"])
    assert (original["source"], original["happened_at"]) == ("operator", at("09:00").isoformat())


def test_a_failed_step_leaves_no_entry():
    host = Host()
    host.module("a.fails", on_run=lambda context: 1 / 0)
    with host.start(profile("a.fails")) as ana:
        with pytest.raises(StepError):
            ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
        assert [entry["kind"] for entry in ana.trace] == ["start"]


def test_nothing_given_to_one_mind_leads_to_another_minds_records():
    contexts = []
    host = Host()
    host.module("a.looks", on_run=contexts.append)
    with (
        host.start(profile("a.looks")) as ana,
        host.start(profile("a.looks", instance_id="bea")) as bea,
    ):
        ana.step(at("09:10"), [told("operator", "m1", "09:00", content="ana's secret")])
        bea.step(at("09:10"), [told("operator", "m1", "09:00", content="bea's own", to="bea")])
        ana_context, bea_context = contexts

        reachable = strings_reachable_from(bea_context)
        assert "bea's own" in reachable
        assert not [text for text in reachable if "ana" in text.split("/")[0]]
        assert not [text for text in strings_reachable_from(ana_context) if text.startswith("{")], (
            "a module can reach its own trace"
        )


def strings_reachable_from(start) -> set[str]:
    """Follow every reference from an object, except into code."""
    seen, queue, strings = {id(start)}, [start], set()
    while queue:
        item = queue.pop()
        if isinstance(item, str):
            strings.add(item)
        for referent in gc.get_referents(item):
            if id(referent) not in seen and not isinstance(
                referent, type | ModuleType | FunctionType
            ):
                seen.add(id(referent))
                queue.append(referent)
    return strings


def test_a_trace_from_another_format_is_refused():
    with pytest.raises(ValueError, match="format 99"):
        Trace([json.dumps({"format": 99})])
