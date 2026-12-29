"""Can an instance stop anywhere, carry on later and be replayed, without acting twice?

The scenario is the first milestone's: an order is offered, the part turns up before the order
is placed, and an unrelated question carries on.
"""

import json
import socket
from dataclasses import replace

import pytest
from host import Host, at, profile, service, told
from test_goals import ASK_THURSDAY, FOUND, GET_PART, MISSING, ask_for

from mcr import (
    After,
    GoalStatus,
    Instance,
    OpportunityStatus,
    Outcome,
    Phase,
    ProposalStatus,
    Receipt,
    RecordType,
    ReplayError,
    Snapshot,
    SnapshotError,
    SourceRef,
    Trace,
    WorkRequest,
    replay,
)

CLAIM = {"executor": "shop-bot", "authorized_by": "operator"}


def counts_and_asks(context):
    """A module with memory that changes what it does later."""
    context.state["runs"] = context.state.get("runs", 0) + 1
    if context.state["runs"] == 2:
        context.questions.append(WorkRequest("generate", "What is part-7 for?"))


def a_host():
    host = Host()
    host.module(
        "a.counts",
        Phase.THINK,
        reads=[RecordType.GOALS],
        services=["generate"],
        on_run=counts_and_asks,
    )
    host.module("b.tidies", Phase.MAINTAIN)
    return host


ANA = profile(
    "a.counts", instance_id="ana", extra="[budget]\ninference_calls = 1\n" + service("generate")
)
BEA = profile("b.tidies", instance_id="bea")

SOLVED_BRANCH = [
    lambda i: i.step(
        at("09:00"),
        [told("operator", "m1", "09:00", MISSING, goals=(GET_PART,), to=i.id)],
        may_offer=True,
    ),
    lambda i: i.step(
        at("09:05"), [ask_for(ASK_THURSDAY, time="09:05", to=i.id)], inference_calls=0
    ),
    lambda i: i.answer_request(
        at("09:06"), f"{i.id}/r1", OpportunityStatus.DEFERRED, until=at("09:30")
    ),
    lambda i: i.step(at("10:00"), [told("bea", "m2", "09:58", FOUND, to=i.id)], may_offer=True),
    lambda i: i.claim(at("10:01"), f"{i.id}/p1", **CLAIM),
    lambda i: i.claim(at("10:02"), f"{i.id}/p2", **CLAIM),
    lambda i: i.step(
        at("10:10"), receipts=[Receipt(f"{i.id}/p2", Outcome.DONE, "shop-bot")], may_offer=True
    ),
]
CLAIMED_AFTER = 6
"""After this many exchanges p2 is claimed and its receipt has not arrived."""


REMINDER = replace(GET_PART, return_when=(After(at("09:30")),))

BUSY_DAY = [
    lambda i: i.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(REMINDER,))]),
    lambda i: i.step(at("09:01"), [told("bea", "m1", "09:01", FOUND)], inference_calls=0),
    lambda i: i.step(at("09:02"), [told("bea", "m2", "09:02", corrects=(SourceRef("bea", "m1"),))]),
    lambda i: i.step(at("09:30"), may_offer=True),
    lambda i: i.step(at("09:31"), [told("cy", "m1", "09:31", content="About that part")]),
    lambda i: i.step(at("09:32"), may_offer=True),
    lambda i: i.step(
        at("09:33"),
        [told("host", "r1", "09:33", MISSING, interprets=(SourceRef("cy", "m1"),))],
        may_offer=True,
    ),
    lambda i: i.step(at("09:34"), [told("bea", "m1", "09:01", FOUND)], may_offer=True),
]
"""A fired timer, a corrected message, unread words, a waiting question and a repeat delivery."""


def play(instance, moves):
    return [move(instance) for move in moves]


def outcome(instance):
    return [
        (record.id, record.status) for record in (*instance.audit.goals, *instance.audit.proposals)
    ]


def test_two_minds_run_the_solved_branch_without_a_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("MCR tried to open a network connection")

    monkeypatch.setattr(socket, "socket", refuse)
    host = a_host()
    with host.start(ANA) as ana, host.start(BEA) as bea:
        for move in SOLVED_BRANCH:
            results = move(ana), move(bea)
            if move is SOLVED_BRANCH[4]:
                assert [r.granted for r in results] == [False, False], "the order is stopped"
            if move is SOLVED_BRANCH[5]:
                assert [r.granted for r in results] == [True, True], "the question survives"
        for mind in (ana, bea):
            last = {g.number: g.status for g in mind.audit.goals}
            assert last == {1: GoalStatus.MET, 2: GoalStatus.MET}
            assert {p.status for p in mind.audit.proposals if p.number == 1} >= {
                ProposalStatus.OFFERED,
                ProposalStatus.OBSOLETE,
            }


@pytest.mark.parametrize("stop", range(len(BUSY_DAY) + 1))
def test_nothing_a_busy_mind_holds_is_lost_in_a_snapshot(stop):
    host = a_host()
    with host.start(ANA) as whole, host.start(ANA) as first:
        expected = play(whole, BUSY_DAY)
        assert len([wake for report in expected for wake in report.wakes]) == 1
        assert expected[3].offers and not expected[5].offers and expected[6].offers
        play(first, BUSY_DAY[:stop])
        with Instance.restore(host.resolve(ANA), first.snapshot()) as second:
            assert play(second, BUSY_DAY[stop:]) == expected[stop:]
            assert outcome(second) == outcome(whole)
            assert replay(second.trace, host.resolve(ANA)).difference is None


@pytest.mark.parametrize("stop", range(len(SOLVED_BRANCH) + 1))
def test_carrying_on_from_any_point_gives_the_same_decisions(stop, tmp_path):
    host = a_host()
    with host.start(ANA) as whole:
        expected = play(whole, SOLVED_BRANCH)
        with host.start(ANA) as first:
            play(first, SOLVED_BRANCH[:stop])
            first.snapshot().save(tmp_path / "ana.json")
        with Instance.restore(host.resolve(ANA), Snapshot.load(tmp_path / "ana.json")) as second:
            rest = play(second, SOLVED_BRANCH[stop:])
            if stop == CLAIMED_AFTER:  # one extra revision says that the outcome became unknown
                assert rest[-1].decision == expected[-1].decision
                assert rest[-1].receipts[0].outcome == expected[-1].receipts[0].outcome
            else:
                assert rest == expected[stop:]
                assert outcome(second) == outcome(whole)
            assert second.audit.goals == whole.audit.goals


def test_work_claimed_before_a_restore_is_unknown_and_never_offered_again():
    host = a_host()
    with host.start(ANA) as first:
        play(first, SOLVED_BRANCH[:CLAIMED_AFTER])
        saved = first.snapshot()
    with Instance.restore(host.resolve(ANA), saved) as second:
        assert second.audit.proposals[-1].status is ProposalStatus.UNKNOWN
        report = second.step(at("11:00"), may_offer=True)
        assert report.offers == ()
        assert not second.claim(at("11:01"), "ana/p2", **CLAIM).granted
        second.step(at("11:05"), receipts=[Receipt("ana/p2", Outcome.DONE, "operator")])
        assert second.audit.proposals[-1].status is ProposalStatus.DONE


def test_a_snapshot_is_unchanged_by_what_happens_later():
    host = a_host()
    with host.start(ANA) as ana:
        play(ana, SOLVED_BRANCH[:2])
        saved = ana.snapshot()
        before = saved.text
        play(ana, SOLVED_BRANCH[2:])
        assert saved.text == before
        with Instance.restore(host.resolve(ANA), saved) as again:
            assert again.clock.steps == 2


def test_a_failed_step_also_undoes_what_a_module_remembered():
    seen = []

    def fails_once(context):
        seen.append(dict(context.state))
        context.state["runs"] = context.state.get("runs", 0) + 1
        if len(seen) == 2:
            raise RuntimeError("no")

    host = Host()
    host.module("a.fails", on_run=fails_once)
    with host.start(profile("a.fails")) as ana:
        ana.step(at("09:00"))
        with pytest.raises(Exception, match=r"a\.fails"):
            ana.step(at("09:01"))
        ana.step(at("09:02"))
    assert seen == [{}, {"runs": 1}, {"runs": 1}]


@pytest.mark.parametrize("start_after", [None, 0, 3, 6])
def test_a_saved_trace_replays_exactly_without_an_executor(start_after, tmp_path):
    host = a_host()
    with host.start(ANA) as ana:
        play(ana, SOLVED_BRANCH[: start_after or 0])
        start = None if start_after is None else ana.snapshot()
        play(ana, SOLVED_BRANCH[start_after or 0 :])
        ana.trace.save(tmp_path / "ana.jsonl")
    result = replay(Trace.load(tmp_path / "ana.jsonl"), host.resolve(ANA), start)
    assert (result.entries, result.difference) == (len(SOLVED_BRANCH) - (start_after or 0), None)


def test_a_trace_that_includes_a_restore_can_be_replayed():
    host = a_host()
    with host.start(ANA) as first:
        play(first, SOLVED_BRANCH[:CLAIMED_AFTER])
        with Instance.restore(host.resolve(ANA), first.snapshot()) as second:
            play(second, SOLVED_BRANCH[CLAIMED_AFTER:])
            assert replay(second.trace, host.resolve(ANA)).difference is None


def edited(trace, change):
    entries = [json.loads(json.dumps(entry)) for entry in trace]
    change(entries)
    return Trace(json.dumps(entry) for entry in entries)


@pytest.fixture
def recorded():
    host = a_host()
    with host.start(ANA) as ana:
        play(ana, SOLVED_BRANCH)
        yield ana.trace, host.resolve(ANA)


def test_a_replay_names_the_input_that_is_missing(recorded):
    trace, resolved = recorded
    with pytest.raises(ReplayError, match=r"Missing: input ana/o2\."):
        replay(edited(trace, lambda entries: entries[2]["received"].clear()), resolved)
    with pytest.raises(ReplayError, match=r"Missing: entry 2, input ana/o2\."):
        replay(edited(trace, lambda entries: entries.pop(2)), resolved)


def test_a_replay_says_where_it_first_differs(recorded):
    trace, resolved = recorded

    def tamper(entries):
        entries[5]["reason"] = "granted, honestly"

    assert replay(edited(trace, tamper), resolved).difference == "entry 5 differs in reason"


def test_a_replay_refuses_another_profile_or_another_runs_snapshot(recorded):
    trace, resolved = recorded
    host = a_host()
    with pytest.raises(ReplayError, match="different profile"):
        replay(trace, host.resolve(profile("b.tidies")))
    with host.start(ANA) as other:
        other.step(at("08:00"))
        with pytest.raises(ReplayError, match="not taken along the way"):
            replay(trace, resolved, other.snapshot())


def test_a_snapshot_that_does_not_fit_is_refused():
    host = a_host()
    with host.start(ANA) as ana:
        play(ana, SOLVED_BRANCH[:1])
        saved = ana.snapshot()
    with pytest.raises(SnapshotError, match="belongs to ana, not bea"):
        Instance.restore(host.resolve(BEA), saved)
    with pytest.raises(SnapshotError, match="damaged"):
        Instance.restore(host.resolve(ANA), Snapshot(saved.text[:-5]))
    with pytest.raises(SnapshotError, match="format 99"):
        old = saved.text.replace('"format":9,"profile"', '"format":99,"profile"', 1)
        Instance.restore(host.resolve(ANA), Snapshot(old))


def test_a_module_that_was_off_finds_its_memory_again_but_not_in_an_outdated_shape():
    seen = []

    def remembers(context):
        seen.append(dict(context.state))
        context.state["learned"] = "yes"

    host, newer = Host(), Host()
    host.module("a.learns", on_run=remembers)
    newer.module("a.learns", on_run=remembers, state_version=2)
    on, off = profile("a.learns"), profile()

    with host.start(on) as ana:
        ana.step(at("09:00"))
    with Instance.restore(host.resolve(off), ana.snapshot()) as without:
        without.step(at("10:00"))
    with Instance.restore(host.resolve(on), without.snapshot()) as back:
        back.step(at("11:00"))
    assert seen == [{}, {"learned": "yes"}]

    with pytest.raises(SnapshotError, match=r"a\.learns saved its state as version 1"):
        Instance.restore(newer.resolve(on), without.snapshot())


def test_a_restored_copy_remembers_what_came_first():
    """With ten or more records, sorting their IDs as text would put o10 before o2."""
    host = a_host()
    with host.start(ANA) as ana:
        for n in range(12):
            ana.step(
                at("09:00"),
                [told("operator", f"n{n}", "09:00", replace(MISSING, subject=f"thing {n}"))],
            )
        with Instance.restore(host.resolve(ANA), ana.snapshot()) as copy:
            assert [o.id for o in copy.audit.observations] == [f"ana/o{n}" for n in range(1, 13)]
            assert copy.audit.beliefs == ana.audit.beliefs
