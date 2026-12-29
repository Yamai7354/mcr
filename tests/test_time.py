"""Does time passing stay separate from thinking, and does limited capacity lose anything?"""

from dataclasses import replace
from datetime import timedelta

import pytest
from host import Host, at, profile, service, told
from test_goals import ASK_THURSDAY, FOUND, GET_PART, MISSING, ask_for

from mcr import (
    After,
    GoalStatus,
    OpportunityReason,
    OpportunityStatus,
    Phase,
    ProposalStatus,
    RecordType,
    Topic,
    WorkRequest,
    WorkStatus,
)
from mcr.passive import fade

PART = Topic("part-7", "status")


@pytest.fixture
def ana():
    with Host().start(profile()) as instance:
        yield instance


def reminder(time, **more):
    return replace(ASK_THURSDAY, return_when=(After(at(time)),), **more)


def request(instance, number=1):
    return [r for r in instance.audit.requests if r.number == number][-1]


def test_a_jump_moves_world_time_only(ana):
    ana.step(at("09:00"), [told("operator", "m1", "08:50", MISSING)])
    report = ana.step(at("09:00", day=10))
    clock = ana.clock
    assert (clock.world, clock.last_observation, clock.steps) == (
        at("09:00", day=10),
        at("09:00"),
        2,
    )
    assert report.changes == report.wakes == ()


def test_one_gap_equals_several_gaps_of_the_same_length():
    days = timedelta(days=1)
    whole = fade(0.9, 3 * days, half_life=2 * days, rest=0.1)
    parts = 0.9
    for _ in range(3):
        parts = fade(parts, days, half_life=2 * days, rest=0.1)
    assert parts == pytest.approx(whole, rel=1e-12)
    assert fade(0.9, 2 * days, half_life=2 * days, rest=0.1) == pytest.approx(0.5)


def test_what_falls_due_in_a_gap_does_not_depend_on_how_the_gap_was_divided():
    ends = []
    for times in (["18:00"], ["10:30", "13:00", "18:00"]):
        with Host().start(profile()) as ana:
            ana.step(
                at("09:00"),
                [ask_for(reminder("10:00", expires_at=at("12:00")), reminder("17:00"))],
            )
            for time in times:
                ana.step(at(time))
            ends.append([g.status for g in ana.audit.goals if g.number == 1][-1])
            ends.append([g.status for g in ana.audit.goals if g.number == 2][-1])
    assert ends == [GoalStatus.LAPSED, GoalStatus.OPEN] * 2


def ask_model(*questions):
    """A module that asks its questions once, in the first step."""

    def run(context):
        if context.step == 1:
            context.questions.extend(questions)

    return run


def test_without_capacity_work_waits_and_then_runs_once_in_order():
    host = Host()
    late = WorkRequest("generate", "late", deadline=at("18:00"))
    soon = WorkRequest("generate", "soon", deadline=at("10:00"))
    never = WorkRequest("generate", "no deadline")
    about_part = WorkRequest("generate", "about the part", relies_on=(PART,), deadline=at("09:30"))
    host.module("a.thinks", services=["generate"], on_run=ask_model(never, late, about_part, soon))
    with host.start(
        profile("a.thinks", extra="[budget]\ninference_calls = 2\n" + service("generate"))
    ) as ana:
        first = ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING)], inference_calls=0)
        assert first.questions == ()
        [asks] = [r for r in first.requests if r.reason is OpportunityReason.WAITING_WORK]
        assert asks.inference == 4

        corrected = ana.step(at("11:00"), [told("bea", "m1", "11:00", FOUND)], inference_calls=0)
        assert corrected.changes[0].value == "found", "corrections are heard at zero capacity"

        sent = [[w.request.prompt for w in ana.step(at(t)).questions] for t in ("12:00", "12:01")]
        assert sent == [["soon", "late"], ["no deadline"]]
        assert ana.step(at("12:02")).questions == ()
        assert request(ana, asks.number).status is OpportunityStatus.WITHDRAWN

        dropped = [w for w in ana.audit.work if w.request == about_part][-1]
        assert (dropped.status, dropped.reason) == (
            WorkStatus.DROPPED,
            "ana/b1 changed before it was sent",
        )


def test_when_effort_runs_out_later_phases_are_skipped_and_corrections_still_count():
    host = Host()
    refused = []
    host.module("a.recalls", Phase.RECALL, on_run=lambda c: c.effort.spend(4))
    host.module("b.thinks", Phase.THINK, on_run=lambda c: refused.append(c.effort.spend(100)))
    host.module("c.tidies", Phase.MAINTAIN)
    text = profile("a.recalls", "b.thinks", "c.tidies", extra="[budget]\neffort = 6")
    with host.start(text) as ana:
        message = told("operator", "m1", "09:00", MISSING, goals=(GET_PART,))
        report = ana.step(at("09:00"), [message])
        assert [run.module_id for run in report.ran] == ["a.recalls", "b.thinks"]
        assert [run.module_id for run in report.skipped] == ["c.tidies"]
        assert refused == [False]
        assert report.decision.proposal_id == "ana/p1", "deciding is never skipped"
        assert ana.trace.entries[-1]["budget"]["effort"] == [6, 6]

        starved = ana.step(at("10:00"), [told("bea", "m1", "10:00", FOUND)], effort=0)
        assert starved.ran == ()
        assert ana.audit.goals[-1].status is GoalStatus.MET


def test_a_host_can_lower_a_budget_but_not_raise_it(ana):
    ana.step(at("09:00"), effort=5000, inference_calls=5)
    ana.step(at("09:01"), effort=3)
    limits = [entry["budget"] for entry in ana.trace.entries[1:]]
    assert [limit["effort"][1] for limit in limits] == [100, 3]
    assert limits[0]["inference_calls"][1] == 0
    with pytest.raises(ValueError, match="negative"):
        ana.step(at("09:02"), effort=-1)


def test_the_instance_says_when_and_why_it_wants_to_think_again(ana):
    report = ana.step(at("09:00"), [ask_for(reminder("14:00", expires_at=at("18:00")))])
    [wanted] = report.requests
    assert (wanted.reason, wanted.about, wanted.hopes_to) == (
        OpportunityReason.DUE,
        "ana/g1",
        "return to: ask about Thursday",
    )
    assert (wanted.wanted_from, wanted.wanted_before) == (at("14:00"), at("18:00"))
    assert (wanted.effort, wanted.inference) == (1, 0)
    assert ana.step(at("10:00")).requests == (wanted,), "it asks once for each subject"


def test_a_granted_think_only_opportunity_ends_in_a_draft_and_a_new_request(ana):
    ana.step(at("09:00"), [ask_for(reminder("14:00"))])
    report = ana.step(at("14:00"), grants="ana/r1")
    assert (request(ana).status, request(ana).could_offer) == (OpportunityStatus.GRANTED, False)
    assert report.offers == ()
    assert ana.audit.proposals[-1].status is ProposalStatus.DRAFTED

    [wanted] = report.requests
    assert (wanted.reason, wanted.wants_to_offer) == (OpportunityReason.READY_TO_OFFER, True)
    assert ana.step(at("14:05"), grants=wanted.id, may_offer=True).offers[0].id == "ana/p1"


def test_a_refusal_is_known_to_the_instance_and_does_not_silence_the_reminder():
    seen = []
    host = Host()
    host.module(
        "a.looks",
        reads=[RecordType.REQUESTS],
        on_run=lambda context: seen.append([r.status for r in context.view.requests]),
    )
    with host.start(profile("a.looks")) as ana:
        ana.step(at("09:00"), [ask_for(reminder("14:00"))])
        ana.answer_request(at("09:01"), "ana/r1", OpportunityStatus.REFUSED)
        assert ana.step(at("10:00")).requests == ()
        assert seen[-1] == [OpportunityStatus.REFUSED]
        assert len(ana.step(at("15:00")).wakes) == 1
        assert ana.trace.entries[2]["changes"][0]["status"] == "refused"


def test_a_deferred_request_returns_when_the_host_said(ana):
    ana.step(at("09:00"), [ask_for(reminder("14:00"))])
    ana.answer_request(at("09:01"), "ana/r1", OpportunityStatus.DEFERRED, until=at("11:00"))
    assert ana.step(at("10:00")).requests == ()
    assert [r.id for r in ana.step(at("11:00")).requests] == ["ana/r1"]


def test_a_request_is_withdrawn_when_its_subject_settles(ana):
    waiting = replace(GET_PART, return_when=(After(at("14:00")),))
    ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(waiting,))])
    report = ana.step(at("10:00"), [told("bea", "m1", "10:00", FOUND)])
    assert report.requests == ()
    assert request(ana).status is OpportunityStatus.WITHDRAWN


def test_answering_a_request_that_does_not_exist_is_an_error(ana):
    with pytest.raises(ValueError, match="no opportunity request"):
        ana.step(at("09:00"), grants="ana/r9")
    assert ana.clock.steps == 0
