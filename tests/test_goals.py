"""Which goals open, wait, wake and close, and what does the policy do about them?"""

from dataclasses import replace
from datetime import timedelta

import pytest
from host import Host, at, profile, told

from mcr import (
    After,
    AllOf,
    Changes,
    Claim,
    DecisionKind,
    Effect,
    GoalRequest,
    GoalStatus,
    Holds,
    IntakeOutcome,
    Mentions,
    Option,
    SourceRef,
    Topic,
)

MISSING = Claim("part-7", "status", "missing")
FOUND = Claim("part-7", "status", "found")
ORDER = Option(Effect("order", "part-7"), relies_on=(MISSING,))
GET_PART = GoalRequest(
    "get the solar part", done_when=(FOUND,), because=(MISSING,), options=(ORDER,)
)
ASK_THURSDAY = GoalRequest(
    "ask about Thursday", options=(Option(Effect("say", "Free on Thursday?", affects="bea")),)
)


@pytest.fixture
def ana():
    with Host().start(profile()) as instance:
        yield instance


def goal(instance, number=1):
    return [g for g in instance.audit.goals if g.number == number][-1]


def ask_for(*goals, time="09:00", id="g", **more):
    return told("operator", id, time, goals=goals, **more)


def test_an_observation_becomes_a_goal_that_closes_on_its_completion_evidence(ana):
    waiting = replace(GET_PART, return_when=(Mentions("part-7"),))
    ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(waiting,))])
    assert (goal(ana).status, goal(ana).origin) == (GoalStatus.WAITING, "ana/o1")

    ana.step(at("10:00"), [told("bea", "m1", "10:00", content="How is part-7?", claims=())])
    assert goal(ana).status is GoalStatus.OPEN

    ana.step(at("11:00"), [told("bea", "m2", "11:00", FOUND)])
    assert (goal(ana).status, goal(ana).evidence) == (GoalStatus.MET, (("ana/o3",),))


def test_competing_goals_are_taken_by_importance_then_deadline_then_age(ana):
    def named(aim, **more):
        return GoalRequest(aim, options=(Option(Effect("say", aim)),), **more)

    ana.step(
        at("09:00"),
        [
            ask_for(
                named("oldest"),
                named("later deadline", expires_at=at("18:00")),
                named("sooner deadline", expires_at=at("12:00")),
                named("important", importance=5),
                GoalRequest("nothing can be done", importance=9),
            )
        ],
    )
    order = [ana.step(at("09:01")).decision for _ in range(4)]
    first = ana.trace.entries[1]["decision"]
    assert [c["goal_id"][-1] for c in first["candidates"]] == ["5", "4", "3", "2", "1"]
    assert first["goal_id"] == "ana/g4"
    assert [d.goal_id for d in order] == ["ana/g3", "ana/g2", "ana/g1", None]
    assert order[-1].reason == "nothing useful to do now"


def test_an_ambiguous_correction_leads_to_a_question_and_closes_nothing(ana):
    ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(GET_PART, ASK_THURSDAY))])
    maybe = Claim("part-7", "status", "found", tentative=True)
    report = ana.step(at("10:00"), [told("bea", "m1", "10:00", maybe)])

    assert goal(ana).status is GoalStatus.OPEN
    assert report.decision.kind is DecisionKind.ASK
    question = ana.audit.proposals[-1].effect
    assert (question.kind, question.affects) == ("ask", "bea")
    assert question.content == "Is part-7 status found? I have it as missing."

    again = ana.step(at("10:01")).decision
    assert again.goal_id == "ana/g2", "it does not ask the same question twice"

    ana.step(at("10:30"), [told("bea", "m2", "10:30", FOUND)])
    assert goal(ana, 1).status is GoalStatus.MET
    assert goal(ana, 2).status is GoalStatus.OPEN


def test_a_goal_about_the_same_subject_survives_the_other_one_closing(ana):
    learn = GoalRequest("learn how part-7 works", done_when=(Claim("part-7", "understood", True),))
    ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(GET_PART, learn))])
    ana.step(at("10:00"), [told("bea", "m1", "10:00", FOUND)])
    assert (goal(ana, 1).status, goal(ana, 2).status) == (GoalStatus.MET, GoalStatus.OPEN)


def test_a_closed_goal_reopens_if_its_evidence_was_wrong_but_not_if_the_world_moved_on(ana):
    ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(GET_PART,))])
    ana.step(at("10:00"), [told("bea", "m1", "10:00", FOUND)])
    ana.step(at("11:00"), [told("bea", "m2", "11:00", MISSING)])
    assert goal(ana).status is GoalStatus.MET

    ana.step(at("12:00"), [told("bea", "m3", "12:00", corrects=(SourceRef("bea", "m1"),))])
    assert (goal(ana).status, goal(ana).cause) == (GoalStatus.OPEN, "evidence retracted")


def test_a_goal_lapses_with_its_reason_and_returns_with_it(ana):
    request = GoalRequest("order more cable", because=(Claim("cable", "low", True),))
    ana.step(
        at("09:00"), [told("operator", "m1", "09:00", Claim("cable", "low", True), goals=(request,))]
    )
    ana.step(at("10:00"), [told("operator", "m2", "10:00", Claim("cable", "low", False))])
    assert (goal(ana).status, goal(ana).cause) == (
        GoalStatus.LAPSED,
        "no longer believed: cable low is True",
    )
    ana.step(at("11:00"), [told("operator", "m3", "11:00", Claim("cable", "low", True))])
    assert (goal(ana).status, goal(ana).cause) == (GoalStatus.OPEN, "reason restored")


def test_impossible_withdrawn_and_mistaken_requests_end_differently(ana):
    sold_out = Claim("part-7", "sold", "out")
    ana.step(
        at("09:00"),
        [
            ask_for(replace(GET_PART, impossible_when=(sold_out,)), id="g1"),
            ask_for(ASK_THURSDAY, id="g2"),
            ask_for(ASK_THURSDAY, id="g3"),
        ],
    )
    ana.step(
        at("10:00"),
        [
            told("shop", "m1", "10:00", sold_out),
            told("operator", "m2", "10:00", withdraws=("ana/g2",)),
            told("operator", "m3", "10:00", corrects=(SourceRef("operator", "g3"),)),
        ],
    )
    assert [goal(ana, n).status for n in (1, 2, 3)] == [
        GoalStatus.UNATTAINABLE,
        GoalStatus.WITHDRAWN,
        GoalStatus.LAPSED,
    ]
    [result] = ana.step(at("10:05"), [told("operator", "m4", "10:05", withdraws=("ana/g2",))]).received
    assert result.reasons == ("withdraws ana/g2, which is already withdrawn",)


@pytest.mark.parametrize(
    ("condition", "ignored", "wakes"),
    [
        (
            Mentions("Charger"),
            told("bea", "x1", "10:00", content="Lunch?", claims=()),
            told("bea", "x2", "11:00", content="Seen the charger?", claims=()),
        ),
        (
            Changes(Topic("part-7", "status")),
            told("bea", "x1", "10:00", Claim("part-8", "status", "found")),
            told("bea", "x2", "11:00", MISSING),
        ),
        (
            Holds(FOUND),
            told("bea", "x1", "10:00", MISSING),
            told("bea", "x2", "11:00", FOUND),
        ),
        (
            AllOf((After(at("10:30")), Mentions("charger"))),
            told("bea", "x1", "10:00", content="The charger again", claims=()),
            told("bea", "x2", "11:00", content="The charger!", claims=()),
        ),
    ],
)
def test_a_waiting_goal_wakes_only_on_its_own_condition(ana, condition, ignored, wakes):
    ana.step(at("09:00"), [ask_for(replace(ASK_THURSDAY, return_when=(condition,)))])
    assert not ana.step(at("10:00"), [ignored]).wakes
    [wake] = ana.step(at("11:00"), [wakes]).wakes
    assert (wake.goal_id, goal(ana).status) == ("ana/g1", GoalStatus.OPEN)


def test_a_cancellation_beats_a_reminder_that_comes_due_with_it(ana):
    reminder = replace(GET_PART, return_when=(After(at("14:00")),))
    ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(reminder,))])
    report = ana.step(at("14:00"), [told("bea", "m1", "13:59", FOUND)])
    assert [wake.result for wake in report.wakes] == ["suppressed: goal already met"]
    assert report.decision.kind is DecisionKind.WAIT
    assert ana.step(at("15:00")).wakes == (), "a timer fires once"


def test_a_repeating_reminder_missed_several_times_comes_back_once(ana):
    watered = Claim("plants", "watered", True)
    daily = GoalRequest(
        "water the plants",
        done_when=(watered,),
        return_when=(After(at("08:00"), every=timedelta(days=1)),),
    )
    ana.step(at("07:00"), [ask_for(daily, time="07:00")])
    ana.step(at("08:00"))
    ana.step(at("09:00"), [told("operator", "m1", "09:00", watered)])
    assert goal(ana).status is GoalStatus.MET

    report = ana.step(at("08:30", day=11))
    assert len(report.wakes) == 1
    assert (goal(ana).status, goal(ana).cause) == (GoalStatus.OPEN, "due, after missing 3")
    assert ana.step(at("08:31", day=11)).wakes == ()
    assert goal(ana).status is GoalStatus.OPEN, "last time's evidence does not count"

    ana.step(
        at("10:00", day=11), [told("operator", "m2", "10:00", watered, captured_at=at("10:00", 11))]
    )
    assert goal(ana).status is GoalStatus.MET


def test_a_goal_that_expired_in_a_gap_is_not_woken_by_a_later_timer(ana):
    request = replace(ASK_THURSDAY, expires_at=at("13:00"), return_when=(After(at("14:00")),))
    ana.step(at("09:00"), [ask_for(request)])
    ana.step(at("15:00"))
    assert (goal(ana).status, goal(ana).cause) == (GoalStatus.LAPSED, "expired")


def test_a_goal_that_makes_no_sense_is_refused(ana):
    bad = GoalRequest(
        " ",
        done_when=(FOUND, MISSING),
        options=(Option(Effect("")),),
        return_when=(After(at("09:00").replace(tzinfo=None), every=timedelta(0)), Mentions("")),
    )
    [result] = ana.step(at("09:00"), [ask_for(bad)]).received
    assert result.outcome is IntakeOutcome.REJECTED
    assert set(result.reasons) == {
        "a goal needs an aim",
        "makes two claims about part-7, status",
        "an option needs a kind of effect",
        "a repeating condition needs a positive interval",
        "a condition on a mention needs text",
        "times in a condition need a time zone",
    }
