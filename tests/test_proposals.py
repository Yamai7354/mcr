"""Can stale or uncertain work ever be carried out, or carried out twice?"""

from dataclasses import replace

import pytest
from host import FakeExecutor, Host, at, profile, told
from test_goals import ASK_THURSDAY, FOUND, GET_PART, MISSING, ask_for

from mcr import (
    CaughtBy,
    Claim,
    DecisionKind,
    Effect,
    GoalRequest,
    GoalStatus,
    Option,
    Outcome,
    ProposalStatus,
    Receipt,
    ReceiptOutcome,
    SourceRef,
)

CLAIM = {"executor": "shop-bot", "authorized_by": "operator"}


@pytest.fixture
def ana():
    with Host().start(profile()) as instance:
        yield instance


def proposal(instance, number=1):
    return [p for p in instance.audit.proposals if p.number == number][-1]


def offer_order(ana, request=GET_PART):
    """One step that ends with an order offered as ana/p1."""
    message = told("operator", "m1", "09:00", MISSING, goals=(request,))
    [offered] = ana.step(at("09:00"), [message], may_offer=True).offers
    return offered


def test_a_correction_stops_the_stale_order_and_leaves_unrelated_work_alone(ana):
    offer_order(ana)
    ana.step(at("09:01"), [ask_for(ASK_THURSDAY, time="09:01")], may_offer=True)
    report = ana.step(at("10:00"), [told("bea", "m2", "10:00", FOUND)], may_offer=True)

    stopped = proposal(ana, 1)
    assert (stopped.status, stopped.caught_by) == (ProposalStatus.OBSOLETE, CaughtBy.PROPAGATION)
    assert [p.id for p in report.offers] == ["ana/p2"]

    refused = ana.claim(at("10:01"), "ana/p1", **CLAIM)
    assert (refused.granted, refused.reason) == (
        False,
        "obsolete: goal ana/g1 is met: completion evidence held",
    )
    assert ana.claim(at("10:01"), "ana/p2", **CLAIM).granted


def test_news_that_arrives_with_the_claim_is_caught_by_the_final_check(ana):
    offer_order(ana)
    result = ana.claim(at("10:00"), "ana/p1", **CLAIM, inputs=[told("bea", "m2", "09:59", FOUND)])
    assert not result.granted
    assert proposal(ana).caught_by is CaughtBy.FINAL_CHECK


def test_a_better_option_replaces_a_pending_one_and_is_credited_to_cognition(ana):
    borrow = Option(Effect("ask to borrow", "part-7"), relies_on=(Claim("bea", "has spare", True),))
    offer_order(ana, replace(GET_PART, options=(borrow, *GET_PART.options)))
    news = told("bea", "m2", "09:30", Claim("bea", "has spare", True))
    report = ana.step(at("09:30"), [news], may_offer=True)

    assert report.decision.kind is DecisionKind.REVISE
    assert (proposal(ana, 1).status, proposal(ana, 1).caught_by) == (
        ProposalStatus.OBSOLETE,
        CaughtBy.COGNITION,
    )
    assert [p.effect for p in report.offers] == [borrow.effect]


def test_thinking_without_permission_to_offer_only_drafts(ana):
    message = told("operator", "m1", "09:00", MISSING, goals=(GET_PART,))
    assert ana.step(at("09:00"), [message]).offers == ()
    assert proposal(ana).status is ProposalStatus.DRAFTED
    assert not ana.claim(at("09:01"), "ana/p1", **CLAIM).granted
    [offered] = ana.step(at("09:02"), may_offer=True).offers
    assert offered.id == "ana/p1"


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        ({**CLAIM, "authorized_by": ""}, "nobody authorized it"),
        ({**CLAIM, "executor": ""}, "no executor was named"),
        (CLAIM, "needs the host to confirm: shop is open"),
    ],
)
def test_a_claim_missing_what_it_needs_is_blocked_and_can_be_offered_again(ana, claim, reason):
    option = replace(GET_PART.options[0], needs_confirmed=("shop is open",))
    offer_order(ana, replace(GET_PART, options=(option,)))
    refused = ana.claim(at("09:10"), "ana/p1", **claim)
    assert (refused.granted, refused.reason) == (False, reason)
    assert proposal(ana).status is ProposalStatus.BLOCKED

    [offered] = ana.step(at("09:20"), may_offer=True).offers
    assert offered.id == "ana/p1"
    assert ana.claim(at("09:21"), "ana/p1", **CLAIM, confirmed=["shop is open"]).granted


def test_unread_words_in_the_same_scope_hold_the_order_until_they_are_read(ana):
    offer_order(ana)
    ana.step(at("09:30"), [told("cy", "m1", "09:30", content="Nice weather", scope="garden")])
    assert proposal(ana).status is ProposalStatus.OFFERED

    ana.step(at("10:00"), [told("bea", "m2", "10:00", content="I found it!")], may_offer=True)
    assert (proposal(ana).status, proposal(ana).reason) == (
        ProposalStatus.BLOCKED,
        "unread input: ana/o3",
    )
    reading = told("host", "r1", "10:05", FOUND, interprets=(SourceRef("bea", "m2"),))
    ana.step(at("10:05"), [reading], may_offer=True)
    assert proposal(ana).status is ProposalStatus.OBSOLETE
    assert ana.audit.observations[-1].about == at("10:00"), "the reading is about when it was said"


def test_doubt_about_a_premise_holds_the_order_and_certainty_releases_it(ana):
    offer_order(ana)
    maybe = Claim("part-7", "status", "found", tentative=True)
    ana.step(at("10:00"), [told("bea", "m2", "10:00", maybe)], may_offer=True)
    assert (proposal(ana).status, proposal(ana).reason) == (
        ProposalStatus.BLOCKED,
        "part-7 status is in question",
    )
    report = ana.step(at("10:30"), [told("bea", "m3", "10:30", MISSING)], may_offer=True)
    assert [p.id for p in report.offers] == ["ana/p1"]
    assert proposal(ana, 2).status is ProposalStatus.OBSOLETE, "the question is no longer needed"


def test_more_evidence_for_the_same_belief_does_not_disturb_the_order(ana):
    offer_order(ana)
    ana.step(at("10:00"), [told("bea", "m2", "10:00", MISSING)])
    assert proposal(ana).status is ProposalStatus.OFFERED


def test_a_lost_receipt_means_unknown_and_nothing_is_tried_again(ana):
    executor = FakeExecutor(ana)
    offer_order(ana)
    first, _ = executor.carry_out("09:10", "ana/p1", lose_receipt=True, expect_by=at("09:30"))
    second, _ = executor.carry_out("09:11", "ana/p1")
    assert (first.granted, second.granted) == (True, False)

    for time in ("09:30", "09:40", "12:00"):
        report = ana.step(at(time), may_offer=True)
        assert (report.offers, report.decision.reason) == ((), "nothing useful to do now")
    assert proposal(ana).status is ProposalStatus.UNKNOWN
    assert ana.trace.entries[-1]["without_receipt"] == [
        {"proposal": "ana/p1", "executor": "shop-bot", "status": "unknown", "receipt": None}
    ]

    late = Receipt("ana/p1", Outcome.DONE, reported_by="operator", evidence="order 88 exists")
    [result] = ana.step(at("13:00"), receipts=[late], may_offer=True).receipts
    assert result.outcome is ReceiptOutcome.ACCEPTED
    assert (proposal(ana).id, proposal(ana).status) == ("ana/p1", ProposalStatus.DONE)
    assert executor.done == ["ana/p1"]
    assert len({p.id for p in ana.audit.proposals}) == 1


def test_a_receipt_delivered_twice_counts_once_and_cannot_be_rewritten(ana):
    executor = FakeExecutor(ana)
    offer_order(ana)
    _, [receipt] = executor.carry_out("09:10", "ana/p1")
    failed = replace(receipt, outcome=Outcome.FAILED)
    outcomes = [
        ana.step(at(f"09:2{n}"), receipts=[r]).receipts[0].outcome
        for n, r in enumerate([receipt, receipt, failed])
    ]
    assert outcomes == [ReceiptOutcome.ACCEPTED, ReceiptOutcome.DUPLICATE, ReceiptOutcome.REFUSED]
    assert proposal(ana).status is ProposalStatus.DONE


def test_doing_the_work_does_not_itself_prove_the_goal_is_met(ana):
    executor = FakeExecutor(ana)
    offer_order(ana)
    _, receipts = executor.carry_out("09:10", "ana/p1")
    report = ana.step(at("09:20"), receipts=receipts, may_offer=True)
    assert ana.audit.goals[-1].status is GoalStatus.OPEN
    assert report.decision.candidates[0].reason == "done, waiting for evidence that it worked"


def test_a_goal_with_no_completion_evidence_is_met_by_acting(ana):
    ana.step(at("09:00"), [ask_for(ASK_THURSDAY)], may_offer=True)
    _, receipts = FakeExecutor(ana).carry_out("09:10", "ana/p1")
    ana.step(at("09:20"), receipts=receipts)
    assert (ana.audit.goals[-1].status, ana.audit.goals[-1].evidence) == (
        GoalStatus.MET,
        (("ana/p1",),),
    )


@pytest.mark.parametrize("outcome", [Outcome.REJECTED, Outcome.FAILED])
def test_a_refused_option_is_not_repeated_and_the_next_one_is_tried(ana, outcome):
    borrow = Option(Effect("ask to borrow", "part-7"))
    offer_order(ana, replace(GET_PART, options=(*GET_PART.options, borrow)))
    ana.claim(at("09:10"), "ana/p1", **CLAIM)
    report = ana.step(
        at("09:20"), receipts=[Receipt("ana/p1", outcome, "shop-bot")], may_offer=True
    )
    assert report.decision.kind is DecisionKind.REVISE
    assert [p.effect for p in report.offers] == [borrow.effect]


def test_a_host_that_acts_without_claiming_is_believed_and_the_lapse_is_recorded(ana):
    offer_order(ana)
    ana.step(at("09:10"), receipts=[Receipt("ana/p1", Outcome.DONE, "shop-bot")])
    assert proposal(ana).status is ProposalStatus.DONE
    assert "without a claim" in proposal(ana).reason


def test_the_trace_names_who_proposed_acted_was_affected_and_reported(ana):
    call = Option(Effect("call", "about the part", affects="bea"))
    ana.step(at("09:00"), [ask_for(GoalRequest("tell Bea", options=(call,)))], may_offer=True)
    ana.claim(at("09:10"), "ana/p1", executor="phone", authorized_by="operator")
    ana.step(at("09:20"), receipts=[Receipt("ana/p1", Outcome.DONE, reported_by="cy")])

    last = ana.trace.changes("ana/p1")[-1]
    roles = (last["proposer"], last["executor"], last["effect"]["affects"], last["narrator"])
    assert roles == ("ana", "phone", "bea", "cy")
    assert last["authorized_by"] == "operator"
