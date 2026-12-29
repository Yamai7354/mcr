"""Does an individual speak up when it helps, and keep quiet when it does not?"""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta

import pytest
from garden import (
    ASKED,
    DESIGN,
    IDEA,
    SLOW_DRIP,
    SOLVED,
    START,
    UNSOLVED,
    ask,
    brainstorm,
    goal,
    path,
    said,
    start,
    thought,
    wedding,
)
from host import Host, profile, service

from mcr import (
    After,
    Answer,
    AnswerOutcome,
    BeliefStatus,
    Claim,
    DecisionKind,
    Develop,
    GoalRequest,
    GoalStatus,
    Holds,
    Instance,
    Option,
    Outcome,
    Phase,
    ProposalStatus,
    Receipt,
    SourceRef,
    StepError,
    StopCause,
    ThoughtForm,
    ThoughtRequest,
    ThoughtStatus,
    Topic,
    Work,
    WorkRequest,
    WorkStatus,
    run_opportunity,
)

MINUTE, HOUR, DAY = timedelta(minutes=1), timedelta(hours=1), timedelta(days=1)
WHO = {"executor": "chat", "authorized_by": "operator"}
CUE = START + HOUR


def finish(ana: Instance, now, outcome: Outcome = Outcome.DONE):
    """The host takes up the one offer and reports how it went."""
    [offer] = ana.step(now, may_offer=True).offers
    assert ana.claim(now, offer.id, **WHO).granted
    receipt = Receipt(offer.id, outcome, reported_by="chat")
    return ana.step(now + MINUTE, receipts=[receipt], may_offer=True)


def everything_said(ana: Instance) -> list[str]:
    return [p.effect.content for p in ana.audit.proposals if p.status is ProposalStatus.OFFERED]


# One idea, three endings


def test_the_useful_ending_offers_the_idea_once_and_leaves_the_goal_open():
    with start() as ana:
        brainstorm(ana)
        report = ask(ana, CUE, may_offer=True)
        [offer] = report.offers
        assert (offer.effect, offer.thought_id) == (IDEA, "ana/t1")
        assert ana.claim(CUE, offer.id, **WHO).granted
        receipt = Receipt(offer.id, Outcome.DONE, reported_by="chat")
        ana.step(CUE + MINUTE, receipts=[receipt], may_offer=True)
        assert thought(ana).stopped is StopCause.ANSWERED
        assert goal(ana).status is GoalStatus.OPEN, "being heard does not water a garden"
        for hours in range(2, 9):
            assert ask(ana, START + hours * HOUR, f"again{hours}", may_offer=True).offers == ()


def test_the_interruptive_ending_says_nothing():
    with start() as ana:
        brainstorm(ana)
        report = wedding(ana, CUE, may_offer=True)
        assert report.offers == () and ana.audit.proposals == ()
        assert thought(ana).stopped is StopCause.DISPLACED


def test_the_solved_ending_refuses_the_claim_and_closes_only_that_part():
    decided = Claim("watering", "is decided", True)
    part = GoalRequest("choose how to water it", done_when=(decided,))
    with start() as ana:
        goals = (DESIGN, part)
        ana.step(START, [said("rae", "r1", START, "Help me", UNSOLVED, goals=goals)])
        idea = replace(SLOW_DRIP, goal_id="ana/g2")
        ana.step(START, [said("rae", "r2", START, "This barrel leaks", thoughts=(idea,))])
        [offer] = ask(ana, CUE, may_offer=True).offers
        kit = said("kit", "k1", CUE, "Already done, I ordered drip hose", SOLVED, decided)
        ana.step(CUE, [kit])
        refused = ana.claim(CUE, offer.id, **WHO)
        assert not refused.granted
        assert thought(ana).stopped is StopCause.OBSOLETE
        assert [goal(ana, g).status for g in ("ana/g1", "ana/g2")] == ["open", "met"]


# Forming, wanting to say and saying are separate


def test_without_permission_to_speak_it_only_gets_ready():
    with start() as ana:
        brainstorm(ana)
        report = ask(ana, CUE)
        assert report.offers == ()
        assert [p.status for p in ana.audit.proposals] == [ProposalStatus.DRAFTED]
        [offer] = ana.step(CUE + MINUTE, may_offer=True).offers
        assert offer.effect == IDEA


def test_it_does_not_interrupt_and_asks_for_an_opening():
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE, effort=0)
        now = CUE + MINUTE
        lunch = said("kit", "k1", now, "Who wants lunch?", Claim("lunch", "is", "wanted"))
        report = ana.step(now, [lunch], may_offer=True)
        assert thought(ana).status is ThoughtStatus.DELIBERATING
        assert report.offers == ()
        decision = report.decision
        assert decision.kind is DecisionKind.WAIT
        assert "ana/t1 is withheld: it would interrupt: ana/o4" in decision.candidates[0].reason
        [request] = report.requests
        assert (request.about, request.wanted_from) == ("ana/t1", now + 10 * MINUTE)
        assert request.wants_to_offer
        [offer] = ana.step(request.wanted_from, may_offer=True).offers
        assert offer.effect == IDEA


@pytest.mark.parametrize("more", [{"scope": "kitchen"}, {"source": "ana"}])
def test_talk_elsewhere_and_its_own_notes_are_nothing_to_interrupt(more):
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE, effort=0)
        lunch = said("kit", "k1", CUE + MINUTE, "Lunch?", Claim("lunch", "is", "wanted"))
        report = ana.step(CUE + MINUTE, [replace(lunch, **more)], may_offer=True)
        assert [offer.effect for offer in report.offers] == [IDEA]


def test_an_idea_for_a_goal_that_is_put_off_goes_dormant_again():
    later = replace(DESIGN, options=(), return_when=(After(CUE), After(CUE + DAY)))
    with start() as ana:
        brainstorm(ana, goal=later)
        ask(ana, CUE - MINUTE)
        assert goal(ana).status is GoalStatus.WAITING
        assert thought(ana).stopped is StopCause.SCHEDULED
        assert ana.audit.proposals == ()


def test_an_offer_already_made_waits_while_the_talk_moves_on():
    with start() as ana:
        brainstorm(ana)
        [offer] = ask(ana, CUE, may_offer=True).offers
        now = CUE + MINUTE
        ana.step(now, [said("kit", "k1", now, "Lunch!", Claim("lunch", "is", "ready"))])
        refused = ana.claim(now, offer.id, **WHO)
        assert not refused.granted and "interrupt" in refused.reason


@pytest.mark.parametrize(
    "remark",
    [
        ("So: what if we copied the leaking barrel?", ()),
        ("Drips!", (Claim("idea", "is", "slow drip"),)),
    ],
)
def test_what_somebody_else_has_said_is_not_said_again(remark):
    words, claims = remark
    option = Option(IDEA, relies_on=(UNSOLVED,), contributes=(Claim("idea", "is", "slow drip"),))
    with start() as ana:
        brainstorm(ana, replace(SLOW_DRIP, suggests=option))
        ana.step(CUE, [said("kit", "k1", CUE, words, *claims)])
        assert ask(ana, CUE + MINUTE, may_offer=True).offers == ()
        assert (thought(ana).stopped, thought(ana).because) == (StopCause.OBSOLETE, "ana/o3")


def test_what_somebody_said_and_took_back_does_not_count():
    with start() as ana:
        brainstorm(ana)
        ana.step(CUE, [said("kit", "k1", CUE, "What if we copied the leaking barrel?")])
        back = said("kit", "k2", CUE, "Forget it", corrects=(SourceRef("kit", "k1"),))
        ana.step(CUE, [back])
        assert ask(ana, CUE + MINUTE, may_offer=True).offers[0].effect == IDEA


def test_one_idea_carried_out_leaves_room_for_another():
    other = replace(SLOW_DRIP, says="Rain", suggests=Option(replace(IDEA, content="A rain butt?")))
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE)
        finish(ana, CUE)
        now = CUE + HOUR
        ana.step(now, [said("rae", "r5", now, "Look, rain", thoughts=(other,))])
        [offer] = ask(ana, now + MINUTE, "r6", may_offer=True).offers
        assert offer.effect.content == "A rain butt?"


def test_an_offer_falls_with_the_thought_it_came_from():
    with start() as ana:
        brainstorm(ana)
        [offer] = ask(ana, CUE, may_offer=True).offers
        ana.step(CUE, [said("rae", "x", CUE, "Never mind", corrects=(SourceRef("rae", "r2"),))])
        refused = ana.claim(CUE, offer.id, **WHO)
        assert not refused.granted and "ana/t1 is settled" in refused.reason


def test_what_was_asked_for_comes_before_an_idea_of_its_own():
    asked_for = replace(IDEA, content="Use a hose")
    with start() as ana:
        brainstorm(ana, goal=replace(DESIGN, options=(Option(asked_for),)))
        [offer] = ask(ana, CUE, may_offer=True).offers
        assert (offer.effect, offer.thought_id) == (asked_for, "")


# What it learns from how it went


def test_a_rejected_idea_is_not_repeated_until_something_relevant_changes():
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE)
        finish(ana, CUE, Outcome.REJECTED)
        assert thought(ana).stopped is StopCause.ACCEPTED
        assert goal(ana).status is GoalStatus.OPEN
        before = thought(ana)
        for days in range(1, 30):
            assert ask(ana, CUE + days * DAY, f"d{days}", may_offer=True).offers == ()
        still = said("kit", "same", CUE + 29 * DAY, "Still undecided", UNSOLVED)
        ana.step(CUE + 29 * DAY, [still])
        assert ask(ana, CUE + 29 * DAY, "d30", may_offer=True).offers == ()
        assert thought(ana) == before, "saying no is final until something changes"
        later = CUE + 30 * DAY
        dry = Claim("garden", "is watered", False)
        ana.step(later, [said("rae", "dry", later, "Everything is dry", dry)], may_offer=True)
        [offer] = ask(ana, later + MINUTE, "r9", may_offer=True).offers
        assert offer.effect == IDEA


def test_a_failed_attempt_is_a_new_proposal_that_names_the_earlier_one():
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE)
        assert finish(ana, CUE, Outcome.FAILED).offers == ()
        assert thought(ana).stopped is StopCause.INTERRUPTED
        report = ask(ana, CUE + HOUR, "r4", may_offer=True)
        [offer] = report.offers
        assert offer.id == "ana/p2"
        assert "Tried before in ana/p1, which failed" in report.decision.reason


def test_an_unknown_outcome_is_never_tried_again_until_it_is_settled():
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE)
        finish(ana, CUE, Outcome.UNKNOWN)
        for hours in range(2, 40, 3):
            assert ask(ana, START + hours * HOUR, f"h{hours}", may_offer=True).offers == ()
        assert goal(ana).status is GoalStatus.OPEN
        receipt = Receipt("ana/p1", Outcome.DONE, reported_by="chat")
        ana.step(START + 40 * HOUR, receipts=[receipt])
        assert thought(ana).stopped is StopCause.ANSWERED


# Working out what to say


class Writer:
    """Stands in for a text model. Keeps what it was asked."""

    def __init__(self, reply: Callable[[Work], object]) -> None:
        self.reply = reply
        self.asked: list[Work] = []

    def ask(self, work: Work) -> Answer:
        self.asked.append(work)
        reply = self.reply(work)
        if isinstance(reply, AnswerOutcome):
            return Answer(work.id, reply)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Answer(work.id, AnswerOutcome.OK, text=text)


DELIBERATION, REFLECTION = "thinking.deliberation", "thinking.reflection"
BUDGET = "[budget]\ninference_calls = 4\n"
WRITES = BUDGET + service("generate")
VAGUE = replace(SLOW_DRIP, suggests=None)
WORDS = "What if it dripped slowly, like the barrel?"


def talk(ana: Instance, writer: Writer, now, *inputs, **more):
    return run_opportunity(ana, writer, now, inputs, may_offer=True, **more)


def cue(now, number="r3"):
    return said("rae", number, now, "How do we water it slowly?", ASKED)


def test_a_thought_is_put_into_words_only_when_it_could_help_and_then_offered():
    writer = Writer(lambda work: f"Sure!\n```json\n{json.dumps({'say': WORDS})}\n```")
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        talk(ana, writer, CUE, said("rae", "w1", CUE, "Rain at the wedding"))
        assert writer.asked == [], "no money is spent on what is beside the point"
        reports = talk(ana, writer, CUE + MINUTE, cue(CUE + MINUTE))
        [offer] = reports[-1].offers
        assert (offer.effect.content, offer.effect.affects) == (WORDS, "rae")
        [work] = writer.asked
        assert work.request.about == "ana/t1"
        assert "How do we water it slowly?" in work.request.prompt
        assert [r.topic for r in offer.relies_on] == [UNSOLVED.topic, ASKED.topic]


def test_deciding_that_it_is_not_worth_saying_is_recorded_and_not_paid_for_twice():
    writer = Writer(lambda work: {"say": "", "why": "they know this"})
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        talk(ana, writer, CUE, cue(CUE))
        assert thought(ana).stopped is StopCause.INTERRUPTED
        assert thought(ana).why == "not worth saying: they know this"
        for minutes in range(1, 6):
            talk(ana, writer, CUE + minutes * MINUTE)
        assert len(writer.asked) == 1


def test_a_new_cue_makes_it_a_new_question():
    writer = Writer(lambda work: {"say": "", "why": "not now"})
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        talk(ana, writer, CUE, cue(CUE))
        again = said("rae", "r4", CUE + HOUR, "So, the watering: any ideas?", ASKED)
        talk(ana, writer, CUE + HOUR, again)
        assert len(writer.asked) == 2


def test_no_words_are_sought_for_a_goal_that_is_no_longer_open():
    writer = Writer(lambda work: {"say": WORDS})
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE, replace(DESIGN, done_when=(ASKED,)))
        talk(ana, writer, CUE, cue(CUE))
        assert writer.asked == []


def test_a_private_thought_stays_private_whatever_a_module_says_about_it():
    def asks(context):
        if context.step == 1:
            context.questions.append(WorkRequest("generate", "Hm?", about="ana/t1"))

    host = Host()
    host.module("a.asks", Phase.MAINTAIN, services=["generate"], on_run=asks)
    cloud = '[permissions]\ncloud = ["generate"]\n' + BUDGET
    cloud += service("generate", "cloud", endpoint="https://example.org/v1")
    ana = host.start(profile("a.asks", extra=cloud))
    secret = ThoughtRequest(ThoughtForm.STATEMENT, says="Hush")
    ana.step(START, [said("rae", "s", START, "", UNSOLVED, thoughts=(secret,), stays_local=True)])
    assert ana.step(START + MINUTE).questions == ()
    assert "ana/t1 must stay" in ana.audit.work[-1].reason


def test_a_module_cannot_replace_what_a_thought_already_suggests():
    def meddles(context):
        if context.step == 2:
            context.thoughts.append(Develop("ana/t1", Option(IDEA), "better"))

    host = Host()
    host.module("a.meddles", Phase.THINK, on_run=meddles)
    ana = host.start(profile("a.meddles"))
    with pytest.raises(StepError):
        brainstorm(ana)


@pytest.mark.parametrize("private", ["r2", "r3"])
def test_private_words_are_not_sent_to_the_cloud(private):
    cloud = '[permissions]\ncloud = ["generate"]\n' + BUDGET
    cloud += service("generate", "cloud", endpoint="https://example.org/v1")
    barrel = said("rae", "r2", START, "It leaks", thoughts=(VAGUE,), stays_local=private == "r2")
    with start(DELIBERATION, extra=cloud) as ana:
        ana.step(START, [said("rae", "r1", START, "Help me", UNSOLVED, goals=(DESIGN,))])
        ana.step(START, [barrel])
        words = said("rae", "r3", CUE, "How should the garden get its water?")
        report = ana.step(CUE, [replace(words, stays_local=private == "r3")])
        assert report.questions == ()
        ana.step(CUE + MINUTE)
        assert "must stay on this machine" in thought(ana).why


def test_an_answer_that_comes_after_the_matter_is_solved_is_not_used():
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        [work] = ask(ana, CUE).questions
        kit = said("kit", "k1", CUE, "I ordered drip hose", SOLVED)
        ana.step(CUE, [kit])
        answer = Answer(work.id, AnswerOutcome.OK, text=json.dumps({"say": WORDS}))
        report = ana.step(CUE + MINUTE, answers=[answer], may_offer=True)
        assert not report.answers[0].used
        assert report.offers == () and ana.audit.proposals == ()


def test_a_question_about_a_thought_that_has_ended_is_never_sent():
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        assert ask(ana, CUE, inference_calls=0).questions == ()
        lunch = said("rae", "x", CUE, "Never mind", corrects=(SourceRef("rae", "r2"),))
        assert ana.step(CUE + MINUTE, [lunch]).questions == ()
        assert ana.audit.work[-1].status is WorkStatus.DROPPED


def test_without_permission_for_the_cloud_the_thought_is_blocked_and_says_so():
    cloud = BUDGET + service("generate", "cloud", endpoint="https://example.org/v1")
    with start(DELIBERATION, extra=cloud) as ana:
        brainstorm(ana, VAGUE)
        ask(ana, CUE)
        ana.step(CUE + MINUTE)
        blocked = thought(ana)
        assert blocked.stopped is StopCause.NO_PERMISSION
        assert "may not send" in blocked.why
        ana.step(CUE + 2 * MINUTE)
        assert thought(ana) == blocked


@pytest.mark.parametrize("reply", ["no idea", {"say": 3}, {"say": "x" * 501}])
def test_an_unusable_answer_leads_to_silence_with_the_reason(reply):
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        reports = talk(ana, Writer(lambda work: reply), CUE, cue(CUE))
        assert reports[-1].offers == ()
        assert "unusable" in thought(ana).why


def test_a_service_that_is_down_is_tried_again_later_and_less_and_less_often():
    writer = Writer(lambda work: AnswerOutcome.UNAVAILABLE)
    with start(DELIBERATION, extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        talk(ana, writer, CUE, cue(CUE))
        for minutes in range(1, 61):
            talk(ana, writer, CUE + minutes * MINUTE)
        assert len(writer.asked) == 4  # at 0, 5, 15 and 35 minutes


def test_without_the_module_the_thought_waits_and_says_what_is_missing():
    with start() as ana:
        brainstorm(ana, VAGUE)
        ask(ana, CUE, may_offer=True)
        assert thought(ana).stopped is StopCause.UNDEVELOPED


# Reflection

KIT_SHOPS = Claim("milk", "comes on", "monday")
KIT_POST = Claim("post", "is collected by", "kit")
KIT_KEYS = Claim("spare key", "is with", "kit")
WALL = Claim("wall", "is", "brick")
LEFT = "Kit still lives here"


def live_with_kit(ana: Instance) -> None:
    """Four things believed for weeks. Two of them change, for no reason anyone gives."""
    for n, claim in enumerate((KIT_SHOPS, KIT_POST, KIT_KEYS, WALL)):
        ana.step(START, [said("rae", f"b{n}", START, "", claim)])
    ana.step(START + 20 * DAY)


def surprise(ana: Instance, writer: Writer, day: int, claim: Claim, number: str):
    now = START + day * DAY
    return run_opportunity(ana, writer, now, [said("rae", number, now, "", claim)])


NO_MILK, NO_POST = replace(KIT_SHOPS, value="never"), replace(KIT_POST, value="nobody")


def premise(work: Work) -> dict:
    [line] = [x for x in work.request.prompt.splitlines() if "spare key" in x]
    return {"assumption": LEFT, "rests_on_it": [line[2 : line.index(":")]]}


def belief(ana: Instance, claim: Claim):
    return [b for b in ana.audit.beliefs if b.topic == claim.topic][-1]


def test_reflection_reopens_only_what_shared_the_unstated_assumption():
    writer = Writer(premise)
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, writer, 21, NO_MILK, "s1")
        assert writer.asked == [], "one surprise is not a pattern"
        reports = surprise(ana, writer, 22, NO_POST, "s2")
        assert len(writer.asked) == 1
        idea = thought(ana)
        assert (idea.request.says, idea.request.imagined) == (LEFT, True)
        assert belief(ana, KIT_KEYS).status is BeliefStatus.IN_QUESTION
        assert belief(ana, KIT_KEYS).value == "kit", "in question is not the same as false"
        assert belief(ana, KIT_KEYS).because == "ana/t1"
        assert belief(ana, WALL).status is BeliefStatus.HELD
        notes = []
        for day in range(22, 30):
            notes += ana.step(START + day * DAY).notes if day > 22 else reports[-1].notes
        assert len(writer.asked) == 1, "the same question is not asked again"
        assert sum(n["what"] == "reflected" for n in notes) == 1


def test_a_guess_is_no_news():
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, Writer(premise), 21, NO_MILK, "s1")
        surprise(ana, Writer(premise), 22, NO_POST, "s2")
        now = START + 23 * DAY
        ana.step(now, [said("rae", "n1", now, "", replace(KIT_KEYS, tentative=True))])
        assert belief(ana, KIT_KEYS).status is BeliefStatus.IN_QUESTION


def test_a_hunch_about_something_private_is_private():
    doubt = ThoughtRequest(ThoughtForm.STATEMENT, says=LEFT, doubts=(KIT_KEYS.topic,))
    with start() as ana:
        ana.step(START, [said("rae", "k", START, "", KIT_KEYS, stays_local=True)])
        ana.step(START, [said("rae", "d", START, "", thoughts=(doubt,))])
        assert thought(ana).stays_local


def test_the_same_words_about_another_belief_are_another_hunch():
    hunches = tuple(
        ThoughtRequest(ThoughtForm.STATEMENT, says=LEFT, doubts=(c.topic,))
        for c in (KIT_KEYS, KIT_POST)
    )
    with start() as ana:
        live_with_kit(ana)
        now = START + 21 * DAY
        ana.step(now, [said("rae", "d", now, "", thoughts=hunches)])
        assert belief(ana, KIT_KEYS).status is BeliefStatus.IN_QUESTION
        assert belief(ana, KIT_POST).status is BeliefStatus.IN_QUESTION


def test_what_is_long_past_is_no_recent_surprise():
    writer = Writer(premise)
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, writer, 21, NO_MILK, "s1")
        surprise(ana, writer, 60, NO_POST, "s2")
        assert writer.asked == []


def test_what_was_barely_settled_was_never_expected():
    writer = Writer(premise)
    cat = Claim("cat", "sleeps in", "the shed")
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, writer, 20, cat, "c1")
        surprise(ana, writer, 21, replace(cat, value="the hall"), "c2")
        surprise(ana, writer, 22, NO_POST, "s2")
        assert writer.asked == []


def test_each_belief_is_settled_by_its_own_news():
    hunch = ThoughtRequest(
        ThoughtForm.STATEMENT, says=LEFT, doubts=(KIT_KEYS.topic, KIT_POST.topic)
    )
    with start() as ana:
        live_with_kit(ana)
        now = START + 21 * DAY
        ana.step(now, [said("rae", "d", now, "", thoughts=(hunch,))])
        ana.step(now + HOUR, [said("rae", "n", now + HOUR, "", KIT_KEYS)])
        assert belief(ana, KIT_KEYS).status is BeliefStatus.HELD
        assert belief(ana, KIT_POST).status is BeliefStatus.IN_QUESTION
        assert thought(ana).status is ThoughtStatus.DORMANT


@pytest.mark.parametrize("value", ["kit", "rae"])
def test_news_settles_the_question_either_way(value):
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, Writer(premise), 21, NO_MILK, "s1")
        surprise(ana, Writer(premise), 22, NO_POST, "s2")
        now = START + 23 * DAY
        news = replace(KIT_KEYS, value=value)
        ana.step(now, [said("rae", "n1", now, "", news)])
        assert (belief(ana, KIT_KEYS).status, belief(ana, KIT_KEYS).value) == ("held", value)
        assert thought(ana).stopped is StopCause.ANSWERED
        fix = said("rae", "n2", now + DAY, "", corrects=(SourceRef("rae", "n1"),))
        ana.step(now + DAY, [fix])
        assert belief(ana, KIT_KEYS).status is BeliefStatus.IN_QUESTION, "back to not knowing"


def test_when_a_surprise_was_a_mistake_the_hunch_is_withdrawn_and_the_belief_restored():
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, Writer(premise), 21, NO_MILK, "s1")
        surprise(ana, Writer(premise), 22, NO_POST, "s2")
        now = START + 23 * DAY
        ana.step(now, [said("rae", "fix", now, "", corrects=(SourceRef("rae", "s2"),))])
        assert thought(ana).stopped is StopCause.OBSOLETE
        assert belief(ana, KIT_KEYS).status is BeliefStatus.HELD


def test_a_reflection_that_comes_too_late_is_dropped_and_the_question_put_again():
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        surprise(ana, Writer(premise), 21, NO_MILK, "s1")
        now = START + 22 * DAY
        [work] = ana.step(now, [said("rae", "s2", now, "", NO_POST)]).questions
        news = said("rae", "n1", now, "", replace(KIT_KEYS, value="rae"))
        ana.step(now, [news])
        answer = Answer(work.id, AnswerOutcome.OK, text=json.dumps(premise(work)))
        report = ana.step(now + MINUTE, answers=[answer])
        assert not report.answers[0].used
        assert ana.audit.thoughts == ()


def test_changes_that_a_record_already_connects_are_left_to_ordinary_revision():
    writer = Writer(premise)
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        now = START + 21 * DAY
        both = said("rae", "s1", now, "Kit moved out", NO_MILK, NO_POST)
        run_opportunity(ana, writer, now, [both])
        assert writer.asked == []


def test_what_keeps_changing_surprises_nobody():
    writer = Writer(premise)
    with start(REFLECTION, extra=WRITES) as ana:
        live_with_kit(ana)
        for day in range(38, 50, 3):
            surprise(ana, writer, day, replace(KIT_SHOPS, value=day), f"m{day}")
        surprise(ana, writer, 50, NO_POST, "s2")
        assert writer.asked == []


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ("hm", "the answer was unusable"),
        ({"assumption": "", "rests_on_it": []}, "no shared assumption was found"),
        ({"assumption": LEFT, "rests_on_it": ["b9"]}, "it named something that was not shown"),
        ({"assumption": LEFT, "rests_on_it": []}, "nothing else rests on it"),
        ({"assumption": LEFT, "rests_on_it": ["b1", "b2"]}, "it would put more than 1 beliefs"),
    ],
)
def test_a_reflection_that_finds_nothing_usable_changes_nothing_and_says_why(reply, why):
    only_one = WRITES + f'\n[settings."{REFLECTION}"]\nmost = 1'
    with start(REFLECTION, extra=only_one) as ana:
        live_with_kit(ana)
        surprise(ana, Writer(lambda w: reply), 21, NO_MILK, "s1")
        reports = surprise(ana, Writer(lambda w: reply), 22, NO_POST, "s2")
        [note] = [n for r in reports for n in r.notes if n["what"] == "reflected"]
        assert note["nothing_because"].startswith(why)
        assert ana.audit.thoughts == ()
        assert belief(ana, KIT_KEYS).status is BeliefStatus.HELD


def test_a_belief_in_question_holds_up_action_and_is_asked_about():
    fetch = GoalRequest(
        "fetch the key",
        options=(Option(replace(IDEA, content="Kit, the key?"), relies_on=(KIT_KEYS,)),),
        return_when=(Holds(Claim("door", "is", "stuck")),),
    )
    doubt = ThoughtRequest(ThoughtForm.STATEMENT, says=LEFT, doubts=(KIT_KEYS.topic,))
    with start() as ana:
        live_with_kit(ana)
        now = START + 21 * DAY
        stuck = Claim("door", "is", "stuck")
        ana.step(now, [said("rae", "g", now, "", goals=(fetch,), thoughts=(doubt,))])
        report = ana.step(now + HOUR, [said("rae", "d", now + HOUR, "", stuck)], may_offer=True)
        [offer] = report.offers
        assert offer.effect.content == "Is spare key is with still kit?"
        assert offer.effect.affects == "rae"


def test_doubting_what_nobody_believes_is_refused():
    doubt = ThoughtRequest(ThoughtForm.STATEMENT, says="Hm", doubts=(Topic("moon", "is"),))
    with start() as ana:
        [result] = ana.step(START, [said("rae", "d", START, "Hm", thoughts=(doubt,))]).received
        assert result.reasons == ("a thought doubts moon is, about which nothing is believed",)


def test_the_path_of_the_useful_idea_can_be_read_back():
    with start() as ana:
        brainstorm(ana)
        ask(ana, CUE)
        finish(ana, CUE)
        assert path(ana) == [
            "candidate",
            "attended",
            "dormant",
            "candidate",
            "attended",
            "deliberating",
            "settled",
        ]
