"""Do plain words reach beliefs in time to stop a stale action, and can a misreading be undone?

The recorded answers are what the local decision model said to these messages on 2026-12-23.
"""

import pytest
from host import Host, at, profile, service, told
from test_goals import GET_PART, MISSING, goal

from mcr import (
    BUILT_IN,
    Answer,
    AnswerOutcome,
    BeliefStatus,
    Chosen,
    Claim,
    DecisionKind,
    GoalRequest,
    GoalStatus,
    Instance,
    SourceRef,
    Topic,
    WorkRequest,
    WorkStatus,
    replay,
    run_opportunity,
)

PART = Topic("part-7", "status")
IS_FOUND = "It states that it is now found"
MAYBE_FOUND = "It states that it may be found, and the speaker is unsure"
IS_MISSING = "It states that it is now missing"
OTHER = "It states something else about it that is not listed here"
NOTHING = "It does not state this. It asks, requests, supposes, or is about something else"
RECORDED = {
    "Bea found it": (IS_FOUND, 0.99),
    "I think I might have seen part-7 in the van": (MAYBE_FOUND, 0.93),
    "Lunch at one?": (NOTHING, 0.98),
    "part-7 is broken, it snapped in half": (OTHER, 0.88),
    "Still can't find that part anywhere": (IS_MISSING, 0.74),
}


class Recorded:
    """An inference service that repeats recorded answers. It can also fail."""

    def __init__(self, answers=RECORDED, failure=None):
        self.answers = answers
        self.failure = failure
        self.asked = []

    def ask(self, work):
        self.asked.append(work)
        if self.failure:
            return Answer(work.id, self.failure)
        message = work.request.prompt.splitlines()[-1]
        means, confidence = next(a for text, a in self.answers.items() if f'"{text}"' in message)
        chosen = tuple(
            Chosen(question.id, choice.id, confidence)
            for question in work.request.questions
            for choice in question.choices
            if choice.means == means
        )
        return Answer(work.id, AnswerOutcome.OK, chosen=chosen)


def reader(*tables, calls=4):
    extra = "\n".join([f"[budget]\ninference_calls = {calls}", *(tables or [service("decide")])])
    return Host(BUILT_IN).resolve(profile("perception.interpretation", extra=extra))


@pytest.fixture
def ana():
    """Operator has said the part is missing and asked for it, and an order is on offer."""
    with Instance(reader()) as instance:
        structured = told("operator", "m1", "09:00", MISSING, goals=(GET_PART,))
        [report] = run_opportunity(instance, Recorded(), at("09:00"), [structured], may_offer=True)
        assert [offer.id for offer in report.offers] == ["ana/p1"]
        yield instance


def says(text, id="m1", time="10:00", **more):
    return told("bea", id, time, content=text, **more)


def hear(instance, text, service=None, time="10:00", **more):
    """Give the instance plain words and let it read them. Returns the last step's report."""
    message = says(text, time=time, **more)
    return run_opportunity(instance, service or Recorded(), at(time), [message], may_offer=True)[-1]


def order(instance, time="10:30"):
    return instance.claim(at(time), "ana/p1", executor="shop-bot", authorized_by="operator")


def test_plain_words_replace_the_belief_and_stop_the_stale_action(ana):
    hear(ana, "Bea found it")
    belief = ana.audit.history(PART)[-1]
    assert (belief.value, belief.status) == ("found", BeliefStatus.HELD)
    assert goal(ana).status is GoalStatus.MET
    assert not order(ana).granted
    reading = ana.audit.observations[-1].input
    assert (reading.source, reading.interprets) == (
        "perception.interpretation",
        (SourceRef("bea", "m1"),),
    )
    assert replay(ana.trace, reader()).difference is None


def test_a_finished_matter_can_come_undone_in_plain_words(ana):
    hear(ana, "Bea found it")
    gone = Recorded({"It's gone again": (IS_MISSING, 0.9)})
    hear(ana, "It's gone again", gone, time="11:00", id="m2")
    assert ana.audit.history(PART)[-1].value == "missing"


def test_words_block_the_action_from_the_moment_they_arrive(ana):
    assert ana.step(at("10:00"), [says("Bea found it")], may_offer=True).offers == ()
    result = order(ana)
    assert (result.granted, result.reason) == (False, "blocked: unread input: ana/o2")


@pytest.mark.parametrize("outcome", [AnswerOutcome.UNAVAILABLE, AnswerOutcome.MALFORMED])
def test_without_a_working_reader_words_stay_unread_and_are_reported(ana, outcome):
    report = hear(ana, "Bea found it", Recorded(failure=outcome))
    assert [(u.observation_id, u.reason) for u in report.unread] == [
        ("ana/o2", f"ana/w1 is failed: {outcome}")
    ]
    assert report.offers == ()
    assert not order(ana).granted


def test_a_failed_reading_is_tried_again_after_a_growing_wait(ana):
    down = Recorded(failure=AnswerOutcome.UNAVAILABLE)
    hear(ana, "Bea found it", down)
    for time in ("10:04", "10:05", "10:14", "10:15"):
        run_opportunity(ana, down, at(time))
    assert [work.at for work in ana.audit.work if work.status is WorkStatus.FAILED] == [
        at("10:00"),
        at("10:05"),
        at("10:15"),
    ]
    run_opportunity(ana, Recorded(), at("10:35"))
    assert ana.audit.history(PART)[-1].value == "found"


def test_irrelevant_words_change_nothing_and_release_the_action(ana):
    report = hear(ana, "Lunch at one?")
    assert (report.unread, len(ana.audit.history(PART))) == ((), 1)
    assert order(ana).granted


def test_an_unsure_speaker_raises_doubt_and_is_asked_by_name(ana):
    report = hear(ana, "I think I might have seen part-7 in the van")
    belief = ana.audit.history(PART)[-1]
    assert (belief.value, belief.status) == ("missing", BeliefStatus.IN_QUESTION)
    assert report.decision.kind is DecisionKind.ASK
    assert report.offers[-1].effect.affects == "bea"
    assert not order(ana).granted


def test_a_hesitant_model_only_raises_doubt_and_its_silence_is_not_trusted(ana):
    hear(ana, "Bea found it", Recorded({"Bea found it": (IS_FOUND, 0.45)}))
    assert ana.audit.history(PART)[-1].status is BeliefStatus.IN_QUESTION
    report = hear(ana, "Hm", Recorded({"Hm": (NOTHING, 0.45)}), time="10:10", id="m2")
    assert [unread.observation_id for unread in report.unread] == ["ana/o4"]


def test_a_statement_outside_the_known_values_stays_unread_and_is_asked_once(ana):
    service = Recorded()
    report = hear(ana, "part-7 is broken, it snapped in half", service)
    assert report.unread[0].reason == "the answer to ana/w1 did not settle what it says"
    run_opportunity(ana, service, at("10:20"))
    assert len(service.asked) == 1
    assert not order(ana).granted


def test_confirming_what_is_believed_does_not_disturb_the_action(ana):
    hear(ana, "Still can't find that part anywhere")
    assert order(ana).granted


def test_correcting_a_misreading_keeps_the_words_and_changes_the_conclusion(ana):
    hear(ana, "Lunch at one?", Recorded({"Lunch at one?": (IS_FOUND, 0.9)}))
    assert ana.audit.history(PART)[-1].value == "found"
    misread = ana.audit.observations[-1].input.ref
    service = Recorded()

    fix = told("operator", "m2", "11:00", corrects=(misread,))
    report = run_opportunity(ana, service, at("11:00"), [fix])[-1]
    assert ana.audit.history(PART)[-1].value == "missing"
    assert ana.audit.observations[1].input.content == "Lunch at one?"
    assert report.unread[0].reason == "it was misread and needs a new reading"
    assert service.asked == [], "asking again would repeat the mistake"

    words = SourceRef("bea", "m1")
    better = told("operator", "m3", "11:05", claims=(), interprets=(words,))
    assert ana.step(at("11:05"), [better]).unread == ()
    assert ana.audit.history(PART)[-1].value == "missing"


def test_taking_back_the_words_takes_back_what_was_read_into_them(ana):
    hear(ana, "Bea found it")
    taken_back = told("bea", "m2", "11:00", corrects=(SourceRef("bea", "m1"),))
    report = ana.step(at("11:00"), [taken_back])
    belief = ana.audit.history(PART)[-1]
    assert (belief.value, report.unread) == ("missing", ())


def test_words_taken_back_before_anyone_read_them_stop_blocking(ana):
    ana.step(at("10:00"), [says("Bea found it")])
    taken_back = told("bea", "m2", "10:01", corrects=(SourceRef("bea", "m1"),))
    assert ana.step(at("10:01"), [taken_back], may_offer=True).unread == ()
    assert order(ana).granted


def test_a_belief_that_changed_meanwhile_makes_the_question_be_asked_again(ana):
    service = Recorded()
    [question] = ana.step(at("10:00"), [says("Bea found it")]).questions
    late = service.ask(question)
    news = told("cy", "m1", "10:01", Claim("part-7", "status", "sold"))
    [again] = ana.step(at("10:01"), [news], answers=[late]).questions
    assert "the status of part-7 is sold" in again.request.prompt
    ana.step(at("10:02"), answers=[service.ask(again)])
    assert ana.audit.unread == frozenset()
    assert ana.audit.history(PART)[-1].value == "sold", "cy's news is more recent"


def test_nothing_is_asked_when_words_could_change_nothing():
    service = Recorded()
    with Instance(reader()) as fresh:
        report = hear(fresh, "Bea found it", service)
    assert (report.unread, service.asked) == ((), [])


def test_reading_goes_before_any_other_thinking():
    host = Host(BUILT_IN)
    musing = WorkRequest("generate", "What is a shelf?", deadline=at("09:00"))

    def muse(context):
        if context.step == 1:
            context.questions.append(musing)

    host.module("a.thinks", services=["generate"], on_run=muse)
    extra = "[budget]\ninference_calls = 1\n" + service("decide") + "\n" + service("generate")
    with host.start(profile("a.thinks", "perception.interpretation", extra=extra)) as ana:
        ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING)], inference_calls=0)
        [first] = ana.step(at("10:00"), [says("Bea found it")]).questions
        [second] = ana.step(at("10:01")).questions
    assert (first.requested_by, second.requested_by) == ("perception.interpretation", "a.thinks")


def test_one_message_is_checked_against_everything_tracked():
    lock_up = GoalRequest("lock up", done_when=(Claim("door", "locked", True),))
    recorded = Recorded({"Lunch at one?": (NOTHING, 0.9)})
    with Instance(reader()) as ana:
        ana.step(at("09:00"), [told("operator", "g", "09:00", goals=(lock_up, GET_PART))])
        hear(ana, "Lunch at one?", recorded)
    [asked] = recorded.asked
    topics = [question.choices[0].claim.topic for question in asked.request.questions]
    assert topics == [Topic("door", "locked"), PART]


def test_private_words_are_never_sent_to_a_cloud_reader():
    cloud = service("decide", "cloud"), '[permissions]\ncloud = ["decide"]'
    recorded = Recorded()
    with Instance(reader(*cloud)) as ana:
        run_opportunity(ana, recorded, at("09:00"), [told("operator", "m1", "09:00", MISSING)])
        report = hear(ana, "Bea found it", recorded, stays_local=True)
        assert recorded.asked == []
        assert report.unread[0].reason == (
            "ana/w1 is blocked: permission: ana/o2 must stay on this machine"
        )


def test_what_is_read_into_private_words_is_private_too(ana):
    hear(ana, "Bea found it", stays_local=True)
    assert [belief.stays_local for belief in ana.audit.history(PART)] == [False, True]


def test_a_restored_mind_asks_again_about_words_it_was_waiting_on():
    with Instance(reader()) as first:
        first.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, goals=(GET_PART,))])
        first.step(at("10:00"), [says("Bea found it")])
        saved = first.snapshot()
    with Instance.restore(reader(), saved) as second:
        run_opportunity(second, Recorded(), at("10:01"))
        assert second.audit.history(PART)[-1].value == "found"
