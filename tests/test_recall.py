"""Does the right thing come to mind, does the decision use it, and are those told apart?"""

from dataclasses import replace
from datetime import timedelta

import pytest
from host import Host, at, profile, service, told
from workshop import (
    DELIVERIES,
    DOOR,
    EVERYTHING,
    LOCKED,
    MODULES,
    OPEN,
    live_through,
    memory,
    workdays,
)
from workshop import morning as a_morning

from mcr import (
    BUILT_IN,
    Answer,
    AnswerOutcome,
    Claim,
    Effect,
    GoalRequest,
    Instance,
    Option,
    Phase,
    ProposalStatus,
    Recall,
    RecordType,
    SourceRef,
    StepError,
    Topic,
    parse_profile,
    replay,
    resolve,
)

SIDE = Option(Effect("walk", "to the side door", affects="ana"), relies_on=(OPEN,))
FRONT = Option(Effect("walk", "to the front door", affects="ana"))
GET_IN = GoalRequest("get in", options=(SIDE, FRONT))
CUED = (*MODULES, "recall.cued")
SECOND_FRIDAY = 18


def start(*modules, extra="", **settings) -> Instance:
    text = profile(*modules, extra="\n".join([memory(**settings), extra]))
    return Instance(resolve(parse_profile(text), BUILT_IN))


def on_a_friday(*modules, deliveries=True, **settings):
    """Weeks later, on another Friday, Ana wants to get in. She has not tried the door yet."""
    ana = start(*modules, **settings)
    live_through(ana, workdays(SECOND_FRIDAY))
    if not deliveries:
        moved = told("cy", "m1", "18:00", Claim("friday", "deliveries", False))
        ana.step(at("18:00", 18), [_at(moved, 18, "18:00")])
    today = a_morning(SECOND_FRIDAY, goals=(GET_IN,))
    return ana, ana.step(today.captured_at, [today], may_offer=True)


def _at(item, day, time):
    return replace(item, captured_at=at(time, day))


def ids(report, included=True):
    return [r.record_id for r in report.recalled if r.included == included]


def test_a_remembered_exception_reverses_the_choice():
    ana, report = on_a_friday(*CUED, settled=4)
    (exception,) = [r for r in report.recalled if r.record_id == "ana/o5"]
    assert (exception.included, exception.evidence, exception.standing) == (True, 1, "superseded")
    assert "exception" in exception.routes
    assert "ana/k1" in ids(report)
    assert report.offers[0].effect == FRONT.effect
    assert report.decision.reason == (
        "best available option, because ana/o5 went differently when today weekday was friday "
        "and friday deliveries was True, as now"
    )
    assert ana.audit.history(OPEN.topic)[-1].value == "open", "recall must not change a belief"


def test_without_recall_the_same_memory_leads_to_the_usual_door():
    ana, report = on_a_friday(*MODULES, settled=4)
    assert "ana/o5" in {h.record_id for h in ana.audit.holdings}, "it was there to be found"
    assert report.recalled == ()
    assert report.offers[0].effect == SIDE.effect


def test_an_exception_found_but_left_out_of_the_context_does_not_count():
    _, report = on_a_friday(*CUED, settled=4, context=1)
    assert len(ids(report)) == 1
    left_out = [r for r in report.recalled if not r.included]
    reasons = {"over the limit of 1", "over the limit of 1, and ana/k1 stands for it", "too weak"}
    assert {r.left_out for r in left_out} <= reasons
    assert "ana/o5" in {r.record_id for r in left_out}
    assert report.offers[0].effect == SIDE.effect


def test_an_exception_whose_circumstances_no_longer_hold_is_recalled_and_not_followed():
    _, report = on_a_friday(*CUED, settled=4, deliveries=False)
    assert "ana/o5" in ids(report)
    assert report.offers[0].effect == SIDE.effect


def test_correcting_the_circumstances_stops_the_plan_that_rested_on_them():
    ana, report = on_a_friday(*CUED, settled=4)
    offered = report.offers[0]
    moved = _at(told("cy", "m2", "09:30", Claim("friday", "deliveries", False)), 19, "09:30")
    refused = ana.claim(
        at("09:30", 19), offered.id, executor="legs", authorized_by="operator", inputs=[moved]
    )
    assert not refused.granted
    assert ana.audit.proposals[-1].status is ProposalStatus.OBSOLETE
    report = ana.step(at("09:31", 19), may_offer=True)
    assert report.offers[-1].effect == SIDE.effect


def test_door_open_today_overrides_old_exception():
    ana, _ = on_a_friday(*CUED, settled=4)
    looked = _at(told("ana", "look", "09:30", OPEN), 19, "09:30")
    report = ana.step(at("09:30", 19), [looked], may_offer=True)
    assert "ana/o5" in ids(report)
    assert [p.effect for p in report.offers] == [SIDE.effect]


def test_an_earlier_plan_is_dropped_when_an_exception_comes_to_mind():
    ana = start(*CUED, settled=20)
    live_through(ana, workdays(SECOND_FRIDAY))
    thursday = a_morning(17, OPEN, goals=(GET_IN,), scope="workshop")
    thursday = replace(thursday, source_id="evening", captured_at=at("18:00", 18))
    report = ana.step(thursday.captured_at, [thursday], may_offer=True)
    assert report.offers[0].effect == SIDE.effect
    friday = a_morning(18)
    report = ana.step(friday.captured_at, [friday], may_offer=True)
    assert [p.effect for p in report.offers] == [FRONT.effect]
    assert "ana/o5 went differently" in ana.audit.proposals[-3].reason


KEY = Topic("shed key", "place")


def test_a_corrected_claim_is_retrieved_and_the_current_one_is_used():
    def look(place):
        return Option(Effect("look", place, affects="ana"), relies_on=(Claim(*KEY, place),))

    goal = GoalRequest("get the shed key", options=(look("drawer"), look("hook")))
    with start("recall.cued") as ana:
        ana.step(at("09:00"), [told("bea", "m1", "09:00", Claim(*KEY, "drawer"))])
        fixed = told("bea", "m2", "09:10", Claim(*KEY, "hook"), corrects=(SourceRef("bea", "m1"),))
        ana.step(at("09:10"), [fixed])
        report = ana.step(at("09:20"), [told("cy", "m3", "09:20", goals=(goal,))], may_offer=True)

    found = {r.record_id: (r.standing, r.evidence) for r in report.recalled if r.included}
    assert found["ana/o1"] == ("corrected", 0)
    assert found["ana/o2"] == ("current", 1)
    assert report.offers[0].effect.content == "hook"


def test_the_context_is_limited_ranked_and_every_exclusion_has_a_reason():
    things = [told("bea", f"m{n}", "08:00", Claim("cup", f"part {n}", "here")) for n in range(9)]
    with start("recall.cued", context=4) as ana:
        report = ana.step(at("09:00"), [*things, told("cy", "q", "09:00", content="The cup?")])
    activations = [r.activation for r in report.recalled]
    assert activations == sorted(activations, reverse=True)
    assert [r.included for r in report.recalled] == [True] * 4 + [False] * (len(activations) - 4)
    assert {r.left_out for r in report.recalled if not r.included} == {"over the limit of 4"}
    assert all(r.routes and r.cues for r in report.recalled)


def test_recalling_something_again_and_again_adds_no_evidence():
    ana, first = on_a_friday(*CUED, settled=4)
    before = ana.audit
    for minute in range(1, 11):
        last = ana.step(at(f"09:{minute:02}", 19))
    after = ana.audit
    evidence = {r.record_id: r.evidence for r in first.recalled}
    again = {r.record_id: r.evidence for r in last.recalled}
    assert {"ana/o5", "ana/k1"} <= again.keys() <= evidence.keys()
    assert all(evidence[id_] == count for id_, count in again.items())
    assert (after.beliefs, after.patterns) == (before.beliefs, before.patterns)


SPREAD = (*CUED, "relations.links", "recall.spreading")


def test_spreading_reaches_what_no_cue_names_and_can_be_turned_off():
    ana, with_links = on_a_friday(*SPREAD, context=50)
    deliveries = ana.audit.history(DELIVERIES.topic)[-1].id
    (found,) = [r for r in with_links.recalled if r.record_id == deliveries]
    assert found.routes == ("spread",)
    _, without = on_a_friday(*CUED, context=50)
    assert deliveries not in [r.record_id for r in without.recalled]


@pytest.mark.parametrize("hops", [1, 3, 12])
def test_activation_only_shrinks_as_it_spreads_even_around_loops(hops):
    seen = {}
    host = Host()
    host.specs = tuple(BUILT_IN)
    host.module(
        "z.looks",
        Phase.APPRAISE,
        reads=EVERYTHING,
        on_run=lambda context: seen.update(suggested=context.view.suggested),
    )
    extra = f'[budget]\neffort = 5000\n[settings."recall.spreading"]\nhops = {hops}'
    with host.start(profile(*SPREAD, "z.looks", extra=extra)) as ana:
        live_through(ana, workdays(9))
    start: dict[str, float] = {}
    spread: dict[str, float] = {}
    for recall in seen["suggested"]:
        if recall.route == "spread":
            spread[recall.cue] = spread.get(recall.cue, 0) + recall.activation
        else:
            start[recall.record_id] = max(start.get(recall.record_id, 0), recall.activation)
    assert spread
    assert all(total < start[origin] for origin, total in spread.items())


def alike(*modules, extra=""):
    """Ana hears something and is later asked about it in partly different words."""
    ana = start("recall.cued", *modules, extra=extra)
    heard = ["The kiln door sticks when it is cold", "Lunch is at noon", "Bring a coat tomorrow"]
    inputs = [told("bea", f"m{n}", "08:00", content=t, claims=()) for n, t in enumerate(heard)]
    ana.step(at("08:00"), inputs)
    return ana, told("cy", "q", "09:00", content="Why is the kiln door stuck?", claims=())


def test_words_in_common_bring_something_to_mind_only_with_a_similarity_module():
    def routes(*modules):
        ana, question = alike(*modules)
        report = ana.step(at("09:00"), [question])
        return {r.record_id: r.routes for r in report.recalled}

    assert "similar" in routes("similarity.lexical")["ana/o1"]
    assert "similar" not in routes("similarity.lexical")["ana/o2"]
    assert not any("similar" in found for found in routes().values())


VECTORS = {"kiln": (1.0, 0.0), "Lunch": (0.0, 1.0), "coat": (0.0, 1.0)}


def vector(work, outcome=AnswerOutcome.OK):
    numbers = next(v for word, v in VECTORS.items() if word in work.request.prompt)
    if outcome is not AnswerOutcome.OK:
        return Answer(work.id, outcome)
    return Answer(work.id, outcome, numbers=numbers, model="test-1")


EMBED = service("embed") + "\n[budget]\ninference_calls = 9"


def test_an_embedding_that_arrives_later_still_answers_the_question_that_needed_it():
    ana, question = alike("similarity.embedding", extra=EMBED)
    waiting = [vector(w) for w in ana.audit.work if w.status == "sent"]
    asked = ana.step(at("09:00"), [question], answers=waiting)
    (unknown,) = [r for r in asked.recalled if r.record_id == "ana/o4"]
    assert (unknown.problem, unknown.routes) == ("not compared yet", ("recent",))
    report = ana.step(at("09:01"), answers=[vector(w) for w in asked.questions])
    found = {r.record_id: r.routes for r in report.recalled}
    assert "similar" in found["ana/o1"]
    assert "similar" not in found.get("ana/o2", ())
    assert replay(ana.trace, ana._resolved).difference is None


def test_when_embeddings_are_down_nothing_else_pretends_to_be_them():
    ana, question = alike("similarity.embedding", extra=EMBED)
    down = [vector(w, AnswerOutcome.UNAVAILABLE) for w in ana.audit.work if w.status == "sent"]
    report = ana.step(at("09:00"), [question], answers=down)
    assert not any("similar" in r.routes for r in report.recalled)
    # The service is back, and what was missed is asked for again.
    report = ana.step(at("09:10"))
    assert {w.request.about for w in report.questions} == {"ana/o1", "ana/o2", "ana/o3"}


@pytest.mark.parametrize(
    ("suggestion", "complaint"),
    [
        (Recall("bea/o1", 0.5, "guess", "ana/o1"), "bea/o1 is not within reach"),
        (Recall("ana/o1", 1.5, "guess", "ana/o1"), "is not from -0.5 to 1"),
    ],
)
def test_a_module_can_only_recall_what_this_individual_can_reach(suggestion, complaint):
    host = Host()
    host.module("a.recalls", Phase.RECALL, on_run=lambda c: c.recalled.append(suggestion))
    with (
        host.start(profile("a.recalls")) as ana,
        pytest.raises(StepError) as caught,
    ):
        ana.step(at("09:00"), [told("bea", "m1", "09:00", OPEN)])
    assert complaint in str(caught.value.__cause__)


def test_several_routes_to_one_record_help_each_other_and_never_pass_one():
    def recalls(*activations):
        host = Host()
        found = [Recall("ana/o1", a, f"route {n}", "ana/o1") for n, a in enumerate(activations)]
        host.module("a.recalls", Phase.RECALL, on_run=lambda c: c.recalled.extend(found))
        with host.start(profile("a.recalls")) as ana:
            return ana.step(at("09:00"), [told("bea", "m1", "09:00", OPEN)]).recalled[0].activation

    assert recalls(0.5) < recalls(0.5, 0.5) < recalls(0.5, 0.5, 0.9) < 1


def test_only_the_recall_phase_may_bring_something_to_mind():
    host = Host()
    late = Recall("ana/o1", 0.5, "guess", "ana/o1")
    host.module("a.late", Phase.THINK, on_run=lambda c: c.recalled.append(late))
    with host.start(profile("a.late")) as ana, pytest.raises(StepError) as caught:
        ana.step(at("09:00"), [told("bea", "m1", "09:00", OPEN)])
    assert "only the recall phase" in str(caught.value.__cause__)


def test_what_a_module_provides_reaches_only_those_that_declared_it():
    seen = {}
    host = Host()
    host.module("a.gives", provides=["map"], on_run=lambda c: c.provided.update(map="M"))
    host.module("b.takes", uses=["map"], on_run=lambda c: seen.update(b=dict(c.given)))
    host.module("c.asks_nothing", on_run=lambda c: seen.update(c=dict(c.given)))
    host.module("d.oversteps", on_run=lambda c: c.provided.update(map="M"))
    with host.start(profile("a.gives", "b.takes", "c.asks_nothing")) as ana:
        ana.step(at("09:00"))
    assert seen == {"b": {"map": "M"}, "c": {}}
    with host.start(profile("d.oversteps")) as ana, pytest.raises(StepError) as caught:
        ana.step(at("09:00"))
    assert "did not declare that it provides map" in str(caught.value.__cause__)


def test_waiting_for_an_embedding_is_not_given_as_the_reason_words_are_unread():
    ana = start("similarity.embedding", extra=service("embed"))
    report = ana.step(at("09:00"), [told("bea", "m1", "09:00", content="It moved.")])
    assert ana.audit.work, "the embedding was asked for"
    assert [u.reason for u in report.unread] == ["nobody has read it"]


def test_a_history_with_recall_replays_exactly():
    ana, _ = on_a_friday(*SPREAD, "similarity.lexical", settled=4)
    ana.step(
        at("09:30", 19) + timedelta(days=2), [_at(told("ana", "x", "09:30", LOCKED), 21, "09:00")]
    )
    assert replay(ana.trace, ana._resolved).difference is None


def test_links_reach_only_what_can_still_be_brought_to_mind():
    host, seen = Host(specs=tuple(BUILT_IN)), []

    def look(context):
        ends = {end for others in context.given["links"].values() for end in others}
        goals = {goal.id for goal in context.view.goals}
        seen.append({id_ for id_ in ends - goals if not context.view.can_recall(id_)})

    host.module("z.looks", Phase.RECALL, requires=["links"], reads=set(RecordType), on_run=look)
    names = ("memory.consolidation", "relations.links", "z.looks")
    with host.start(profile(*names, extra=memory(settled=4))) as ana:
        live_through(ana, workdays(20))
        held = {h.record_id for h in ana.audit.holdings}
        support = {id_ for pattern in ana.audit.patterns for id_ in pattern.support}
        assert support - held, "some of the evidence is out of reach"
    assert seen
    assert not any(seen)


def test_days_a_pattern_stands_for_cannot_crowd_out_the_one_that_was_different():
    host = Host(specs=tuple(BUILT_IN))
    dry = Claim("shed", "dry", True)

    def suggest(context):
        """Everything comes to mind strongly, except the odd day."""
        ids = [o.id for o in context.view.observations] + [p.id for p in context.view.patterns]
        for id_ in filter(context.view.can_recall, ids):
            strength = 0.3 if id_ == "ana/o5" else 0.9
            context.recalled.append(Recall(id_, strength, "test", ids[0]))

    host.module("a.suggests", Phase.RECALL, reads=set(RecordType), on_run=suggest)
    settings = memory(settled=6, context=4)
    with host.start(profile("memory.consolidation", "a.suggests", extra=settings)) as ana:
        for n in (n for n in range(19) if n % 7 < 5):
            day = a_morning(n, LOCKED if n == 4 else OPEN, dry)
            report = ana.step(day.captured_at, [day])
        patterns = {p.topic: p for p in ana.audit.patterns}
    assert "ana/o5" in {u.observation_id for u in patterns[DOOR].unlike}
    assert "ana/o5" in patterns[dry.topic].support, "ordinary in one way, different in another"
    left_out = [r for r in report.recalled if "stands for it" in r.left_out]
    assert left_out
    assert left_out[0].activation == 0.9
    assert "ana/o5" in ids(report)


@pytest.mark.parametrize("field", [(), ("field.latent",)])
def test_after_months_of_ordinary_days_the_exception_is_still_there_for_the_same_effort(field):
    def on_day(day):
        with start(*SPREAD, "similarity.lexical", *field) as ana:
            live_through(ana, workdays(day))
            today = a_morning(day, goals=(GoalRequest("get in", options=(SIDE, FRONT)),))
            report = ana.step(today.captured_at, [today], may_offer=True)
            left_out = {r.left_out for r in report.recalled if r.record_id != "ana/o5"}
            return report.offers[0].effect, report.effort_used, left_out

    effect, effort, left_out = on_day(123)
    assert effect == FRONT.effect
    assert any("stands for it" in reason for reason in left_out)
    assert effort == on_day(60)[1], "a longer history must not use up the step"
