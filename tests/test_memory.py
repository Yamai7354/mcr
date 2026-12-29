"""Can an individual forget without the system losing track, and is every loss accounted for?"""

from datetime import timedelta

import pytest
from host import Host, at, profile, told
from workshop import (
    DELIVERIES,
    DOOR,
    EVERYTHING,
    LOCKED,
    MODULES,
    OPEN,
    live_through,
    memory,
    morning,
    start,
    workdays,
)

from mcr import (
    BUILT_IN,
    After,
    Claim,
    Effect,
    Generalize,
    GoalRequest,
    GoalStatus,
    Hold,
    Instance,
    LetGo,
    Mentions,
    Option,
    Phase,
    ProposalStatus,
    Role,
    Snapshot,
    SourceRef,
    Space,
    StepError,
    replay,
)


def looking(seen: dict, **settings):
    """A host with one module that only looks, so nothing but time and capacity acts."""
    host = Host()

    def look(context):
        seen["view"] = context.view
        for request in seen.pop("ask", ()):
            context.memory.append(request)

    host.module("a.looks", Phase.RECALL, reads=EVERYTHING, remembers=True, on_run=look)
    return host.start(profile("a.looks", extra=memory(**settings)))


def test_one_episode_from_arrival_to_exception_while_ordinary_days_are_compressed():
    with start(settled=4, sensory=1) as ana:
        live_through(ana, workdays(17))
        audit = ana.audit
        pattern = audit.patterns[-1]
        rare = next(o for o in audit.observations if LOCKED in o.input.claims)
        held = {h.record_id for h in audit.holdings}

        assert (pattern.topic, pattern.value) == (DOOR, "open")
        (exception,) = pattern.unlike
        assert (exception.observation_id, exception.value) == (rare.id, "locked")
        assert exception.when == (Claim("today", "weekday", "friday"), DELIVERIES)
        assert rare.id in held

        gone = [leaving for leaving in audit.leavings if leaving.disposition == "carried"]
        assert gone
        assert {leaving.carrier for leaving in gone} == {pattern.id}
        assert all(leaving.record_id in pattern.support for leaving in gone)
        assert gone[0].loses == ("today weekday was monday", "the exact words")
        assert audit.backlog == ()
        assert len(audit.observations) == len(workdays(17)), "the audit must lose nothing"

        # Deliveries move. What happened that Friday stays as it was.
        moved = morning(17, Claim("friday", "deliveries", False))
        ana.step(moved.captured_at, [moved])
        assert ana.audit.history(DELIVERIES.topic)[-1].value is False
        assert ana.audit.observations[rare.number - 1] == rare
        assert ana.audit.patterns[-1].unlike == (exception,)


def test_the_source_of_an_exception_can_still_be_reached():
    seen = {}
    host = Host()
    host.specs = tuple(BUILT_IN)
    host.module(
        "z.looks",
        Phase.RECALL,
        reads=EVERYTHING,
        on_run=lambda context: seen.update(view=context.view),
    )
    with host.start(profile(*MODULES, "z.looks", extra=memory(settled=4, sensory=1))) as ana:
        live_through(ana, workdays(17))
    view = seen["view"]
    source = view.observation(view.pattern(DOOR).unlike[0].observation_id)
    assert (source.input.source, source.about) == ("ana", at("09:00", 5))
    assert view.observation("ana/o1") is None


def test_correcting_an_ordinary_day_revises_the_pattern_and_can_be_undone():
    with start() as ana:
        live_through(ana, workdays(9))
        before = ana.audit.patterns[-1]
        when = at("12:00", 9)
        wrong = told("ana", "fix", "09:00", captured_at=when, corrects=(SourceRef("ana", "day 0"),))
        ana.step(when, [wrong])
        after = ana.audit.patterns[-1]
        assert set(before.support) - set(after.support) == {"ana/o1"}
        assert after.set_aside == ("ana/o1",)

        undo = told("ana", "undo", "09:00", captured_at=when, corrects=(SourceRef("ana", "fix"),))
        ana.step(when, [undo])
        assert ana.audit.patterns[-1].support == before.support


@pytest.mark.parametrize(
    ("bad", "complaint"),
    [
        (told("bea", "m3", "09:03", Claim(*DOOR, "open", tentative=True)), "only tentative"),
        (told("bea", "m3", "09:03", Claim("kettle", "state", "hot")), "says nothing about"),
        (
            told("bea", "m3", "09:03", OPEN, corrects=(SourceRef("bea", "m1"),)),
            "ana/o1 was corrected",
        ),
    ],
)
def test_uncertain_or_corrected_evidence_never_becomes_a_pattern(bad, complaint):
    seen = {}
    with looking(seen) as ana:
        ana.step(at("09:05"), [told("bea", "m1", "09:01", OPEN), told("bea", "m2", "09:02", OPEN)])
        seen["ask"] = [Generalize(DOOR, "open", ("ana/o1", "ana/o2", "ana/o3"), "a guess")]
        with pytest.raises(StepError) as caught:
            ana.step(at("09:06"), [bad])
        assert complaint in str(caught.value.__cause__)
        assert ana.audit.patterns == ()


@pytest.mark.parametrize(
    ("request_", "complaint"),
    [
        (Hold("bea/o1", Space.WORKING, "mine now"), "bea/o1 is not within reach"),
        (LetGo("ana/o2", "covered", carrier="ana/b2"), "ana/b2 does not carry ana/o2"),
        (LetGo("ana/g1", "too hard"), "is a goal"),
    ],
)
def test_a_module_cannot_reach_another_actor_or_invent_a_carrier_or_drop_a_goal(
    request_, complaint
):
    seen = {}
    with looking(seen) as ana:
        kettle = Claim("kettle", "state", "hot")
        goal = GoalRequest("lock up")
        ana.step(
            at("09:05"),
            [
                told("bea", "m1", "09:01", OPEN, goals=(goal,)),
                told("bea", "m2", "09:02", OPEN),
                told("bea", "m3", "09:03", kettle),
            ],
        )
        seen["ask"] = [request_]
        with pytest.raises(StepError) as caught:
            ana.step(at("09:06"))
        assert complaint in str(caught.value.__cause__)


def test_an_exception_cannot_be_let_go_while_its_pattern_is_in_mind():
    seen = {}
    with looking(seen) as ana:
        ana.step(at("09:00", 8), workdays(6))
        ids = tuple(o.id for o in ana.audit.observations)
        seen["ask"] = [Generalize(DOOR, "open", ids, "looks usual")]
        ana.step(at("09:00", 8))
        seen["ask"] = [LetGo("ana/o5", "just one day")]
        with pytest.raises(StepError) as caught:
            ana.step(at("09:00", 8))
        assert "ana/o5 is an exception to ana/k1" in str(caught.value.__cause__)


def test_one_long_gap_fades_exactly_as_much_as_many_short_ones():
    def leavings(stops: list[int]):
        with looking({}, half_life_days=1) as ana:
            ana.step(at("09:00"), [told("bea", "m1", "08:00", OPEN, content="It's open")])
            for days in stops:
                ana.step(at("09:00") + timedelta(days=days))
            return [(x.record_id, x.disposition, x.at, x.loses) for x in ana.audit.leavings]

    assert leavings([20]) == leavings([1, 2, 3, 4, 4, 5, 9, 20])
    assert {record for record, *_ in leavings([20])} == {"ana/o1", "ana/b1"}


def test_the_exact_words_fade_before_what_they_meant():
    seen = {}
    with looking(seen, half_life_days=20, sensory=1) as ana:
        ana.step(at("09:00"), [told("bea", "m1", "08:00", OPEN, content="Side door's open!")])
        later = at("09:00") + timedelta(days=15)
        ana.step(later, [told("bea", "m2", "09:00", captured_at=later, content="Hi", claims=())])
    old = seen["view"].observation("ana/o1")
    assert old.input.content == ""
    assert old.input.claims == (OPEN,)
    assert ana.audit.observations[0].input.content == "Side door's open!"


def test_working_and_staged_memory_hold_only_so_much():
    seen = {}
    with looking(seen, working=2, staged=1) as ana:
        things = [Claim(name, "state", "here") for name in ("cup", "pen", "saw", "key")]
        ana.step(at("09:00"), [told("bea", f"m{n}", "08:00", c) for n, c in enumerate(things)])
        ids = [o.id for o in ana.audit.observations]
        seen["ask"] = [Hold(id_, Space.WORKING, "in use") for id_ in ids[:3]]
        seen["ask"] += [Hold(ids[0], Space.STAGED, "odd"), Hold(ids[3], Space.STAGED, "odd")]
        ana.step(at("09:01"))
        spaces = {h.record_id: h.space for h in ana.audit.holdings if h.record_id in ids}
    assert spaces == {
        ids[0]: Space.SETTLED,
        ids[1]: Space.WORKING,
        ids[2]: Space.WORKING,
        ids[3]: Space.STAGED,
    }
    assert ana.audit.leavings == (), "losing a special place is not leaving memory"


def test_without_consolidation_what_is_lost_counts_as_backlog():
    with start("memory.working", settled=2) as ana:
        live_through(ana, workdays(5))
        assert {x.disposition for x in ana.audit.leavings} == {"deferred"}
        assert [x.record_id for x in ana.audit.backlog] == ["ana/o1", "ana/o2", "ana/o3"]


def test_every_role_of_memory_is_a_place_or_a_view():
    seen = {}
    host = Host()
    host.specs = tuple(BUILT_IN)
    host.module(
        "z.looks",
        Phase.MAINTAIN,
        reads=EVERYTHING,
        on_run=lambda context: seen.update({r: context.view.role(r) for r in Role}),
    )
    call = GoalRequest("ask why", because=(OPEN,), return_when=(After(at("09:00", 30)),))
    get_in = GoalRequest("get in", because=(LOCKED,))
    with host.start(profile(*MODULES, "z.looks", extra=memory(sensory=2))) as ana:
        live_through(ana, workdays(4))
        friday = morning(4, LOCKED, DELIVERIES, goals=(get_in,))
        ana.step(friday.captured_at, [friday])
        bea = told("bea", "m1", "10:00", captured_at=at("10:00", 5), content="Hi", goals=(call,))
        ana.step(at("10:00", 5), [bea])

    door = ana.audit.history(DOOR)[-1].id
    assert seen[Role.SENSORY] == ("ana/o5", "ana/o6")
    assert set(seen[Role.WORKING]) == {"ana/g1", door}
    assert set(seen[Role.EPISODIC]) == {f"ana/o{n}" for n in range(1, 7)}
    assert {door, "ana/k1"} <= set(seen[Role.SEMANTIC])
    assert "ana/g1" in seen[Role.PROSPECTIVE]
    assert set(seen[Role.AUTOBIOGRAPHICAL]) == {f"ana/o{n}" for n in range(1, 6)}
    assert seen[Role.PROCEDURAL] == ()  # nothing learned yet


def test_what_contradicts_the_usual_is_staged_until_a_pattern_accounts_for_it():
    with start("memory.interstitial") as ana:
        live_through(ana, workdays(9))
        (staged,) = [h for h in ana.audit.holdings if h.space is Space.STAGED]
        assert (staged.record_id, staged.why) == (
            "ana/o5",
            "side door state was locked, usually open",
        )
    with start("memory.interstitial", "memory.consolidation") as ana:
        live_through(ana, workdays(9))
        rare = next(h for h in ana.audit.holdings if h.record_id == "ana/o5")
        assert (rare.space, rare.why) == (Space.SETTLED, "an exception to ana/k1")


CALL = Option(Effect("say", "Hello Bea", affects="bea"))
DUE = at("09:00") + timedelta(days=20)


def forgets_a_call(setting: str, **goal: object) -> tuple[Instance, object]:
    """Ana means to call Bea in 20 days, by when a one-day half-life has long run out."""
    ana = looking({}, commitments=setting, half_life_days=1)
    aim = GoalRequest(
        "call Bea", return_when=(After(DUE), Mentions("Bea")), options=(CALL,), **goal
    )
    ana.step(at("09:00"), [told("operator", "m1", "08:00", goals=(aim,), content="Call Bea.")])
    assert ana.step(DUE - timedelta(days=1)).wakes == ()
    return ana, ana.step(DUE, may_offer=True)


@pytest.mark.parametrize("setting", ["kept", "reminded"])
def test_a_kept_commitment_still_happens_and_says_it_was_not_remembered(setting):
    ana, report = forgets_a_call(setting)
    (wake,) = report.wakes
    assert (wake.result, wake.unaided) == ("opened", False)
    assert report.offers[0].effect == CALL.effect
    told_so = [o.input.content for o in ana.audit.observations if o.input.source == "reminder"]
    assert told_so == (["You had meant to: call Bea"] if setting == "reminded" else [])
    left = next(x for x in ana.audit.leavings if x.record_id == "ana/g1")
    assert (left.disposition, left.carrier) == ("carried", "commitments")


def test_a_forgotten_commitment_is_missed_until_something_brings_it_back():
    ana, report = forgets_a_call("forgettable")
    assert [(w.result, w.unaided) for w in report.wakes] == [("missed: forgotten", False)]
    assert report.offers == ()
    assert ana.audit.goals[-1].status is GoalStatus.WAITING, "the audit still has it"
    left = next(x for x in ana.audit.leavings if x.record_id == "ana/g1")
    assert (left.disposition, left.loses) == ("released", ("call Bea",))

    later = DUE + timedelta(days=1)
    chat = told("cy", "m1", "09:00", captured_at=later, content="How is Bea?", claims=())
    report = ana.step(later, [chat], may_offer=True)
    assert [(w.result, w.unaided) for w in report.wakes] == [("remembered late", False)]
    assert report.offers[0].effect == CALL.effect


def test_must_keep_overrules_a_profile_that_allows_forgetting():
    _, report = forgets_a_call("forgettable", must_keep=True)
    assert [(w.result, w.unaided) for w in report.wakes] == [("opened", False)]
    assert report.offers


def test_a_goal_still_in_mind_counts_as_remembered_unaided():
    ana = looking({}, half_life_days=30)
    aim = GoalRequest("call Bea", return_when=(After(DUE),))
    ana.step(at("09:00"), [told("operator", "m1", "08:00", goals=(aim,))])
    assert [w.unaided for w in ana.step(DUE).wakes] == [True]


def test_an_open_goal_forgotten_over_a_long_gap_is_not_acted_on():
    ana = looking({}, commitments="forgettable", half_life_days=1)
    aim = GoalRequest("call Bea", options=(CALL,))
    ana.step(at("09:00"), [told("operator", "m1", "08:00", goals=(aim,))], effort=0)
    assert ana.audit.proposals[-1].status is ProposalStatus.DRAFTED
    report = ana.step(DUE)
    assert [c.reason for c in report.decision.candidates] == ["forgotten"]


def test_claimed_work_and_fired_triggers_outlast_any_forgetting():
    ana = looking({}, commitments="forgettable", half_life_days=1)
    aim = GoalRequest("call Bea", return_when=(After(at("09:00")),), options=(CALL,))
    ana.step(at("09:00"), [told("operator", "m1", "08:00", goals=(aim,))], may_offer=True)
    claimed = ana.claim(
        at("09:01"), "ana/p1", executor="phone", authorized_by="operator", expect_by=at("09:05")
    )
    assert claimed.granted
    report = ana.step(at("09:00") + timedelta(days=300), may_offer=True)
    assert ana.audit.proposals[-1].status is ProposalStatus.UNKNOWN
    assert report.offers == (), "it might do the same thing twice"
    assert not [w for w in report.wakes if w.trigger == "ana/g1/0#0"]


def test_something_that_never_happened_to_this_individual_leaves_memory():
    seen = {}
    with looking(seen) as ana:
        ana.step(at("09:00"), [told("bea", "m1", "08:00", OPEN)])
        meant_for_cy = (SourceRef("bea", "m1"),)
        ana.step(at("09:10"), [told("host", "r1", "09:10", never_happened=meant_for_cy)])
        assert ana.audit.history(DOOR)[-1].status == "unsupported"
        left = next(x for x in ana.audit.leavings if x.record_id == "ana/o1")
        assert (left.disposition, left.reason) == (
            "released",
            "it never happened to this individual",
        )
        assert len(ana.audit.observations) == 2


def test_with_no_memory_module_nothing_fades_and_nothing_is_recorded_as_lost():
    with Host().start(profile()) as ana:
        aim = GoalRequest("call Bea", return_when=(After(DUE),))
        ana.step(at("09:00"), [told("operator", "m1", "08:00", goals=(aim,))])
        report = ana.step(DUE + timedelta(days=900))
        assert [w.unaided for w in report.wakes] == [None]
        assert (ana.audit.holdings, ana.audit.leavings) == ((), ())


def test_turning_memory_on_later_takes_in_what_came_before():
    host = Host()
    host.module("a.looks", remembers=True)
    with host.start(profile()) as ana:
        ana.step(at("09:00"), [told("bea", "m1", "08:00", OPEN)])
        saved = ana.snapshot()
    with Instance.restore(host.resolve(profile("a.looks")), saved) as ana:
        ana.step(at("10:00"))
        assert "ana/o1" in {h.record_id for h in ana.audit.holdings}


@pytest.mark.parametrize("setting", ["reminded", "forgettable"])
def test_a_history_with_forgetting_replays_and_resumes_exactly(setting):
    settings = {"settled": 4, "half_life_days": 1, "commitments": setting}
    with start(**settings) as ana:
        call = GoalRequest("ask why", return_when=(After(at("09:00", 15)),))
        inputs = workdays(19)
        ana.step(
            at("08:00", 1), [told("cy", "m1", "08:00", captured_at=at("08:00", 1), goals=(call,))]
        )
        live_through(ana, inputs[:5])
        saved = Snapshot(ana.snapshot().text)
        live_through(ana, inputs[5:])
        trace, resolved = ana.trace, ana._resolved
    assert replay(trace, resolved).difference is None
    assert replay(trace, resolved, saved).difference is None
