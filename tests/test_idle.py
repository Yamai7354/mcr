"""Time of its own: what it asks for, what it does with it, and what holds it back."""

import threading
from dataclasses import replace
from datetime import datetime, time, timedelta
from pathlib import Path

import pytest
from garden import DESIGN, GROWING, SOLVED, START, UNSOLVED, brainstorm, said, start, thought
from host import Host, profile, service
from test_imagination import live_through_the_fair, recall_it, remembering, tell
from test_initiative import (
    NO_MILK,
    NO_POST,
    VAGUE,
    WHO,
    WRITES,
    Writer,
    cue,
    live_with_kit,
    premise,
    surprise,
)
from workshop import memory

from mcr import (
    BUILT_IN,
    After,
    Allowance,
    AnswerOutcome,
    Claim,
    Cost,
    Hold,
    Instance,
    Outcome,
    Pacer,
    Phase,
    Receipt,
    RecordType,
    SourceRef,
    Space,
    StepError,
    StopCause,
    TakeUp,
    ThoughtForm,
    ThoughtStatus,
    Want,
    parse_profile,
    replay,
    resolve,
    run_opportunity,
)
from mcr.records import Generalize, OpportunityReason, OpportunityStatus

INITIATION = "thinking.initiation"
MINUTE, HOUR, DAY = timedelta(minutes=1), timedelta(hours=1), timedelta(days=1)
R = OpportunityReason
DOOR = Claim("door", "state", "open")


class Clock:
    def __init__(self, now=START) -> None:
        self.now = now

    def __call__(self):
        return self.now


NOBODY = Writer(lambda work: AnswerOutcome.UNAVAILABLE)


def asks(report) -> dict:
    return {r.reason: r for r in report.requests}


def grant(ana: Instance, request, **more):
    return ana.step(request.wanted_from, grants=request.id, **more)


def live_alone(pacer: Pacer, clock: Clock, until) -> list:
    """Let time pass with nobody around, jumping to whenever something is wanted."""
    given = []
    while True:
        reports = pacer.tick()
        if reports:
            given.append(reports)
            continue
        wanted = pacer.next_at()
        if wanted is None or wanted > until:
            return given
        clock.now = max(clock.now + MINUTE, wanted)


# Asking


def test_an_unfinished_thought_asks_for_time_and_says_why():
    with start(INITIATION) as ana:
        brainstorm(ana, VAGUE)
        now = START + HOUR
        report = ana.step(now, [cue(now)])
        request = asks(report)[R.UNFINISHED]
        assert (request.about, request.hopes_to) == ("ana/t1", "work out how it could help")
        assert request.wanted_from == now + 10 * MINUTE
        assert (request.effort > 0, request.inference) == (True, 1)
        assert request.asked_by == INITIATION


def test_a_deadline_makes_waiting_costly_and_ends_the_wish():
    soon = replace(DESIGN, expires_at=START + 7 * HOUR)
    with start(INITIATION) as ana:
        brainstorm(ana, VAGUE, goal=soon)
        now = START + HOUR
        request = asks(ana.step(now, [cue(now)]))[R.UNFINISHED]
        assert (request.cost_of_waiting, request.wanted_before) == (0.75, soon.expires_at)
        late = START + 7 * HOUR - 5 * MINUTE
        report = ana.step(late, [cue(late, "r4"), said("rae", "r5", late, "The barrel, again")])
        assert R.UNFINISHED not in asks(report)


def door(n: int, value: str):
    now = START + n * DAY
    return said("ana", f"door{n}", now, "", replace(DOOR, value=value))


def watch_the_door(ana, values="oloooooo"):
    for n, value in enumerate(values):
        report = ana.step(START + n * DAY, [door(n, value)])
    return report


def test_curiosity_asks_about_a_question_that_is_becoming_answerable():
    with start(INITIATION, "thinking.motivation") as ana:
        watch_the_door(ana, "olololoo")
        report = watch_on(ana, 8, "ooo")
        request = asks(report)[R.CURIOSITY]
        assert request.hopes_to == "understand door state better"
        assert thought(ana, request.about).request.form is ThoughtForm.QUESTION
        again = grant(ana, request)
        attended = [a.thought_id for a in again.attention if a.attended]
        assert request.about in attended


def watch_on(ana, first: int, values: str):
    for n, value in enumerate(values, first):
        report = ana.step(START + n * DAY, [door(n, value)])
    return report


SURPRISES = (
    (Claim("milk", "is bought by", "kit"), "nobody"),
    (Claim("post", "is collected by", "kit"), "rae"),
)
ONLY_WHEN_QUIET = '\n[settings."thinking.reflection"]\nonly_when_quiet = true\n'


def be_surprised(ana):
    others = [Claim("wall", "is", "brick"), Claim("kit's bike", "is in", "the hall")]
    held = [c for c, _ in SURPRISES]
    for n, claim in enumerate([*held, *others]):
        ana.step(START, [said("rae", f"h{n}", START, "", claim)])
    for n, (claim, value) in enumerate(SURPRISES, 21):
        now = START + n * DAY
        report = ana.step(now, [said("rae", f"s{n}", now, "", replace(claim, value=value))])
    return report


def test_reflection_waits_for_a_quiet_moment_that_it_asked_for():
    with start(INITIATION, "thinking.reflection", extra=WRITES + ONLY_WHEN_QUIET) as ana:
        report = be_surprised(ana)
        assert report.questions == ()
        request = asks(report)[R.REFLECTION]
        assert (request.hopes_to, request.inference) == (
            "find what 2 surprises have in common",
            1,
        )
        quiet = grant(ana, request)
        assert [w.requested_by for w in quiet.questions] == ["thinking.reflection"]
        assert R.REFLECTION not in asks(quiet)


def test_a_reflection_under_way_asks_for_no_more_time():
    with start(INITIATION, "thinking.reflection", extra=WRITES) as ana:
        assert len(be_surprised(ana).questions) == 1
        assert R.REFLECTION not in asks(ana.step(START + 22 * DAY + MINUTE))


def test_a_reflection_that_failed_asks_for_another_chance():
    with start(INITIATION, "thinking.reflection", extra=WRITES) as ana:
        report = be_surprised(ana)
        assert (len(report.questions), R.REFLECTION in asks(report)) == (1, False)
        failed = [NOBODY.ask(work) for work in report.questions]
        after = ana.step(START + 22 * DAY + MINUTE, answers=failed)
        assert R.REFLECTION in asks(after)


def test_loose_memories_ask_for_maintenance():
    def stages(context):
        for observation in context.view.observations:
            context.memory.append(Hold(observation.id, Space.STAGED, "matters"))

    host = Host(tuple(BUILT_IN))
    host.module(
        "a.stages", Phase.MAINTAIN, reads=[RecordType.OBSERVATIONS], remembers=True, on_run=stages
    )
    with host.start(profile("a.stages", INITIATION, extra=memory(staged=4))) as ana:
        assert R.MAINTENANCE not in asks(ana.step(START, [door(0, "o")]))
        report = ana.step(START + DAY, [door(1, "o")])
        report = ana.step(START + DAY + MINUTE) if R.MAINTENANCE not in asks(report) else report
        request = asks(report)[R.MAINTENANCE]
        assert request.hopes_to == "find a place for 2 loose memories"
        assert request.inference == 0


def test_a_thought_that_no_goal_needs_is_not_unfinished():
    """Otherwise its idle associations would crowd out everything else."""
    alone_ = replace(VAGUE, goal_id="", about=("ana/o1",))
    with start(INITIATION) as ana:
        ana.step(START, [door(0, "o")])
        now = START + HOUR
        report = ana.step(now, [said("rae", "x", now, "Hm", thoughts=(alone_,))], effort=0)
        assert ana.audit.thoughts
        assert R.UNFINISHED not in asks(ana.step(now + MINUTE))
        assert R.UNFINISHED not in asks(report)


# Wandering


def test_wandering_follows_a_memory_somewhere_and_the_same_way_on_replay():
    text = profile(INITIATION, "recall.cued", "relations.links", "recall.spreading")
    resolved = resolve(parse_profile(text), BUILT_IN)
    with Instance(resolved) as ana:
        report = watch_the_door(ana)
        request = asks(report)[R.WANDER]
        assert request.wanted_from == START + 7 * DAY + 6 * HOUR
        wandered = grant(ana, request)
        [note] = [n for n in wandered.notes if n["what"] == "wandered"]
        days = {o.id for o in ana.audit.observations}
        assert {note["from"], note["to"]} < days, "it led to another day, not to a belief"
        found = thought(ana)
        assert (found.request.about, found.request.imagined) == ((note["from"], note["to"]), True)
        assert ana.audit.observations[-1].id == "ana/o8", "wandering is no observation"
        assert replay(ana.trace, resolved).difference is None


def test_it_wanders_to_different_places_and_more_often_to_what_is_fresh():
    def holds(context):
        for o in context.view.observations:
            if o.step == context.step:
                context.memory.append(Hold(o.id, Space.SETTLED, "kept"))

    host = Host(tuple(BUILT_IN))
    host.module(
        "a.holds", Phase.MAINTAIN, reads=[RecordType.OBSERVATIONS], remembers=True, on_run=holds
    )
    text = profile("a.holds", INITIATION, extra=memory(sensory=1, half_life_days=5))
    places = []
    for steps in range(60):
        with host.start(text) as ana:
            ana.step(START, [door(0, "o")])
            for n in range(1, 5):
                fresh = replace(door(n, "o"), source_id=f"x{n}")
                report = ana.step(START + 15 * DAY, [fresh])
            for _ in range(steps):
                ana.step(START + 15 * DAY)
            notes = grant(ana, asks(report)[R.WANDER]).notes
            places += [n["from"] for n in notes if n["what"] == "wandered"]
    counts = {f"ana/o{n}": places.count(f"ana/o{n}") for n in range(1, 6)}
    assert len(places) == 60
    assert 0 <= counts.pop("ana/o1") < min(counts.values())


def test_a_wandering_mind_can_come_back_to_a_dormant_thought():
    with start(INITIATION, "recall.cued") as ana:
        report = brainstorm(ana, VAGUE)
        for _ in range(12):
            if thought(ana).came_back_by == "recall":
                break
            wander = asks(report).get(R.WANDER)
            if wander is None:
                now = ana.clock.world + DAY
                report = ana.step(now, [said("rae", f"n{now}", now, "Hello")])
            else:
                report = grant(ana, wander)
        assert thought(ana).cue == "ana/o2"


# Declining


def test_with_nothing_worth_the_time_it_declines():
    with start(INITIATION) as ana:
        report = ana.step(START)
        assert report.requests == ()
        assert [n["because"] for n in report.notes] == ["nothing is worth the time"]


def test_it_stops_asking_after_so_many_times_in_a_row_until_something_happens():
    with start(INITIATION) as ana:
        ana.step(START, [door(0, "o")])
        report = ana.step(START + DAY, [door(1, "o")])
        for _ in range(5):
            report = grant(ana, asks(report)[R.WANDER])
        assert report.requests == ()
        assert "5 opportunities in a row" in report.notes[-1]["because"]
        later = ana.clock.world + DAY
        assert ana.step(later).requests == ()
        news = said("rae", "n", later, "Hello")
        assert R.WANDER in asks(ana.step(later, [news]))


def test_a_reminder_is_no_company():
    """What it told itself, and what it had asked to be told, is not news from outside."""
    seen = []
    host = Host(tuple(BUILT_IN))
    host.module(
        "a.looks",
        Phase.THINK,
        reads=[RecordType.OBSERVATIONS],
        on_run=lambda context: seen.append(context.view.has_news),
    )
    with host.start(profile("a.looks")) as ana:
        words = replace(said("rae", "r", START, "Open"), claims=None)
        ana.step(START, [words])
        reading = said("reader", "x", START, "", DOOR, interprets=(SourceRef("rae", "r"),))
        ana.step(START + MINUTE, [reading])
        ana.step(START + 2 * MINUTE, [said("reminder", "m", START, "Do it")])
        ana.step(START + 3 * MINUTE)
    assert seen == [True, False, False, False]


def test_what_it_returns_to_without_news_comes_back_later_each_time():
    with start(INITIATION) as ana:
        brainstorm(ana, VAGUE)
        now = START + HOUR
        request = asks(ana.step(now, [cue(now)]))[R.UNFINISHED]
        waits = []
        for _ in range(3):
            before = request.wanted_from
            request = asks(grant(ana, request))[R.UNFINISHED]
            waits.append(request.wanted_from - before)
        assert waits == [20 * MINUTE, 40 * MINUTE, 80 * MINUTE]
        assert thought(ana).came_back_by == "itself"
        later = request.wanted_from
        fresh = said("rae", "again", later, "How do we water it slowly?", UNSOLVED)
        request = asks(ana.step(later, [fresh]))[R.UNFINISHED]
        assert request.wanted_from == later + 10 * MINUTE


def test_a_refusal_is_respected_and_raises_the_bar_too():
    with start(INITIATION) as ana:
        brainstorm(ana, VAGUE)
        now = START + HOUR
        request = asks(ana.step(now, [cue(now)]))[R.UNFINISHED]
        ana.answer_request(request.wanted_from, request.id, OpportunityStatus.REFUSED)
        later = request.wanted_from + MINUTE
        again = asks(ana.step(later))[R.UNFINISHED]
        assert again.wanted_from == later + 20 * MINUTE
        assert asks(ana.step(later + MINUTE))[R.UNFINISHED] == again


def test_taking_up_a_thought_again_renews_no_interest():
    with start(INITIATION, "thinking.appraisal") as ana:
        brainstorm(ana, VAGUE)
        now = START + HOUR
        request = asks(ana.step(now, [cue(now)]))[R.UNFINISHED]
        before = thought(ana).returns
        later = ana.step(now + 14 * DAY, grants=request.id)
        pulls = [n["pull"] for n in later.notes if n["what"] == "appraised"]
        assert thought(ana).returns == before
        assert pulls == [pytest.approx(0.25, abs=0.01)]


@pytest.mark.parametrize(
    "want",
    [
        Want(R.DUE, "ana/g1", "now", START),
        Want(R.CURIOSITY, "ana/t9", "what is it", START),
    ],
)
def test_a_module_can_ask_only_for_its_own_reasons_and_real_subjects(want):
    host = Host()
    host.module("a.wants", Phase.MAINTAIN, on_run=lambda c: c.wants.append(want))
    with host.start(profile("a.wants")) as ana, pytest.raises(StepError):
        brainstorm(ana)


def test_only_a_dormant_thought_can_be_taken_up():
    def takes(context):
        if context.step == 3:
            context.thoughts.append(TakeUp("ana/t1", "again"))

    host = Host()
    host.module("a.takes", Phase.MAINTAIN, on_run=takes)
    with host.start(profile("a.takes")) as ana:
        brainstorm(ana)
        now = START + HOUR
        ana.step(now, [said("rae", "s", now, "", Claim("garden", "is watered", True))])
        assert thought(ana).status is ThoughtStatus.SETTLED


# Without it


def test_with_initiation_off_only_timers_and_overdue_work_ask():
    with start("thinking.reflection", "thinking.motivation", extra=WRITES) as ana:
        be_surprised(ana)
        now = START + 30 * DAY
        reminder = replace(DESIGN, return_when=(After(now + DAY),))
        ana.step(now, [said("rae", "g", now, "Help me", UNSOLVED, goals=(reminder,))])
        ana.step(now + HOUR)
        reasons = {r.reason for r in ana.audit.requests}
        assert reasons == {R.DUE}


def test_turning_it_off_withdraws_what_it_asked_for():
    with start(INITIATION) as ana:
        ana.step(START, [door(0, "o")])
        assert R.WANDER in asks(ana.step(START + DAY, [door(1, "o")]))
        saved = ana.snapshot()
    without = resolve(parse_profile(profile()), BUILT_IN)
    with Instance.restore(without, saved) as ana:
        assert ana.step(START + 2 * DAY).requests == ()


def test_a_step_too_short_for_it_leaves_its_requests_standing():
    with start(INITIATION) as ana:
        ana.step(START, [door(0, "o")])
        before = asks(ana.step(START + DAY, [door(1, "o")]))[R.WANDER]
        report = ana.step(START + DAY + MINUTE, effort=1)
        assert asks(report)[R.WANDER] == before


# The pacer


def alone(*modules: str, extra: str = "", allowance: Allowance | None = None, writer=NOBODY):
    ana = start(INITIATION, *modules, extra=extra)
    clock = Clock()
    return ana, clock, Pacer(ana, writer, allowance, clock)


def interrupted(ana, clock):
    """Someone mentions the problem while no model can be reached, and then leaves."""
    brainstorm(ana, VAGUE)
    clock.now = START + HOUR
    run_opportunity(ana, NOBODY, clock.now, [cue(clock.now)])


def granted_at(ana) -> list[datetime]:
    return [
        datetime.fromisoformat(entry["clock"]["world"])
        for entry in ana.trace.entries
        if entry["kind"] == "step" and (entry["grants"] or entry["answers"])
    ]


def test_it_does_not_ask_for_time_while_an_answer_is_on_its_way():
    with start(INITIATION, "thinking.deliberation", extra=WRITES) as ana:
        brainstorm(ana, VAGUE)
        now = START + HOUR
        report = ana.step(now, [cue(now)])
        assert len(report.questions) == 1
        assert R.UNFINISHED not in asks(report)


def test_alone_it_works_something_out_within_its_allowance_and_says_nothing():
    limit = Allowance(per_hour=Cost(3, 1000, 2), per_day=Cost(5, 4000, 4))
    reply = Writer(lambda work: {"say": "What about the barrel?"})
    ana, clock, pacer = alone("thinking.deliberation", extra=WRITES, allowance=limit, writer=reply)
    with ana:
        interrupted(ana, clock)
        assert thought(ana).request.suggests is None
        given = live_alone(pacer, clock, START + 5 * DAY)
        assert thought(ana).request.suggests.effect.content == "What about the barrel?"
        assert len(reply.asked) == 1
        assert not any(report.offers for reports in given for report in reports)
        times = [at for at in granted_at(ana) if at > START + HOUR]
        assert times
        for start_ in times:
            assert sum(start_ <= at < start_ + HOUR for at in times) <= 3
            assert sum(start_ <= at < start_ + DAY for at in times) <= 5
        assert live_alone(pacer, clock, START + 60 * DAY) == [], "it goes quiet by itself"


def test_a_run_with_a_pacer_replays_without_one():
    resolved = resolve(
        parse_profile(profile(INITIATION, "recall.cued", "thinking.deliberation", extra=WRITES)),
        BUILT_IN,
    )
    clock = Clock()
    limits = Allowance(
        quiet_from=time(22), quiet_until=time(7), reasons=frozenset(R) - {R.UNFINISHED}
    )
    with Instance(resolved) as ana:
        interrupted(ana, clock)
        live_alone(Pacer(ana, NOBODY, limits, clock), clock, START + 5 * DAY)
        statuses = {r.status for r in ana.audit.requests}
        assert {
            OpportunityStatus.GRANTED,
            OpportunityStatus.REFUSED,
            OpportunityStatus.DEFERRED,
        } <= statuses
        assert replay(ana.trace, resolved).difference is None


def wandering(allowance: Allowance | None = None):
    """An individual that would like to let its mind wander, right now."""
    ana, clock, pacer = alone(allowance=allowance)
    ana.step(START, [door(0, "o")])
    report = ana.step(START, [replace(door(0, "l"), source_id="two")])
    request = asks(report)[R.WANDER]
    clock.now = request.wanted_from
    return ana, clock, pacer, request.id


def latest(ana, id_):
    return [r for r in ana.audit.requests if r.id == id_][-1]


@pytest.mark.parametrize(
    "limit",
    [
        Allowance(reasons=frozenset(R) - {R.WANDER}),
        Allowance(per_hour=Cost(6, 5, 6)),
        Allowance(per_day=Cost(0, 5000, 6)),
    ],
)
def test_it_refuses_what_is_not_permitted_or_could_never_fit(limit):
    ana, _, pacer, id_ = wandering(limit)
    with ana:
        assert pacer.tick() == ()
        assert latest(ana, id_).status is OpportunityStatus.REFUSED


def test_it_grants_nothing_before_the_time_that_was_asked_for():
    ana, clock, pacer, id_ = wandering()
    with ana:
        clock.now -= MINUTE
        assert (pacer.tick(), latest(ana, id_).status) == ((), OpportunityStatus.OPEN)
        assert pacer.next_at() == clock.now + MINUTE
        clock.now += MINUTE
        assert len(pacer.tick()) == 1
        granted = latest(ana, id_)
        assert (granted.status, granted.could_offer) == (OpportunityStatus.GRANTED, False)


def wants_another(ana, now):
    """Something new to wander from, so that it asks again."""
    words = said("rae", f"n{now}", now, "Hello")
    return asks(ana.step(now, [words]))[R.WANDER]


@pytest.mark.parametrize(
    ("limit", "frees_after"),
    [
        (Allowance(per_hour=Cost(1, 5000, 6)), HOUR),
        (Allowance(per_day=Cost(1, 5000, 6)), DAY),
    ],
)
def test_it_defers_until_the_allowance_has_room_again(limit, frees_after):
    often = f'\n[settings."{INITIATION}"]\nwander_every_hours = 0.1\n'
    ana, clock, pacer = alone(extra=often, allowance=limit)
    with ana:
        ana.step(START, [door(0, "o")])
        clock.now = wants_another(ana, START).wanted_from
        first = clock.now
        assert pacer.tick()
        request = wants_another(ana, first)
        clock.now = request.wanted_from
        assert pacer.tick() == ()
        deferred = latest(ana, request.id)
        assert deferred.status is OpportunityStatus.DEFERRED
        assert deferred.deferred_until == pacer.next_at() == first + frees_after
        clock.now = first + frees_after
        assert pacer.tick()
        assert latest(ana, request.id).status is OpportunityStatus.GRANTED


def test_a_restart_does_not_refill_the_allowance():
    limit = Allowance(per_day=Cost(1, 5000, 6))
    ana, clock, pacer, _ = wandering(limit)
    with ana:
        assert pacer.tick()
        request = wants_another(ana, clock.now)
        clock.now = request.wanted_from
        assert Pacer(ana, NOBODY, limit, clock).tick() == ()
        assert latest(ana, request.id).status is OpportunityStatus.DEFERRED


def test_a_step_cannot_spend_more_than_what_is_left():
    ana, _, pacer, _ = wandering(Allowance(per_hour=Cost(5, 25, 0)))
    with ana:
        [report] = pacer.tick()
        assert report.effort_used <= 25
        step = [e for e in ana.trace.entries if e["kind"] == "step"][-1]
        assert (step["budget"]["effort"][1], step["budget"]["inference_calls"][1]) == (25, 0)


@pytest.mark.parametrize(
    ("hours", "until"),
    [((14, 17), 17), ((14, 7), 31), ((22, 7), None), ((15, 16), None)],
)
def test_quiet_hours_postpone_what_it_chose_itself(hours, until):
    # It would like to wander at 15:00.
    start_, end = hours
    ana, clock, pacer, id_ = wandering(Allowance(quiet_from=time(start_), quiet_until=time(end)))
    with ana:
        assert clock.now == START + 6 * HOUR
        given = pacer.tick()
        if until is None and hours != (15, 16):
            assert given
        else:
            until = until or 16
            midnight = START - 9 * HOUR
            assert latest(ana, id_).deferred_until == midnight + until * HOUR


def test_what_is_due_does_not_wait_for_the_end_of_quiet_hours():
    ana, clock, pacer = alone(allowance=Allowance(quiet_from=time(0), quiet_until=time(23)))
    with ana:
        due = replace(DESIGN, return_when=(After(START + HOUR),))
        ana.step(START, [said("rae", "g", START, "Help me", UNSOLVED, goals=(due,))])
        clock.now = START + HOUR
        assert pacer.tick()


def test_half_of_the_quiet_hours_is_a_mistake():
    with pytest.raises(ValueError, match="both ends"):
        Allowance(quiet_from=time(22))


# Live work


def test_live_work_goes_first():
    ana, _, pacer, id_ = wandering()
    with ana:
        with pacer.live():
            assert pacer.tick() == ()
        assert latest(ana, id_).status is OpportunityStatus.OPEN
        assert pacer.tick()


def test_a_correction_that_arrives_meanwhile_is_applied_before_idle_work_goes_on():
    """While it was thinking alone, someone tells it that the problem is gone."""

    def interrupts(work):
        now = clock.now = clock.now + MINUTE
        with pacer.live() as live:
            live.step(now, [said("rae", "news", now, "Done!", SOLVED, GROWING)])
        return {"say": "What about the barrel?"}

    ana, clock, pacer = alone("thinking.deliberation", extra=WRITES, writer=Writer(interrupts))
    with ana:
        interrupted(ana, clock)
        clock.now = pacer.next_at()
        reports = pacer.tick()
        assert len(reports) == 2
        [answer] = reports[-1].answers
        assert not answer.used
        assert thought(ana).request.suggests is None
        assert ana.audit.beliefs


def test_it_runs_by_itself_until_it_is_stopped():
    ana, _clock, pacer, id_ = wandering()
    with ana:
        runner = threading.Thread(target=pacer.run, daemon=True)
        runner.start()
        for _ in range(200):
            with pacer.live():
                if latest(ana, id_).status is OpportunityStatus.GRANTED:
                    break
            runner.join(0.02)
        pacer.stop()
        runner.join(5)
        assert not runner.is_alive()
        assert latest(ana, id_).status is OpportunityStatus.GRANTED


def test_months_alone_stay_within_bounds_lead_somewhere_and_replay():
    """Three months with one visit a day. Most of what it does then is up to itself."""
    text = Path("examples/idle.toml").read_text(encoding="utf-8").replace("daydreamer", "ana")
    resolved = resolve(parse_profile(text), BUILT_IN)
    clock = Clock()
    limits = Allowance(quiet_from=time(22), quiet_until=time(7))
    with Instance(resolved) as ana:
        pacer = Pacer(ana, NOBODY, limits, clock)
        for n in range(90):
            live_alone(pacer, clock, START + n * DAY)
            clock.now = max(clock.now, START + n * DAY)
            with pacer.live():
                ana.step(clock.now, [replace(door(n, "olool"[n % 5]), captured_at=clock.now)])
        granted = granted_at(ana)
        assert 90 < len(granted) <= 5 * 90
        assert all(7 <= at.hour < 22 for at in granted)
        wandered = [
            note
            for entry in ana.trace.entries
            for note in entry.get("notes", ())
            if note["what"] == "wandered"
        ]
        assert len({note["from"] for note in wandered}) > 20
        assert len({note["to"] for note in wandered} - {""}) > 10
        assert all("/o" in note["to"] for note in wandered if note["to"]), "never to a belief"
        assert replay(ana.trace, resolved).difference is None


# Smaller rules


def test_a_thought_formed_too_late_in_a_step_asks_for_attention():
    def forms(context):
        if context.step == 2:
            context.thoughts.append(replace(VAGUE, goal_id="ana/g1", about=("ana/o1",)))

    host = Host(tuple(BUILT_IN))
    host.module("a.forms", Phase.MAINTAIN, on_run=forms)
    with host.start(profile("a.forms", INITIATION)) as ana:
        ana.step(START, [said("rae", "g", START, "Help me", UNSOLVED, goals=(DESIGN,))])
        request = asks(ana.step(START + MINUTE))[R.UNFINISHED]
        assert (request.hopes_to, request.inference) == ("give it the attention it waits for", 0)


def test_running_out_of_effort_is_not_a_reason_to_find_nothing_worthwhile():
    with start(INITIATION) as ana:
        ana.step(START, [door(0, "o")])
        reasons = {
            note["because"]
            for effort in range(1, 5)
            for note in ana.step(START + effort * MINUTE, effort=effort).notes
        }
        assert reasons == {"nothing is worth the time"}
        ana.step(START + HOUR, [replace(door(0, "l"), source_id="two")])
        reasons = {
            note["because"]
            for effort in range(1, 5)
            for note in ana.step(START + 2 * HOUR, effort=effort).notes
        }
        assert reasons <= {"no effort left to choose"}


def test_an_attempt_that_failed_leaves_something_unfinished():
    with start(INITIATION) as ana:
        brainstorm(ana)
        now = START + HOUR
        [offer] = ana.step(now, [cue(now)], may_offer=True).offers
        assert ana.claim(now, offer.id, **WHO).granted
        receipt = Receipt(offer.id, Outcome.FAILED, reported_by="chat")
        report = ana.step(now, receipts=[receipt])
        assert thought(ana).stopped is StopCause.INTERRUPTED
        assert R.UNFINISHED in asks(report)


def test_a_belief_in_question_makes_it_curious():
    extra = WRITES + ONLY_WHEN_QUIET.replace("true", "false")
    writer = Writer(premise)
    with start(INITIATION, "thinking.motivation", "thinking.reflection", extra=extra) as ana:
        live_with_kit(ana)
        surprise(ana, writer, 21, NO_MILK, "s1")
        surprise(ana, writer, 22, NO_POST, "s2")
        now = START + 23 * DAY
        reports = [ana.step(now), ana.step(now + MINUTE)]
        wanted = [asks(report)[R.CURIOSITY] for report in reports if R.CURIOSITY in asks(report)]
        assert "spare key is with" in wanted[-1].hopes_to


def test_the_more_urgent_of_two_unfinished_thoughts_goes_first():
    """Of each kind it asks for one, and the pacer too prefers what cannot wait."""
    with start(INITIATION) as ana:
        brainstorm(ana, VAGUE)
        urgent = replace(
            DESIGN, aim="help design the watering of the tomatoes", expires_at=START + 9 * HOUR
        )
        now = START + 2 * HOUR
        words = said("rae", "u", now, "And the tomatoes?", UNSOLVED, goals=(urgent,))
        ana.step(START + HOUR, [cue(START + HOUR)])
        ana.step(now, [words])
        late = now + HOUR
        second = said("rae", "v", late, "", thoughts=(replace(VAGUE, goal_id="ana/g2"),))
        ana.step(late, [second])
        late += MINUTE
        report = ana.step(late, [cue(late, "r9")])
        assert asks(report)[R.UNFINISHED].about == "ana/t2"


def test_the_pacer_prefers_the_costlier_wait_and_then_the_older_request():
    def wants(context):
        if context.step == 1:
            for name, cost in (("ana/o1", 0.1), ("ana/o2", 0.9), ("ana/o3", 0.9)):
                context.wants.append(
                    Want(R.CURIOSITY, name, "know", START, cost_of_waiting=cost, effort=1)
                )

    host = Host()
    host.module("a.wants", Phase.MAINTAIN, on_run=wants)
    with host.start(profile("a.wants")) as ana:
        ana.step(START, [replace(door(0, "o"), source_id=f"s{n}") for n in range(3)])
        assert Pacer(ana, NOBODY, clock=Clock()).tick()
        granted = [r.about for r in ana.audit.requests if r.status is OpportunityStatus.GRANTED]
        assert granted == ["ana/o2"]


def test_a_grant_counts_only_for_the_step_that_it_gave():
    with start(INITIATION) as ana:
        brainstorm(ana, VAGUE)
        now = START + HOUR
        request = asks(ana.step(now, [cue(now)]))[R.UNFINISHED]
        report = grant(ana, request)
        wander = asks(report)[R.WANDER]
        after = thought(ana)
        ana.step(request.wanted_from + MINUTE)
        assert thought(ana) == after, "it does not take the thought up again by itself"
        assert [n["what"] for n in grant(ana, wander).notes].count("wandered") == 1
        report = ana.step(wander.wanted_from + MINUTE)
        assert "wandered" not in [n["what"] for n in report.notes]


def test_reminders_do_not_use_up_its_own_opportunities():
    hourly = replace(DESIGN, return_when=(After(START + HOUR, every=HOUR),))
    with start(INITIATION) as ana:
        ana.step(START, [said("rae", "g", START, "Help me", UNSOLVED, goals=(hourly,))])
        report = ana.step(START, [door(0, "o")])
        for n in range(1, 9):
            report = ana.step(START + n * HOUR, grants=asks(report)[R.DUE].id)
        assert R.WANDER in asks(report)


def test_it_never_puts_something_off_for_more_than_a_month():
    with start(INITIATION) as ana:
        ana.step(START, [door(0, "o")])
        report = ana.step(START, [replace(door(0, "l"), source_id="two")])
        for _ in range(10):
            request = asks(report)[R.WANDER]
            ana.answer_request(request.wanted_from, request.id, OpportunityStatus.REFUSED)
            report = ana.step(request.wanted_from)
        assert asks(report)[R.WANDER].wanted_from == ana.clock.world + 30 * DAY


def test_it_learns_what_such_a_step_costs():
    ana, clock, pacer, _ = wandering()
    with ana:
        [report] = pacer.tick()
        again = wants_another(ana, clock.now)
        assert again.effort != 20
        assert 0 < again.effort <= report.effort_used


def test_effort_already_spent_leaves_less_for_later():
    ana, _, pacer, _ = wandering()
    with ana:
        used = pacer.tick()[0].effort_used
    limit = Allowance(per_hour=Cost(9, max(20, used) + used - 1, 6))
    often = f'\n[settings."{INITIATION}"]\nwander_every_hours = 0.1\n'
    ana, clock, pacer = alone(extra=often, allowance=limit)
    with ana:
        ana.step(START, [door(0, "o")])
        clock.now = wants_another(ana, START).wanted_from
        spent = 0
        while reports := pacer.tick():
            spent += sum(r.effort_used for r in reports)
            clock.now = wants_another(ana, clock.now).wanted_from
            assert clock.now < START + HOUR
        assert 0 < spent <= limit.per_hour.effort


def test_it_forgets_when_it_last_thought_about_the_oldest_subjects(monkeypatch):
    monkeypatch.setattr("mcr.modules.initiation._REMEMBERS", 2)
    with start(INITIATION) as ana:
        for n in range(4):
            now = START + n * HOUR
            goal = replace(DESIGN, aim=f"help design watering system {n}")
            idea = replace(VAGUE, goal_id=f"ana/g{n + 1}")
            ana.step(now, [said("rae", f"g{n}", now, "Help", UNSOLVED, goals=(goal,))])
            ana.step(now, [said("rae", f"t{n}", now, "", thoughts=(idea,))])
            ana.step(now + MINUTE, [cue(now + MINUTE, f"c{n}")])
        assert len(ana.audit.module_state[INITIATION]["rests"]) == 2


def test_a_clock_that_runs_behind_does_not_send_time_backward():
    ana, clock, pacer, _ = wandering()
    with ana:
        seen = clock.now
        ana.step(seen)
        clock.now = seen - HOUR
        assert pacer.tick()
        assert ana.clock.world == seen


def test_where_it_wanders_from_leads_to_what_belongs_to_that_memory():
    """An open goal calls things to mind in every step. That is not where the memory led."""
    text = profile(INITIATION, "recall.cued")
    with Instance(resolve(parse_profile(text), BUILT_IN)) as ana:
        ana.step(START, [said("rae", "g", START, "Help me", UNSOLVED, goals=(DESIGN,))])
        for n in range(1, 6):
            report = ana.step(START + n * DAY, [door(n, "o")])
        led_to = set()
        for _ in range(5):
            report = grant(ana, asks(report)[R.WANDER])
            [note] = [n for n in report.notes if n["what"] == "wandered"]
            if note["from"] != "ana/o1":
                led_to.add(note["to"])
        assert led_to
        assert "ana/o1" not in led_to


def test_an_old_memory_does_not_wait_to_be_compared_when_the_mind_wanders_to_it():
    services = "[budget]\ninference_calls = 9\n" + service("embed")
    with start(INITIATION, "recall.cued", "similarity.embedding", extra=services) as ana:
        ana.step(START, [door(0, "o")])
        report = ana.step(START, [replace(door(0, "l"), source_id="two")])
        wander = asks(report)[R.WANDER]
        for n in range(1, 6):
            ana.step(START + n * MINUTE)
        grant(ana, wander)
        assert ana.audit.module_state["recall.cued"]["waiting"] == {}


def asked_in_vain(limit: Allowance):
    """In time of its own it asked a model once more, and again nobody answered."""
    ana, clock, pacer = alone("thinking.deliberation", extra=WRITES, allowance=limit)
    interrupted(ana, clock)
    clock.now = pacer.next_at()
    assert len(pacer.tick()) == 2
    first = clock.now
    [request] = [r for r in pacer._open() if r.reason is R.UNFINISHED]
    clock.now = request.wanted_from
    assert clock.now < first + HOUR
    return ana, clock, pacer, request.id, first


def test_questions_already_sent_leave_fewer_for_later():
    ana, _, pacer, id_, first = asked_in_vain(Allowance(per_hour=Cost(9, 9000, 1)))
    with ana:
        assert pacer.tick() == ()
        assert latest(ana, id_).deferred_until == first + HOUR


def test_a_restart_also_remembers_the_steps_that_only_took_an_answer():
    limit = Allowance(per_hour=Cost(2, 9000, 9))
    ana, clock, _, id_, first = asked_in_vain(limit)
    with ana:
        assert Pacer(ana, NOBODY, limit, clock).tick() == ()
        assert latest(ana, id_).deferred_until == first + HOUR


def test_telling_a_story_is_no_company_but_hearing_one_is():
    with remembering("recall.reconstruct", INITIATION) as ana:
        live_through_the_fair(ana)
        report = recall_it(ana, 150)
        grant(ana, asks(report)[R.WANDER])

        def in_a_row():
            return ana.audit.module_state[INITIATION]["in_a_row"]

        assert in_a_row() == 1
        tell(ana, 160)
        assert in_a_row() == 1
        tell(ana, 161, by="kit")
        assert in_a_row() == 0


def test_a_question_for_a_model_waits_until_the_live_work_is_over():
    writer = Writer(lambda work: AnswerOutcome.UNAVAILABLE)
    ana, clock, pacer = alone("thinking.deliberation", extra=WRITES, writer=writer)
    with ana:
        brainstorm(ana, VAGUE)
        clock.now = START + HOUR
        [work] = ana.step(clock.now, [cue(clock.now)]).questions
        with pacer.live():
            idle = threading.Thread(target=pacer._ask, args=(work,), daemon=True)
            idle.start()
            idle.join(0.1)
            assert writer.asked == []
        idle.join(5)
        assert writer.asked == [work]


def test_a_habit_that_loses_its_majority_is_no_longer_held_and_can_return():
    with start("memory.consolidation") as ana:

        def usual():
            return [p for p in ana.audit.patterns if p.topic == DOOR.topic][-1]

        for n, value in enumerate("ooolllo"):
            other = replace(DOOR, subject="gate", value="x")
            words = replace(door(n, value), claims=(replace(DOOR, value=value), other))
            ana.step(START + n * DAY, [words])
            if n == 2:
                first = usual()
        assert first.status == "held"
        for n, value in enumerate("lololoooooo", start=7):
            ana.step(START + n * DAY, [door(n, value)])
        history = [p for p in ana.audit.patterns if p.topic == DOOR.topic]
        assert "unsupported" in {p.status for p in history}
        assert history[-1].status == "held"
        assert {p.id for p in history} == {first.id}, "it keeps its ID and takes no other's"


def test_several_reports_of_one_moment_do_not_change_what_is_usual():
    with start("memory.consolidation") as ana:
        for n in range(3):
            ana.step(START + n * DAY, [door(n, "o")])
        now = START + 3 * DAY
        ana.step(now, [replace(door(3, "l"), source=who) for who in ("ana", "kit", "rae")])
        ana.step(now + MINUTE)
        [pattern] = [p for p in ana.audit.patterns if p.topic == DOOR.topic][-1:]
        assert (pattern.value, pattern.status) == ("o", "held")
        assert len(pattern.unlike) == 3


def test_a_new_pattern_that_most_episodes_do_not_show_is_refused():
    def insists(context):
        if context.step == 3:
            episodes = ("ana/o1", "ana/o2", "ana/o3")
            context.memory.append(Generalize(DOOR.topic, "o", episodes, "wishful"))

    host = Host()
    host.module("a.insists", Phase.MAINTAIN, on_run=insists, remembers=True)
    with host.start(profile("a.insists")) as ana:
        ana.step(START, [door(0, "o")])
        ana.step(START + DAY, [door(1, "l")])
        with pytest.raises(StepError) as error:
            ana.step(START + 2 * DAY, [door(2, "l")])
        assert "most episodes do not show" in str(error.value.__cause__)


def test_a_pattern_that_returns_still_counts_the_exceptions_from_before():
    with start("memory.consolidation") as ana:
        for n, value in enumerate("ooollll" + "ooooo"):
            ana.step(START + n * DAY, [door(n, value)])
        last = [p for p in ana.audit.patterns if p.topic == DOOR.topic and p.value == "o"][-1]
        assert len(last.unlike) == 4
