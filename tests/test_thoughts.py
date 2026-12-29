"""Can a thought wait, come back when it is useful, and stop without closing its goal?"""

from dataclasses import replace
from datetime import timedelta

import pytest
from garden import (
    ASKED,
    DESIGN,
    GROWING,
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
from host import Host, profile

from mcr import (
    BUILT_IN,
    After,
    AllOf,
    Changes,
    Claim,
    GoalRequest,
    GoalStatus,
    Holds,
    Instance,
    Mentions,
    Phase,
    RecordType,
    SourceRef,
    StepError,
    Stop,
    StopCause,
    ThoughtForm,
    ThoughtRequest,
    ThoughtStatus,
    Topic,
    Weight,
    parse_profile,
    replay,
    resolve,
)

MINUTE, HOUR, DAY = timedelta(minutes=1), timedelta(hours=1), timedelta(days=1)
FAULT = Topic("pump", "fault")
WHY = ThoughtRequest(ThoughtForm.QUESTION, says="Why did it stop?", goal_id="ana/g1", asks=FAULT)
FIX = GoalRequest("get the pump going", done_when=(Claim("pump", "runs", True),))
NARROW = "[memory]\nworking = 1"
APPRAISAL, MOTIVATION = "thinking.appraisal", "thinking.motivation"


# With rules alone


def test_an_idea_is_parked_with_a_cause_and_a_way_back_and_idle_time_changes_nothing():
    with start() as ana:
        brainstorm(ana)
        parked = thought(ana)
        assert parked.status is ThoughtStatus.DORMANT
        assert parked.stopped is StopCause.SCHEDULED
        assert parked.return_when == SLOW_DRIP.return_when
        assert parked.origin == "ana/o2"
        for days in range(1, 60):
            ana.step(START + days * DAY)
        ana.step(START + 2000 * DAY)
        assert thought(ana) == parked


def test_a_cue_that_only_shares_a_word_changes_nothing_but_the_count():
    with start() as ana:
        brainstorm(ana)
        report = wedding(ana, START + HOUR)
        back = thought(ana)
        assert back.status is ThoughtStatus.DORMANT
        assert (back.stopped, back.false_matches) == (StopCause.DISPLACED, 1)
        assert back.return_when == SLOW_DRIP.return_when
        assert report.offers == ()
        assert goal(ana).status is GoalStatus.OPEN


def test_a_cue_that_matches_nothing_does_not_bring_it_back():
    with start() as ana:
        brainstorm(ana)
        parked = thought(ana)
        now = START + HOUR
        ana.step(now, [said("rae", "n1", now, "Lunch is at noon", Claim("lunch", "at", 12))])
        assert thought(ana) == parked


def test_the_right_cue_brings_it_back_once():
    with start() as ana:
        brainstorm(ana)
        ask(ana, START + HOUR)
        back = thought(ana)
        assert back.status is ThoughtStatus.DELIBERATING
        assert (back.returns, back.came_back_by, back.cue) == (1, "condition", "ana/o3")
        assert back.origin == "ana/o2", "it keeps its first origin"
        for hours in range(2, 6):
            ana.step(START + hours * HOUR)
        ask(ana, START + 6 * HOUR, "r4")
        assert thought(ana) == back


def test_repeated_false_matches_tighten_the_condition_and_a_real_cue_still_gets_through():
    with start() as ana:
        brainstorm(ana)
        for n in range(45):
            wedding(ana, START + HOUR + n * MINUTE, f"w{n}")
        assert thought(ana).false_matches == 3, "it rests longer after each one"
        ask(ana, START + HOUR + 45 * MINUTE)
        assert thought(ana).status is ThoughtStatus.DELIBERATING
        assert thought(ana).false_matches == 0


def test_words_nobody_has_read_yet_wait_for_a_reading_before_they_count_for_or_against():
    host = Host()
    unread = replace(said("rae", "w1", START + HOUR, "Rain, and the watering"), claims=None)
    ana = host.start(profile())
    brainstorm(ana)
    ana.step(START + HOUR, [unread])
    assert thought(ana).stopped is StopCause.NO_EVIDENCE
    assert thought(ana).false_matches == 0
    reading = said("ana", "read1", START + 2 * HOUR, "", ASKED, interprets=(unread.ref,))
    ana.step(START + 2 * HOUR, [reading])
    assert thought(ana).status is ThoughtStatus.DELIBERATING


def test_a_reading_that_claims_nothing_still_leaves_the_words_that_name_the_matter():
    with start() as ana:
        brainstorm(ana)
        now = START + HOUR
        words = replace(said("rae", "w1", now, "Rain, and the watering"), claims=None)
        ana.step(now, [words])
        assert thought(ana).stopped is StopCause.NO_EVIDENCE
        ana.step(now, [said("ana", "read1", now, "", interprets=(words.ref,))])
        assert thought(ana).status is ThoughtStatus.DELIBERATING


def test_of_two_cues_at_once_the_one_to_the_point_counts():
    with start() as ana:
        brainstorm(ana)
        now = START + HOUR
        rain = said("rae", "w1", now, "It's meant to rain on my sister's wedding")
        water = said("rae", "w2", now, "And how do we water it?", ASKED)
        ana.step(now, [rain, water])
        assert (thought(ana).cue, thought(ana).status) == ("ana/o4", ThoughtStatus.DELIBERATING)


def test_a_change_is_credited_to_what_changed_it():
    idea = replace(SLOW_DRIP, return_when=(Changes(Topic("shop", "open")),))
    with start() as ana:
        brainstorm(ana, idea)
        now = START + HOUR
        shop = Claim("shop", "open", True)
        ana.step(now, [said("rae", "a", now, "Lunch"), said("rae", "b", now, "Open", shop)])
        assert thought(ana).cue == "ana/o4"


def test_a_thought_falls_with_the_input_it_came_from():
    with start() as ana:
        brainstorm(ana)
        now = START + HOUR
        ana.step(now, [said("rae", "x", now, "Never mind", corrects=(SourceRef("rae", "r2"),))])
        assert (thought(ana).stopped, thought(ana).because) == (StopCause.OBSOLETE, "ana/o2")


def test_what_was_already_so_when_it_was_parked_does_not_bring_it_back():
    conditions = (Holds(UNSOLVED), After(START + MINUTE))
    with start() as ana:
        brainstorm(ana, replace(SLOW_DRIP, suggests=None, return_when=conditions))
        ana.step(START + HOUR)
        assert thought(ana).returns == 0


def test_someone_else_solving_it_cancels_the_thought_and_a_correction_brings_it_back():
    with start() as ana:
        brainstorm(ana)
        now = START + HOUR
        ana.step(now, [said("kit", "k1", now, "Already done, I ordered drip hose", SOLVED)])
        ended = thought(ana)
        assert (ended.status, ended.stopped) == (ThoughtStatus.SETTLED, StopCause.OBSOLETE)
        assert ended.because == "ana/o3", "the record responsible is named"
        assert goal(ana).status is GoalStatus.OPEN
        later = now + HOUR
        wrong = said("kit", "k2", later, "No, wrong garden", corrects=(SourceRef("kit", "k1"),))
        ana.step(later, [wrong])
        assert thought(ana).status is ThoughtStatus.DORMANT
        ask(ana, later + HOUR)
        assert thought(ana).status is ThoughtStatus.DELIBERATING


def test_a_thought_ends_with_its_goal():
    with start() as ana:
        brainstorm(ana)
        now = START + HOUR
        ana.step(now, [said("ana", "s1", now, "", GROWING)])
        assert goal(ana).status is GoalStatus.MET
        assert thought(ana).stopped is StopCause.OBSOLETE
        assert thought(ana).because == "ana/g1"


def test_only_evidence_answers_a_question_and_it_reopens_when_that_falls():
    with start() as ana:
        brainstorm(ana, WHY, FIX)
        assert thought(ana).stopped is StopCause.NO_EVIDENCE
        now = START + HOUR
        ana.step(now, [said("kit", "k1", now, "The fuse blew", Claim(*FAULT, "fuse"))])
        assert (thought(ana).stopped, thought(ana).because) == (StopCause.ANSWERED, "ana/b2")
        assert goal(ana).status is GoalStatus.OPEN, "knowing why does not get it going"
        later = now + HOUR
        ana.step(later, [said("kit", "k2", later, "No", corrects=(SourceRef("kit", "k1"),))])
        assert thought(ana).stopped is StopCause.NO_EVIDENCE


def test_with_no_effort_it_waits_and_is_taken_up_when_there_is_some():
    with start() as ana:
        brainstorm(ana)
        ask(ana, START + HOUR, effort=0)
        assert thought(ana).stopped is StopCause.NO_BUDGET
        waiting = thought(ana)
        ana.step(START + 2 * HOUR, effort=0)
        assert thought(ana) == waiting, "waiting is not something happening"
        ana.step(START + 3 * HOUR)
        assert thought(ana).status is ThoughtStatus.DELIBERATING
        assert goal(ana).status is GoalStatus.OPEN


@pytest.mark.parametrize(
    ("condition", "comes"),
    [
        (After(START + 2 * DAY), [2]),
        (After(START + 2 * DAY, every=DAY), [2, 3, 4, 5]),
        (Holds(Claim("shop", "open", True)), [2, 5]),
        (AllOf((Holds(Claim("shop", "open", True)), After(START + 3 * DAY))), [3, 5]),
        (AllOf((Holds(Claim("shop", "open", True)), Mentions("seeds"))), [3]),
        (Changes(Topic("shop", "open")), [2, 4, 5]),
    ],
)
def test_each_kind_of_condition_brings_it_back_when_it_comes_true_and_not_while_it_stays_so(
    condition, comes
):
    idea = replace(SLOW_DRIP, suggests=None, return_when=(condition,))
    news = {
        1: ("Seeds came up", ()),
        2: ("", (Claim("shop", "open", True),)),
        3: ("We need seeds", ()),
        4: ("", (Claim("shop", "open", False),)),
        5: ("", (Claim("shop", "open", True),)),
    }
    with start() as ana:
        brainstorm(ana, idea)
        came = []
        for day, (words, claims) in news.items():
            before = thought(ana).returns
            now = START + day * DAY
            ana.step(now, [said("rae", f"d{day}", now, words or "News", *claims)])
            came += [day] * (thought(ana).returns - before)
        assert came == comes


def test_a_timed_thought_asks_for_an_opportunity_at_that_time():
    idea = replace(SLOW_DRIP, return_when=(After(START + DAY),))
    with start() as ana:
        report = brainstorm(ana, idea)
        [request] = report.requests
        assert (request.about, request.wanted_from) == ("ana/t1", START + DAY)


def test_goals_and_deadlines_come_first_and_the_rest_wait_for_a_place():
    urgent = GoalRequest("catch the train", importance=0, expires_at=START + HOUR)
    with start(extra=NARROW) as ana:
        goals = [
            said("rae", f"g{n}", START, "", goals=(g,)) for n, g in enumerate((DESIGN, urgent))
        ]
        ana.step(START, goals)
        ideas = [
            ThoughtRequest(ThoughtForm.STATEMENT, says="Clouds look like sheep"),
            ThoughtRequest(ThoughtForm.STATEMENT, says="Use a barrel", goal_id="ana/g1"),
            ThoughtRequest(ThoughtForm.STATEMENT, says="Leave now", goal_id="ana/g2"),
        ]
        now = START + MINUTE
        report = ana.step(now, [said("rae", "i", now, "Some ideas", thoughts=tuple(ideas))])
        first, second, third = report.attention
        assert [a.thought_id for a in report.attention] == ["ana/t3", "ana/t2", "ana/t1"]
        assert first.attended and first.beat == ("ana/t2", "ana/t1")
        assert not second.attended and not third.attended
        assert thought(ana, "ana/t2").status is ThoughtStatus.CANDIDATE
        ana.step(now + MINUTE)
        ana.step(now + 2 * MINUTE)
        assert thought(ana, "ana/t1").effort == 1, "it gets its turn"


def test_the_more_important_goal_comes_first():
    with start() as ana:
        vital = replace(DESIGN, importance=5)
        ana.step(
            START, [said("rae", f"g{n}", START, "", goals=(g,)) for n, g in enumerate((FIX, vital))]
        )
        ideas = tuple(
            ThoughtRequest(ThoughtForm.STATEMENT, says=id_, goal_id=id_)
            for id_ in ("ana/g1", "ana/g2")
        )
        report = ana.step(START + MINUTE, [said("rae", "i", START, "Ideas", thoughts=ideas)])
        assert [a.thought_id for a in report.attention] == ["ana/t2", "ana/t1"]


def test_a_candidate_nobody_attends_to_fades_and_a_dormant_one_without_a_goal_is_forgotten():
    idle = ThoughtRequest(ThoughtForm.STATEMENT, says="Clouds look like sheep")
    with start(extra=NARROW) as ana:
        brainstorm(ana)
        now = START + HOUR
        ask(ana, now)
        ana.step(now, [said("rae", "i", now, "Look", Claim("sky", "is", "blue"), thoughts=(idle,))])
        ana.step(now + DAY)
        assert path(ana, "ana/t2") == ["candidate", "dropped"]
    with start(extra="[memory]\nhalf_life_days = 1") as ana:
        ana.step(now, [said("rae", "i", now, "Look", Claim("sky", "is", "blue"), thoughts=(idle,))])
        ana.step(now + 3 * DAY)
        assert thought(ana).status is ThoughtStatus.DORMANT
        ana.step(now + 5 * DAY)
        assert thought(ana).status is ThoughtStatus.DROPPED


def test_recall_can_bring_a_thought_back_and_that_is_recorded_as_such():
    modules = ("similarity.lexical", "recall.cued")
    idea = replace(SLOW_DRIP, return_when=(Mentions("nothing anyone says"),))
    with start(*modules) as ana:
        brainstorm(ana, idea)
        now = START + HOUR
        ana.step(now, [said("rae", "x", now, "That barrel leaks, a drop at a time", ASKED)])
        assert (thought(ana).came_back_by, thought(ana).returns) == ("recall", 1)


def test_the_same_thought_is_formed_once_and_bad_ones_are_refused_with_reasons():
    with start() as ana:
        brainstorm(ana)
        now = START + HOUR
        again = said("ana", "again", now, "Again", thoughts=(SLOW_DRIP,))
        nonsense = ThoughtRequest(ThoughtForm.STATEMENT, about=("ana/o99",), goal_id="ana/g9")
        report = ana.step(now, [again, said("rae", "bad", now, "Hm", thoughts=(nonsense,))])
        assert len({t.id for t in ana.audit.thoughts}) == 1
        assert report.received[1].reasons == (
            "a thought is about ana/o99, which does not exist",
            "a thought serves ana/g9, which does not exist",
        )


def test_what_came_from_something_local_stays_local():
    with start() as ana:
        ana.step(START, [said("rae", "i", START, "Hush", thoughts=(WHY_ALONE,), stays_local=True)])
        assert thought(ana).stays_local


WHY_ALONE = replace(WHY, goal_id="")


# What modules may do


def misbehaving(on_run, phase=Phase.APPRAISE):
    host = Host()
    host.module("a.b", phase, on_run=on_run)
    ana = host.start(profile("a.b"))
    ana.step(START - MINUTE)
    return ana


@pytest.mark.parametrize(
    ("does", "phase"),
    [
        (lambda c: c.weights.append(Weight("ana/t1", "x", 2.0, "too much")), Phase.APPRAISE),
        (lambda c: c.weights.append(Weight("ana/t9", "x", 0.5, "nobody")), Phase.APPRAISE),
        (lambda c: c.weights.append(Weight("ana/t1", "x", 0.5, "late")), Phase.THINK),
        (lambda c: c.thoughts.append(Stop("ana/t1", StopCause.ANSWERED, "I say so")), Phase.THINK),
        (lambda c: c.thoughts.append(ThoughtRequest(ThoughtForm.STATEMENT)), Phase.THINK),
    ],
)
def test_a_module_cannot_overstep(does, phase):
    ana = misbehaving(lambda c: c.step > 1 and does(c), phase)
    now = START
    with pytest.raises(StepError):
        ana.step(now, [said("rae", "i", now, "Look", thoughts=(WHY_ALONE,))])
    assert ana.audit.thoughts == ()


def test_the_strongest_reason_counts_and_reasons_against_each_other_are_a_conflict_not_nothing():
    def weigh(context):
        reasons = {"ana/t1": (0.9, -0.9), "ana/t2": (0.4, -0.2), "ana/t3": (0.4, 0.4, 0.4)}
        for item, amounts in reasons.items():
            if any(t.id == item and t.status == "candidate" for t in context.view.thoughts):
                context.weights.extend(
                    Weight(item, f"need/{n}", a, "because") for n, a in enumerate(amounts)
                )

    host = Host()
    host.module("a.b", Phase.APPRAISE, reads=[RecordType.THOUGHTS], on_run=weigh)
    ana = host.start(profile("a.b"))
    ideas = tuple(ThoughtRequest(ThoughtForm.STATEMENT, says=says) for says in "abcd")
    report = ana.step(START, [said("rae", "i", START, "Ideas", thoughts=ideas)])
    torn, liked, mixed, neutral = report.attention
    assert [torn.thought_id, liked.thought_id] == ["ana/t1", "ana/t3"], "never a total"
    assert mixed.thought_id == "ana/t2", "a reason against breaks the tie"
    assert torn.in_conflict and not liked.in_conflict
    assert neutral.weights == () and not neutral.in_conflict


# Appraisal


def appraisals(report) -> list[dict]:
    return [n for n in report.notes if n["what"] == "appraised"]


def test_an_explanation_can_bring_relief_without_closing_the_goal_and_evidence_reopens_it():
    with start(APPRAISAL) as ana:
        brainstorm(ana, WHY, FIX)
        now = START + HOUR
        guess = Claim(*FAULT, "old age", tentative=True)
        ana.step(now, [said("kit", "k1", now, "Probably just old age", guess)])
        eased = thought(ana)
        assert (eased.status, eased.stopped) == (ThoughtStatus.SETTLED, StopCause.ACCEPTED)
        assert goal(ana).status is GoalStatus.OPEN
        ana.step(now + 30 * DAY)
        assert thought(ana) == eased, "at peace with it"
        later = now + 31 * DAY
        ana.step(later, [said("kit", "k2", later, "It was the fuse", Claim(*FAULT, "fuse"))])
        assert thought(ana).stopped is StopCause.ANSWERED
        assert goal(ana).status is GoalStatus.OPEN


def test_without_appraisal_the_same_guess_brings_no_relief():
    with start() as ana:
        brainstorm(ana, WHY, FIX)
        now = START + HOUR
        guess = Claim(*FAULT, "old age", tentative=True)
        ana.step(now, [said("kit", "k1", now, "Probably just old age", guess)])
        assert thought(ana).stopped is StopCause.NO_EVIDENCE


def test_the_values_are_kept_apart_and_no_amount_of_significance_closes_a_goal():
    vital = replace(FIX, importance=1000, expires_at=START + DAY)
    with start(APPRAISAL) as ana:
        report = brainstorm(ana, WHY, vital)
        [values] = appraisals(report)
        assert values["significance"] > 0.99
        assert values["direction"] == 0 and values["control"] == 0
        assert 0 < values["cost_of_waiting"] < 0.1
        assert values["by"] == "rules"
        assert goal(ana).status is GoalStatus.OPEN
        [attention] = report.attention
        assert [w.source for w in attention.weights] == ["appraisal", "urgency"]


def test_something_unpleasant_and_out_of_its_hands_is_avoided_and_still_comes_back():
    dreaded = replace(FIX, importance=20)
    with start(APPRAISAL) as ana:
        brainstorm(ana, WHY, dreaded)
        now = START + HOUR
        doubts = [
            said("kit", "k1", now, "The motor", Claim(*FAULT, "motor")),
            said("rae", "r9", now, "The board", Claim(*FAULT, "board")),
        ]
        ana.step(now, doubts)
        assert thought(ana).stopped is StopCause.AVOIDED
        later = now + HOUR
        ana.step(later, [said("kit", "k2", later, "The fuse", Claim(*FAULT, "fuse"))])
        assert thought(ana).stopped is StopCause.ANSWERED


def test_mood_shifts_attention_for_a_while_and_wears_off_by_time_alone():
    def mood_after(gap, steps) -> float:
        with start(APPRAISAL) as ana:
            brainstorm(ana)
            ask(ana, START + HOUR)
            for n in range(1, steps + 1):
                ana.step(START + HOUR + gap * n / steps)
            return ana.audit.module_state[APPRAISAL]["mood"]

    assert mood_after(timedelta(), 1) > 0.1
    assert mood_after(20 * HOUR, 1) == pytest.approx(mood_after(20 * HOUR, 10))
    assert mood_after(20 * HOUR, 1) < 0.001


def test_a_good_mood_favors_good_news_and_the_reason_is_named():
    with start(APPRAISAL) as ana:
        brainstorm(ana)
        report = ask(ana, START + HOUR)
        [mood] = [w for w in report.attention[0].weights if w.source == "mood"]
        assert 0 < mood.amount < 0.1


def test_appraising_costs_effort_and_stops_when_there_is_none():
    with start(APPRAISAL) as ana:
        brainstorm(ana)
        assert appraisals(ask(ana, START + HOUR, effort=1)) == []
        assert thought(ana).stopped is StopCause.NO_BUDGET


# Motivation


def test_each_mechanism_adds_its_own_reason_and_they_are_never_added_up():
    with start(APPRAISAL, MOTIVATION) as ana:
        brainstorm(ana)
        wedding(ana, START + HOUR)
        [early] = ask(ana, START + 2 * HOUR).attention
        assert 0 < next(w.amount for w in early.weights if w.source == "need/finish") < 0.1
    with start(APPRAISAL, MOTIVATION) as ana:
        brainstorm(ana)
        wedding(ana, START + HOUR)
        report = ask(ana, START + 2 * DAY)
        [attention] = report.attention
        weights = {w.source: w.amount for w in attention.weights}
        assert weights["need/finish"] == 1.0
        assert weights["need/rest"] == -0.25
        assert weights["appraisal"] == 0.5
        assert goal(ana).status is GoalStatus.OPEN


def tide(ana: Instance, values) -> list[bool]:
    """Report one value a day. Returns, for each day, whether it had a question about it."""
    had = []
    for day, value in enumerate(values, 1):
        now = START + day * DAY
        ana.step(now, [said("kit", f"d{day}", now, "", Claim("tide", "is", value))])
        latest = {t.id: t for t in ana.audit.thoughts}
        had.append(any(t.status != "settled" for t in latest.values()))
    return had


def test_curiosity_follows_what_is_becoming_clear_and_tires_of_noise_and_of_the_obvious():
    noise, constant = [n % 2 for n in range(16)], [1] * 16
    clearing = [0, 1, 0, 1, 0, 1, *[1] * 10]
    with start(MOTIVATION) as ana:
        assert not any(tide(ana, noise))
    with start(MOTIVATION) as ana:
        assert not any(tide(ana, constant))
    with start(MOTIVATION) as ana:
        had = tide(ana, clearing)
        assert any(had) and not had[-1], "it lets go once nothing more becomes clear"
        assert len({t.id for t in ana.audit.thoughts}) == 1
        assert thought(ana).stopped is StopCause.ACCEPTED


def test_doubt_becomes_a_question_of_its_own_that_evidence_then_answers():
    with start(MOTIVATION) as ana:
        now = START
        ana.step(
            now,
            [
                said("kit", "k1", now, "", Claim("gate", "is", "open")),
                said("rae", "r1", now, "", Claim("gate", "is", "shut")),
            ],
        )
        ana.step(now + MINUTE)
        assert thought(ana).formed_by == MOTIVATION
        assert thought(ana).stopped is StopCause.NO_EVIDENCE
        later = now + HOUR
        ana.step(later, [said("kit", "k2", later, "", Claim("gate", "is", "shut"))])
        assert thought(ana).stopped is StopCause.ANSWERED


def question(subject: str) -> ThoughtRequest:
    return ThoughtRequest(ThoughtForm.QUESTION, says=f"{subject}?", asks=Topic(subject, "is"))


def choose(ana: Instance, day: int, *subjects: str, answered: bool = True):
    """Put several questions at once before someone with room for one, then answer the first."""
    now = START + day * DAY
    asked = tuple(replace(question(s), says=f"{s} on day {day}?") for s in subjects)
    report = ana.step(now, [said("rae", f"q{day}", now, "Hm", thoughts=asked)])
    if answered:
        fact = Claim(subjects[0], "is", day)
        ana.step(now + MINUTE, [said("kit", f"a{day}", now + MINUTE, "", fact)])
    return report


def liking(ana: Instance, subject: str) -> list:
    return list(ana.audit.learned.get(f"{MOTIVATION}/interest/{subject}", ()))


def test_a_preference_needs_a_choice_with_an_outcome_then_changes_a_choice_and_fades():
    with start(MOTIVATION) as ana:
        choose(ana, 0, "bees")
        assert liking(ana, "bees") == [], "nothing was given up"
    with start(MOTIVATION, extra=NARROW) as ana:
        for day in range(0, 20, 5):
            choose(ana, day, "bees", "moss")
        assert liking(ana, "bees") and not liking(ana, "moss")

        def first_of(day):
            report = choose(ana, day, "rust", "bees", answered=False)
            return thought(ana, report.attention[0].thought_id).request.asks.subject

        assert first_of(25) == "bees"
        assert first_of(1500) == "rust", "unused, it is gone"


@pytest.mark.parametrize(("setting", "stays"), [("persist", True), ("withdraw", False)])
def test_correcting_what_was_behind_a_preference_follows_the_profile(setting, stays):
    with start(MOTIVATION, extra=NARROW, instance=[f'on_correction = "{setting}"']) as ana:
        choose(ana, 0, "bees", "moss")
        now = START + DAY
        ana.step(now, [said("kit", "fix", now, "No", corrects=(SourceRef("kit", "a0"),))])
        [contribution] = liking(ana, "bees")
        assert contribution.corrected
        assert (contribution.withdrawn == "") is stays


def test_a_preference_also_rests_on_what_made_the_answer_so():
    with start(MOTIVATION, extra=NARROW, instance=['on_correction = "withdraw"']) as ana:
        choose(ana, 0, "bees", "moss", answered=False)
        now = START + MINUTE
        fact = Claim("bees", "is", 0)
        ana.step(now, [said("kit", "a", now, "", fact), said("rae", "b", now, "", fact)])
        [contribution] = liking(ana, "bees")
        other = {"ana/o2": "a", "ana/o3": "b"}
        other.pop(contribution.episode)
        [behind] = [
            SourceRef(o.input.source, o.input.source_id)
            for o in ana.audit.observations
            if o.id in other
        ]
        ana.step(now + DAY, [said("rae", "x", now, "No", corrects=(behind,))])
        assert liking(ana, "bees")[0].withdrawn == "corrected"


HUNCH = ThoughtRequest(
    ThoughtForm.STATEMENT, says="Maybe not", imagined=True, doubts=(Topic("bees", "is"),)
)


def test_when_a_doubt_is_lifted_the_preference_rests_on_the_evidence_not_on_the_doubt():
    """The answer then names the doubt as its latest cause, and a thought teaches nothing."""
    with start(MOTIVATION, extra=NARROW) as ana:
        for name in ("a", "b"):
            ana.step(START, [said("kit", name, START, "", Claim("bees", "is", "out"))])
        ana.step(START, [said("rae", "h", START, "Hm", thoughts=(HUNCH,))])
        choose(ana, 1, "bees", "moss", answered=False)
        assert liking(ana, "bees") == []
        now = START + 2 * DAY
        ana.step(now, [said("rae", "n", now, "Never mind", corrects=(SourceRef("rae", "h"),))])
        [belief] = [b for b in ana.audit.beliefs if b.topic == HUNCH.doubts[0]][-1:]
        assert (belief.status, belief.because) == ("held", "ana/t1")
        assert [c.episode for c in liking(ana, "bees")] == ["ana/o2"], "the latest evidence"


def test_an_answer_that_is_doubted_at_once_teaches_nothing_until_it_stands():
    def doubts(context):
        if context.step == 2:
            context.thoughts.append(replace(HUNCH, about=("ana/o2",)))

    host = Host(tuple(BUILT_IN))
    host.module("a.doubts", Phase.MAINTAIN, on_run=doubts)
    with host.start(profile("a.doubts", MOTIVATION, extra=NARROW)) as ana:
        choose(ana, 0, "bees", "moss")
        assert liking(ana, "bees") == []
        now = START + DAY
        ana.step(now, [said("kit", "sure", now, "", Claim("bees", "is", "out"))])
        ana.step(now + MINUTE)
        assert [c.episode for c in liking(ana, "bees")] == ["ana/o3"]


def test_a_choice_that_led_nowhere_counts_against_the_subject():
    with start(MOTIVATION, extra=NARROW) as ana:
        bees = ThoughtRequest(ThoughtForm.STATEMENT, says="Bees!", return_when=(Mentions("rain"),))
        now = START
        ana.step(
            now, [said("rae", "i", now, "Look", Claim("bees", "are", "out"), thoughts=(bees,))]
        )
        later = now + HOUR
        other = said(
            "rae", "j", later, "Moss", Claim("moss", "is", "wet"), thoughts=(question("moss"),)
        )
        wedding_input = said("rae", "w", later, "Rain on the wedding")
        ana.step(later, [other, wedding_input])
        ana.step(later + MINUTE)
        assert [c.toward for c in liking(ana, "bees")] == [0.0]


# Everything together


def test_with_the_modules_off_nothing_is_weighed_noted_or_learned():
    with start() as ana:
        brainstorm(ana)
        report = ask(ana, START + HOUR)
        assert report.notes == () and report.attention[0].weights == ()
        assert ana.audit.module_state == {} and ana.audit.learned == {}


def test_a_thought_survives_a_restart_and_replays_exactly():
    text = profile(APPRAISAL, MOTIVATION)
    resolved = resolve(parse_profile(text), BUILT_IN)
    with Instance(resolved) as ana:
        brainstorm(ana)
        wedding(ana, START + HOUR)
        saved, waiting = ana.snapshot(), thought(ana)
        ask(ana, START + 2 * HOUR)
        whole = thought(ana)
        assert replay(ana.trace, resolved).difference is None
    with Instance.restore(resolved, saved) as again:
        assert thought(again) == waiting
        ask(again, START + 2 * HOUR)
        assert thought(again) == whole
