"""Does the field tell its five relations apart, and form and drop regions for stated reasons?"""

from datetime import timedelta

import pytest
from host import Host, at, profile, service, told
from workshop import DOOR, LOCKED, MODULES, OPEN, live_through, memory, workdays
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
    SourceRef,
    Topic,
    parse_profile,
    replay,
    resolve,
)

SIDE = Option(Effect("walk", "to the side door", affects="ana"), relies_on=(OPEN,))
FRONT = Option(Effect("walk", "to the front door", affects="ana"))
FIELD = ("field.latent", "memory.interstitial")
WITH_WORDS = (*FIELD, "similarity.lexical")
RECALL = ("recall.cued", "relations.links", "recall.spreading")
EVERYTHING_ON = (*MODULES, "field.latent", "similarity.lexical", *RECALL)
EFFORT = "[budget]\neffort = 5000"
KEY = Topic("shed key", "place")


def start(*modules, extra=EFFORT, development="", **settings) -> Instance:
    text = profile(*modules, extra="\n".join([memory(**settings), extra]), development=development)
    return Instance(resolve(parse_profile(text), BUILT_IN))


def field(ana) -> dict:
    return ana.audit.module_state["field.latent"]


def relation(ana, first, second) -> tuple[str, str]:
    state, why, _ = field(ana)["relations"][f"ana/o{first}|ana/o{second}"]
    return state, why


def notes(report, what) -> list[dict]:
    return [note for note in report.notes if note["what"] == what]


def says(number, *claims, minute=0, **more):
    return told("bea", f"m{number}", "08:00", *claims, captured_at=at(f"08:{minute:02}"), **more)


# The side door


@pytest.mark.parametrize("layout", ["pool", "regions", "spaces"])
def test_the_exception_is_found_and_changes_the_choice_in_every_layout(layout):
    sizes = {"settled": 6, "staged": 4, "working": 4}
    with start(*EVERYTHING_ON, layout=layout, **sizes) as ana:
        live_through(ana, workdays(18))
        (region,) = field(ana)["regions"]
        today = a_morning(18, goals=(GoalRequest("get in", options=(SIDE, FRONT)),))
        report = ana.step(today.captured_at, [today], may_offer=True)
        held = len(ana.audit.holdings)
        assert replay(ana.trace, ana._resolved).difference is None

    assert "ana/o5" not in region["members"], "the locked day is not one of the ordinary ones"
    assert len(region["members"]) == 12
    assert "ana/o5" in [r.record_id for r in report.recalled if r.included]
    assert report.offers[0].effect == FRONT.effect
    assert "ana/o5 went differently" in report.decision.reason
    assert held <= sum(sizes.values()) + len(ana.audit.beliefs) + len(ana.audit.goals)


def test_the_locked_day_is_kept_apart_from_the_open_ones_with_the_reason():
    with start(*WITH_WORDS) as ana:
        live_through(ana, workdays(5))
        assert relation(ana, 4, 5) == (
            "exclusive null",
            "side door state was open and locked, apart in friday deliveries",
        )
        assert relation(ana, 3, 4) == ("attract", "both say side door state was open")
        assert field(ana)["unplaced"] == ["ana/o5"]


# Five relations


def test_the_five_relations_are_told_apart():
    kettle = Claim("kettle", "state", "hot")
    with start(*WITH_WORDS) as ana:
        inputs = [
            says(1, Claim(*KEY, "drawer"), minute=1),
            says(2, Claim(*KEY, "hook"), minute=2),
            says(3, Claim(*KEY, "hook"), Claim("bea", "mood", "calm"), minute=3),
            says(4, kettle, minute=4),
        ]
        ana.step(at("09:00"), inputs)
        assert relation(ana, 1, 2) == ("repel", "shed key place was drawer and hook")
        assert relation(ana, 1, 3)[0] == "exclusive null"
        assert relation(ana, 2, 3)[0] == "attract"
        assert relation(ana, 2, 4) == ("null", "nothing in common")
        # Words that sound alike nominate the pair, and that is all they do.
        hum = [says(n, content="The pump hums in the cellar", claims=()) for n in (5, 6)]
        ana.step(at("09:10"), hum)
        assert relation(ana, 5, 6)[0] == "not evaluated"


def test_the_same_thing_said_of_two_things_is_kept_apart_however_alike_it_sounds():
    with start(*WITH_WORDS) as ana:
        solar = says(1, Claim("solar battery", "charge", "low"), content="The battery is low")
        scooter = says(2, Claim("scooter battery", "charge", "low"), content="The battery is low")
        ana.step(at("09:00"), [solar, scooter])
        assert relation(ana, 1, 2) == (
            "exclusive null",
            "charge of solar battery and of scooter battery",
        )


def test_a_conflict_far_apart_in_time_is_a_change_and_not_a_tension():
    with start(*WITH_WORDS) as ana:
        early = told("bea", "m1", "06:00", Claim(*KEY, "drawer"))
        ana.step(at("09:00"), [early, told("bea", "m2", "09:00", Claim(*KEY, "hook"))])
        assert relation(ana, 1, 2)[0] == "exclusive null"


EMBED = service("embed") + "\n[budget]\ninference_calls = 9\neffort = 5000"


def test_a_comparison_that_failed_stays_not_evaluated_until_it_succeeds():
    with start(*FIELD, "similarity.embedding", extra=EMBED) as ana:
        ana.step(at("09:00"), [says(1, OPEN), says(2, OPEN)])
        asked = [w for w in ana.audit.work if w.status == "sent"]
        assert relation(ana, 1, 2) == ("not evaluated", "not compared yet")
        down = [Answer(w.id, AnswerOutcome.UNAVAILABLE) for w in asked]
        ana.step(at("09:01"), answers=down)
        assert relation(ana, 1, 2) == ("not evaluated", "not compared yet")
        again = ana.step(at("09:10")).questions
        ana.step(
            at("09:11"), answers=[Answer(w.id, AnswerOutcome.OK, numbers=(1.0,)) for w in again]
        )
        assert relation(ana, 1, 2)[0] == "attract"


def test_running_out_of_effort_leaves_pairs_not_evaluated_and_they_are_taken_up_later():
    with start(*WITH_WORDS, extra="") as ana:
        ana.step(at("09:00"), [says(n, OPEN) for n in range(1, 4)], effort=8)
        left = [r for r in field(ana)["relations"].values() if r[1] == "no effort left"]
        assert left
        assert {r[0] for r in left} == {"not evaluated"}
        ana.step(at("09:01"))
        assert {r[0] for r in field(ana)["relations"].values()} == {"attract"}


# Regions


def test_a_region_forms_when_there_is_enough_of_it_and_not_before():
    with start(*WITH_WORDS) as ana:
        early = ana.step(at("09:00"), [says(1, OPEN), says(2, OPEN)])
        assert notes(early, "region formed") == []
        assert [n["reason"] for n in notes(early, "not ready")] == ["only 2 of 3 points"]
        assert field(ana)["unplaced"] == ["ana/o1", "ana/o2"]
        assert {h.space for h in ana.audit.holdings if h.record_id == "ana/o1"} == {"staged"}
        formed = ana.step(at("09:01"), [says(3, OPEN)])
        assert notes(formed, "region formed")[0]["points"] == ["ana/o1", "ana/o2", "ana/o3"]
        assert field(ana)["unplaced"] == []


def about(number, *facts):
    return says(number, *(Claim("shed", fact, True) for fact in facts))


def test_a_day_that_differs_in_what_is_steady_does_not_join_however_much_else_agrees():
    usual = [Claim("shed", "dry", True), Claim("shed", "tidy", True)]
    with start(*WITH_WORDS) as ana:
        ana.step(at("09:00"), [says(n, OPEN, *usual) for n in range(1, 4)])
        odd = told("bea", "odd", "09:10", LOCKED, *usual, Claim("weather", "is", "stormy"))
        ana.step(at("09:10"), [odd])
        assert relation(ana, 3, 4) == (
            "exclusive null",
            "side door state was open and locked, apart in weather is",
        )
        assert field(ana)["regions"][0]["members"] == ["ana/o1", "ana/o2", "ana/o3"]
        assert field(ana)["unplaced"] == ["ana/o4"]


def test_a_group_that_comes_apart_when_expanded_is_refused():
    with start(*WITH_WORDS) as ana:
        loose = [about(n, "dry", *(f"part {n}{i}" for i in range(4))) for n in range(1, 4)]
        report = ana.step(at("09:00"), loose)
        assert relation(ana, 1, 2)[0] == "attract"
        assert notes(report, "not ready")[0]["reason"] == "it comes apart when expanded"
        assert field(ana)["regions"] == []


def test_a_group_that_would_draw_in_a_stranger_when_compressed_is_refused():
    with start(*WITH_WORDS) as ana:
        points = [
            about(1, "dry", "locked"),
            about(2, "dry", "tidy"),
            about(3, "dry", "tidy"),
            about(4, "tidy"),
        ]
        report = ana.step(at("09:00"), points)
        (refused,) = notes(report, "not ready")
        assert refused["points"] == ["ana/o1", "ana/o2", "ana/o3"]
        assert refused["reason"] == "ana/o4 would be drawn in when compressed"


def test_a_region_survives_one_correction_and_dissolves_when_too_little_is_left():
    def wrong(number):
        return told("bea", f"fix{number}", "09:00", corrects=(SourceRef("bea", f"m{number}"),))

    with start(*WITH_WORDS) as ana:
        ana.step(at("09:00"), [says(n, OPEN) for n in range(1, 4)])
        ana.step(at("09:01"), [wrong(1)])
        assert field(ana)["regions"][0]["members"] == ["ana/o2", "ana/o3"]
        report = ana.step(at("09:02"), [wrong(2)])
        assert notes(report, "region dissolved")[0]["reason"] == "too little of it still counts"
        assert field(ana)["regions"] == []
        assert field(ana)["unplaced"] == ["ana/o3"]
        # The corrections were the mistake. Both days count again, and the region comes back.
        undo = [
            told("bea", f"undo{n}", "09:03", corrects=(SourceRef("bea", f"fix{n}"),))
            for n in (1, 2)
        ]
        report = ana.step(at("09:03"), undo)
        assert len(notes(report, "region formed")) == 1


class Scripted:
    """A similarity that says what the test tells it, and counts how often it is asked."""

    alike_from = 0.2

    def __init__(self) -> None:
        self.alike = 0.9
        self.asked = 0

    def between(self, first, second):
        self.asked += 1
        return self.alike

    def knows(self, record_id):
        return True


def scripted(*modules, extra=EFFORT):
    host, similarity = Host(specs=tuple(BUILT_IN)), Scripted()
    host.module(
        "similarity.scripted",
        Phase.RECALL,
        provides=["similarity"],
        on_run=lambda context: context.provided.update(similarity=similarity),
    )
    return host.start(profile("similarity.scripted", *modules, extra=extra)), similarity


def test_a_region_whose_members_drift_apart_dissolves_and_does_not_flicker():
    ana, similarity = scripted(*FIELD)
    loose = [about(n, "dry", *(f"part {n}{i}" for i in range(4))) for n in range(1, 4)]
    ana.step(at("09:00"), loose)
    assert len(field(ana)["regions"]) == 1
    similarity.alike = 0.45  # too loose to form a region, close enough to keep one
    ana.step(at("09:01"))
    assert len(field(ana)["regions"]) == 1
    similarity.alike = 0.2
    report = ana.step(at("09:02"))
    assert notes(report, "region dissolved")[0]["reason"] == "its members drifted apart"
    similarity.alike = 0.45
    ana.step(at("09:03"))
    assert field(ana)["regions"] == []


def test_the_simple_baseline_gives_every_stranger_its_own_region_at_once():
    settings = EFFORT + '\n[settings."field.latent"]\nformation = "resonance"'
    with start(*WITH_WORDS, extra=settings) as ana:
        ana.step(at("09:00"), [says(1, OPEN), says(2, Claim("kettle", "state", "hot"))])
        ana.step(at("09:01"), [says(3, OPEN)])
        members = [region["members"] for region in field(ana)["regions"]]
        assert members == [["ana/o1", "ana/o3"], ["ana/o2"]]


# What the field may not do


def test_with_the_field_off_nothing_is_compared_written_or_staged():
    ana, similarity = scripted("memory.interstitial")
    live_through(ana, workdays(4))
    assert similarity.asked == 0
    assert "field.latent" not in ana.audit.module_state
    assert {h.space for h in ana.audit.holdings} == {"settled"}
    assert ana.audit.learned == {}
    assert all(entry.get("notes", []) == [] for entry in ana.trace.entries)

    on, similarity = scripted(*FIELD)
    live_through(on, workdays(4))
    assert similarity.asked > 0, "the count above means something"


def test_the_field_changes_no_belief_pattern_or_evidence_count():
    def run(*extra):
        with start(*MODULES, "similarity.lexical", "recall.cued", *extra, context=50) as ana:
            live_through(ana, workdays(12))
            last = a_morning(14, OPEN)
            report = ana.step(last.captured_at, [last])
            counts = {r.record_id: r.evidence for r in report.recalled}
            return ana.audit.beliefs, ana.audit.patterns, counts, report

    beliefs, patterns, counts, _ = run()
    same_beliefs, same_patterns, same_counts, report = run("field.latent")
    assert any("field" in r.routes for r in report.recalled), "the field did contribute"
    assert (beliefs, patterns) == (same_beliefs, same_patterns)
    assert all(same_counts[id_] == n for id_, n in counts.items() if id_ in same_counts)


def test_a_conflicting_record_is_weakened_and_never_hidden():
    claims = says(1, Claim(*KEY, "drawer"), minute=1), says(2, Claim(*KEY, "hook"), minute=2)

    def recalled(*modules):
        with start("similarity.lexical", "recall.cued", *modules) as ana:
            ana.step(at("09:00"), claims)
            question = told("cy", "q", "09:05", content="Where is the shed key?", claims=())
            report = ana.step(at("09:05"), [question])
            return {r.record_id: r for r in report.recalled}

    alone, together = recalled("memory.interstitial"), recalled(*FIELD)
    # More than the little that staged things fade in five minutes.
    assert together["ana/o1"].activation < alone["ana/o1"].activation * 0.9
    assert together["ana/o1"].activation >= alone["ana/o1"].activation / 2
    assert "conflict" in together["ana/o1"].routes
    assert together["ana/o1"].included


def test_one_region_cannot_fill_the_list():
    with start(*WITH_WORDS, "recall.cued", context=50) as ana:
        ana.step(at("09:00"), [says(n, OPEN) for n in range(1, 13)])
        report = ana.step(at("09:01"), [told("cy", "q", "09:01", OPEN)])
        through_field = [r for r in report.recalled if "field" in r.routes]
        assert 0 < len(through_field) <= 3


def test_being_recalled_together_ties_points_once_per_episode_and_not_while_frozen():
    def ties(development):
        modules = (*WITH_WORDS, "recall.cued")
        with start(*modules, development=development, context=50) as ana:
            ana.step(at("09:00"), [says(1, OPEN), says(2, OPEN)])
            for minute in (1, 2):
                cue = told("cy", f"q{minute}", f"09:0{minute}", content="side door?", claims=())
                ana.step(at(f"09:0{minute}"), [cue])
            ana.step(at("09:05"))  # nothing new happened, so nothing is learned
            return ana.audit.learned.get("field.latent/tie/ana/o1|ana/o2", ())

    assert [item.episode for item in ties("live")] == ["ana/o3", "ana/o4"]
    assert ties("frozen") == ()


def test_only_points_that_attract_are_tied_by_being_recalled_together():
    with start(*WITH_WORDS, "recall.cued") as ana:
        ana.step(at("06:30"), [told("bea", "m1", "06:00", Claim(*KEY, "drawer"))])
        ana.step(at("09:00"), [told("bea", "m2", "09:00", Claim(*KEY, "hook"))])
        cue = told("cy", "q", "09:05", content="Where is the shed key?", claims=())
        report = ana.step(at("09:05"), [cue])
        assert {"ana/o1", "ana/o2"} <= {r.record_id for r in report.recalled}
        assert relation(ana, 1, 2)[0] == "exclusive null"
        assert ana.audit.learned == {}


def test_recall_alone_cannot_forge_a_region_because_the_pull_on_a_point_saturates():
    ana, similarity = scripted(*FIELD, "recall.cued")
    similarity.alike = 0.0
    loose = [about(n, "dry", *(f"part {n}{i}" for i in range(2))) for n in range(1, 4)]
    ana.step(at("09:00"), loose)
    for minute in range(1, 21):
        time = f"09:{minute:02}"
        ana.step(at(time), [told("cy", f"q{minute}", time, content="the shed?", claims=())])
    ties = [name for name in ana.audit.learned if "/tie/" in name]
    assert len(ties) == 3
    assert len(ana.audit.learned[ties[0]]) > 5
    assert field(ana)["regions"] == []


def test_a_field_with_a_long_history_replays_exactly():
    with start(*EVERYTHING_ON, settled=6, staged=3) as ana:
        live_through(ana, workdays(12))
        odd = told("cy", "x", "09:00", LOCKED, Claim("cy", "mood", "calm"))
        later = at("09:00", 14) + timedelta(days=2)
        ana.step(later, [odd])
        assert ana.audit.history(DOOR)
        assert replay(ana.trace, ana._resolved).difference is None
