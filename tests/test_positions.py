"""Do points with real positions move as their relations say, and only then?"""

import math

import pytest
from host import at, profile, service, told
from test_field import (
    EVERYTHING_ON,
    FIELD,
    LOCKED,
    OPEN,
    WITH_WORDS,
    about,
    field,
    notes,
    says,
    scripted,
    start,
)
from workshop import live_through, memory, workdays

from mcr import (
    BUILT_IN,
    Answer,
    AnswerOutcome,
    Instance,
    ModuleStartError,
    SourceRef,
    parse_profile,
    replay,
    resolve,
)
from mcr.modules.layout import Layout

TABLE = '[settings."field.latent"]\ngeometry = "positions"\n'
EFFORT = "[budget]\neffort = 5000\n"
POSITIONS = EFFORT + TABLE


def layout(*homes, dimensions=2) -> Layout:
    places = {name: list(at) for name, at in zip("abcdef", homes, strict=False)}
    return Layout(dimensions, dict(places), dict(places))


def distance(space: Layout, first: str, second: str) -> float:
    return 1 - space.closeness(first, second)


# The layout by itself


def test_a_new_point_lands_where_its_closeness_says():
    space = layout((0.0, 0.0), (0.6, 0.0))
    off = space.settle("n", {"a": 0.5, "b": 0.5})
    assert distance(space, "n", "a") == pytest.approx(0.5, abs=0.01)
    assert distance(space, "n", "b") == pytest.approx(0.5, abs=0.01)
    assert off < 0.01


def test_the_first_point_and_a_twin_of_it_lie_in_one_place():
    space = Layout(3, {}, {})
    assert space.settle("a", {}) == 0
    space.settle("b", {"a": 1.0})
    assert space.closeness("a", "b") == 1


def test_a_stranger_lands_out_of_reach_of_everything():
    space = layout((0.0, 0.0), (0.4, 0.0), (0.0, 0.4))
    assert space.settle("n", {"a": 0.0, "b": 0.0, "c": 0.0}) == pytest.approx(0, abs=0.01)
    assert all(space.closeness("n", other) <= 0.01 for other in "abc")


def test_strangers_need_not_all_be_equally_far_away():
    """On a line only two neighbors can be at a distance of exactly 1, yet nothing is wrong."""
    space = Layout(1, {}, {})
    off = [space.settle(str(n), {str(m): 0.0 for m in range(n)}) for n in range(6)]
    assert max(off) < 0.05


def test_what_cannot_be_laid_out_is_reported():
    space = layout((0.0, 0.0), (3.0, 0.0))
    assert space.settle("n", {"a": 1.0, "b": 1.0}) > 0.4


def test_attraction_draws_two_points_together_up_to_a_limit():
    space = layout((0.0, 0.0), (0.8, 0.0))
    for _ in range(5):
        space.move({("a", "b"): 0.3}, {})
    assert distance(space, "a", "b") == pytest.approx(0.8 * 0.7, abs=1e-4)


def test_repulsion_moves_two_points_apart_up_to_a_limit_even_from_one_place():
    space = layout((0.0, 0.0), (0.2, 0.0))
    for _ in range(5):
        space.move({}, {("a", "b"): 0.3})
    assert distance(space, "a", "b") == pytest.approx(0.5, abs=1e-4)
    space = layout((0.0, 0.0), (0.0, 0.0))
    space.move({}, {("a", "b"): 0.3})
    assert distance(space, "a", "b") == pytest.approx(0.3, abs=1e-4)


def test_whoever_is_not_drawn_or_pushed_stays_exactly_where_it_was():
    places = {"a": [0.0, 0.0], "b": [0.8, 0.0], "c": [0.3, 0.1]}
    space = Layout(2, dict(places), places)
    space.move({("a", "b"): 0.3}, {})
    assert places["c"] == [0.3, 0.1]
    assert places["a"] != [0.0, 0.0]


def test_a_point_that_is_drawn_takes_its_distance_from_others_along():
    """This is what closeness alone cannot do: a tie to one point changes the way to another."""
    space = layout((0.0, 0.0), (0.8, 0.0), (0.0, 0.5))
    before = space.closeness("a", "c")
    space.move({("a", "b"): 0.3}, {})
    assert space.closeness("a", "c") != before


def test_the_limit_on_attraction_is_no_wall_that_keeps_points_apart():
    """Something else pushes one of them closer than their tie alone would have."""
    space = layout((0.0, 0.0), (0.8, 0.0), (-0.1, 0.0))
    space.move({("a", "b"): 0.3}, {("a", "c"): 0.5})
    assert distance(space, "a", "b") < 0.55
    assert distance(space, "a", "c") >= 0.6 - 1e-4


def test_two_points_that_belong_together_but_were_never_used_together_do_not_drag():
    places = {"a": [0.0, 0.0], "b": [0.8, 0.0], "c": [-0.5, 0.0]}
    Layout(2, dict(places), places).move({("a", "b"): 0.3, ("a", "c"): 0.0}, {})
    assert places["c"] == [-0.5, 0.0]


def test_many_ties_on_one_point_settle_down():
    ring = [(0.8 * math.cos(n / 10), 0.8 * math.sin(n / 10)) for n in range(5)]
    space = layout((0.0, 0.0), *ring)
    space.move({("a", other): 0.3 for other in "bcdef"}, {})
    assert all(distance(space, "a", other) <= 0.56 + 1e-4 for other in "bcdef")
    assert all(distance(space, "a", other) > 0.4 for other in "bcdef")


def test_when_the_reason_to_move_is_gone_the_point_is_home_again():
    space = layout((0.0, 0.0), (0.8, 0.0))
    space.move({("a", "b"): 0.3}, {})
    space.move({}, {})
    assert distance(space, "a", "b") == pytest.approx(0.8)


def test_a_point_that_is_dropped_is_close_to_nothing():
    space = layout((0.0, 0.0), (0.1, 0.0))
    space.keep(["a"])
    assert ("b" in space, space.closeness("a", "b")) == (False, 0.0)


# In the field


def places(ana) -> dict:
    return field(ana)["places"]


def gap(ana, first: int, second: int) -> float:
    return math.dist(places(ana)[f"ana/o{first}"], places(ana)[f"ana/o{second}"])


def twins(days: int):
    lived = []
    for geometry in ("closeness", "positions"):
        extra = EFFORT + TABLE.replace("positions", geometry)
        with start(*EVERYTHING_ON, extra=extra) as ana:
            live_through(ana, workdays(days))
            assert replay(ana.trace, ana._resolved).difference is None
            lived.append(ana)
    return lived


def test_two_individuals_live_the_same_history_with_different_geometries():
    plain, placed = twins(40)
    [region] = field(plain)["regions"]
    [same] = field(placed)["regions"]
    assert same["members"] == region["members"], "a clear case comes out the same"
    assert "ana/o5" not in same["members"]
    assert "places" not in field(plain)
    assert set(same["members"]) <= places(placed).keys()

    def recalled(ana):
        return [
            [(r["record_id"], round(r["activation"], 3)) for r in entry["recalled"]]
            for entry in ana.trace.entries
            if entry["kind"] == "step"
        ]

    assert recalled(plain) != recalled(placed)


def test_leaving_the_geometry_out_means_closeness():
    with start(*WITH_WORDS) as usual, start(*WITH_WORDS, extra=EFFORT + TABLE) as placed:
        for ana in (usual, placed):
            ana.step(at("09:00"), [says(1, OPEN)])
        assert ("places" in field(usual), "places" in field(placed)) == (False, True)


def test_the_layout_says_how_well_it_matches_the_closeness_it_came_from():
    with start(*WITH_WORDS, extra=POSITIONS) as ana:
        items = [about(1, "dry"), about(2, "dry"), about(3, "wet", "windy")]
        report = ana.step(at("09:00"), items)
    found = notes(report, "laid out")
    assert [(n["point"], n["against"]) for n in found] == [
        ("ana/o1", 0),
        ("ana/o2", 1),
        ("ana/o3", 2),
    ]
    assert all(0 <= n["off_by"] < 0.05 for n in found)


def test_a_conflict_pushes_two_points_apart_and_correcting_it_brings_them_back():
    with start(*WITH_WORDS, extra=POSITIONS) as ana, start(*WITH_WORDS, extra=EFFORT) as plain:
        for one in (ana, plain):
            one.step(at("09:00"), [says(1, OPEN)])
            one.step(at("09:01"), [says(2, LOCKED)])
        homes = field(ana)["homes"]
        assert gap(ana, 1, 2) == pytest.approx(
            math.dist(homes["ana/o1"], homes["ana/o2"]) + 0.3, abs=1e-3
        )
        undone = told("bea", "m3", "09:02", corrects=(SourceRef("bea", "m2"),))
        ana.step(at("09:02"), [undone])
        assert "ana/o2" not in places(ana)
        assert places(ana)["ana/o1"] == field(ana)["homes"]["ana/o1"]


def test_unrelated_and_unevaluated_points_stay_at_home():
    with start(*WITH_WORDS, extra=POSITIONS) as ana:
        ana.step(at("09:00"), [says(1, OPEN), about(2, "dry"), about(3, "wet", "windy")])
        states = {relation[0] for relation in field(ana)["relations"].values()}
        assert "null" in states
        assert not states & {"attract", "repel"}
        assert places(ana) == field(ana)["homes"]


def test_being_recalled_together_draws_points_nearer():
    with start(*EVERYTHING_ON, extra=POSITIONS) as ana:
        live_through(ana, workdays(18))
        state = field(ana)
        moved = [id_ for id_, home in state["homes"].items() if state["places"][id_] != home]
        assert moved
        closer = further = 0
        for key, relation in state["relations"].items():
            first, second = key.split("|")
            if relation[0] == "attract" and {first, second} <= set(moved):
                now = math.dist(state["places"][first], state["places"][second])
                home = math.dist(state["homes"][first], state["homes"][second])
                closer, further = closer + (now < home - 1e-5), further + (now > home + 1e-5)
        assert closer > further


def test_without_effort_a_point_has_no_place_until_a_later_step():
    with start(*WITH_WORDS, extra=POSITIONS) as ana:
        ana.step(at("09:00"), [about(n, "dry") for n in range(1, 4)], effort=9)
        assert len(places(ana)) < 3
        assert field(ana)["regions"] == []
        ana.step(at("09:01"))
        assert len(places(ana)) == 3
        assert len(field(ana)["regions"]) == 1


@pytest.mark.parametrize("formation", ["staged", "resonance"])
def test_a_point_gets_its_place_once_its_likeness_is_known(formation):
    extra = "\n".join(
        [
            memory(),
            "[budget]\neffort = 5000\ninference_calls = 9",
            service("embed"),
            TABLE + f'formation = "{formation}"',
        ]
    )
    text = profile(*FIELD, "similarity.embedding", extra=extra)
    with Instance(resolve(parse_profile(text), BUILT_IN)) as ana:
        report = ana.step(at("09:00"), [about(1, "dry"), about(2, "dry")])
        assert places(ana) == {}
        answers = [
            Answer(work.id, AnswerOutcome.OK, numbers=(1.0, 0.0), model="m")
            for work in report.questions
        ]
        ana.step(at("09:01"), answers=answers)
        assert len(places(ana)) == 2
        assert gap(ana, 1, 2) < 0.01


def test_a_place_once_taken_does_not_follow_a_changing_likeness():
    ana, similarity = scripted(*FIELD, extra=POSITIONS)
    with ana:
        loose = [about(n, "dry", *(f"part {n}{i}" for i in range(4))) for n in range(1, 4)]
        ana.step(at("09:00"), loose)
        before = places(ana)
        similarity.alike = 0.2
        ana.step(at("09:01"))
        assert places(ana) == before


def test_a_member_that_faded_keeps_its_place():
    with start(*EVERYTHING_ON, extra=POSITIONS, half_life_days=2) as ana:
        live_through(ana, workdays(30))
        members = {id_ for region in field(ana)["regions"] for id_ in region["members"]}
        assert members
        assert members <= places(ana).keys()


@pytest.mark.parametrize("bad", ['geometry = "sphere"', 'geometry = "positions"\ndimensions = 0'])
def test_a_geometry_that_makes_no_sense_is_refused(bad):
    table = f'[settings."field.latent"]\n{bad}\n'
    with pytest.raises(ModuleStartError) as caught:
        start(*WITH_WORDS, extra=table)
    assert bad.split()[-3].strip() in str(caught.value.__cause__)


def test_a_new_point_is_laid_out_against_a_limited_number_of_others():
    """Otherwise every new day would cost more than the one before."""
    with start(*WITH_WORDS, extra=POSITIONS.replace("5000", "50000"), staged=100) as ana:
        for n in range(1, 61):
            report = ana.step(at("09:00"), [about(n, f"thing {n}")])
    [note] = notes(report, "laid out")
    assert note["against"] == 40
