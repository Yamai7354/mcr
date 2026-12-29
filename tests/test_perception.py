"""T1 attention and segmentation, and T7 tensions examined without becoming evidence."""

from datetime import timedelta

from host import at, profile, told
from workshop import memory

from mcr import (
    BUILT_IN,
    Claim,
    GoalRequest,
    Instance,
    Space,
    parse_profile,
    replay,
    resolve,
)


def start(*modules: str, **settings: object) -> Instance:
    extra = memory(**settings) if settings else ""
    return Instance(resolve(parse_profile(profile(*modules, extra=extra)), BUILT_IN))


def held_ids(instance: Instance) -> set[str]:
    return {holding.record_id for holding in instance.audit.holdings}


def test_attention_off_still_admits_every_observation_on_arrival():
    with start("memory.working", "memory.interstitial", "memory.consolidation") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "n1", "09:00", Claim("crate", "count", 3), content="Three crates.")],
        )
        assert "ana/o1" in held_ids(ana)
        assert ana.audit.module_state.get("perception.attention") in (None, {})
        assert replay(ana.trace, ana._resolved).difference is None


def test_unattended_detail_stays_in_the_audit_and_is_not_settled():
    with start(
        "perception.attention",
        "memory.working",
        "memory.interstitial",
        "memory.consolidation",
        sensory=5,
    ) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "goal",
                    "09:00",
                    content="Help plan the oven task.",
                    goals=(
                        GoalRequest("plan the oven", done_when=(Claim("oven", "solved", True),)),
                    ),
                )
            ],
        )
        ana.step(
            at("09:05"),
            [
                told(
                    "sam",
                    "noise",
                    "09:05",
                    Claim("hallway", "light", "on"),
                    content="The hallway light is on.",
                )
            ],
        )
        noise = ana.audit.observations[-1]
        assert noise.id in {o.id for o in ana.audit.observations}
        assert ana._state.attended[noise.id] == "unattended"
        assert noise.id not in held_ids(ana)
        impressions = ana.audit.module_state["perception.attention"]["impressions"]
        assert noise.id in impressions
        assert replay(ana.trace, ana._resolved).difference is None


def test_a_later_cue_can_re_attend_an_unattended_impression():
    with start("perception.attention", "memory.working", sensory=2) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "goal",
                    "09:00",
                    content="Help plan the oven task.",
                    goals=(
                        GoalRequest("plan the oven", done_when=(Claim("oven", "solved", True),)),
                    ),
                )
            ],
        )
        ana.step(
            at("09:01"),
            [told("sam", "aside", "09:01", content="Spare gasket sits behind the flour tin.")],
        )
        aside = ana.audit.observations[-1]
        assert ana._state.attended[aside.id] == "unattended"
        ana.step(at("09:02"), [told("sam", "d1", "09:02", content="Moved the step ladder.")])
        ana.step(at("09:03"), [told("sam", "d2", "09:03", content="Checked the radio.")])
        ana.step(
            at("09:10"),
            [
                told(
                    "sam",
                    "cue",
                    "09:10",
                    Claim("oven", "solved", False),
                    content="Where is the spare gasket for the oven?",
                )
            ],
        )
        assert ana._state.attended[aside.id] == "attended"
        assert aside.id in held_ids(ana)
        assert replay(ana.trace, ana._resolved).difference is None


def test_attention_never_turns_an_impression_into_a_belief():
    with start("perception.attention") as ana:
        ana.step(
            at("09:00"), [told("sam", "n1", "09:00", content="A blue folder is on the bench.")]
        )
        assert ana.audit.beliefs == ()
        notes = [note for entry in ana.trace for note in entry.get("notes", [])]
        assert any(note.get("what") == "unattended" for note in notes)


def test_segments_split_on_speaker_scope_gap_and_topic():
    with start("perception.attention", "perception.segments") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "a", "09:00", Claim("oven", "state", "hot"), content="Oven is hot.")],
        )
        ana.step(
            at("09:01"),
            [told("sam", "b", "09:01", Claim("oven", "state", "hot"), content="Still hot.")],
        )
        ana.step(
            at("09:02"),
            [told("bea", "c", "09:02", Claim("oven", "state", "hot"), content="I agree.")],
        )
        later = at("09:02") + timedelta(minutes=40)
        ana.step(
            later,
            [
                told(
                    "bea",
                    "d",
                    "09:42",
                    Claim("door", "state", "shut"),
                    content="Door is shut.",
                    captured_at=later,
                )
            ],
        )
        episodes = ana.audit.module_state["perception.segments"]["episodes"]
        reasons = [episode["reason"] for episode in episodes]
        assert reasons[0] == "the first observation"
        assert "the speaker changed" in reasons
        assert "enough time passed" in reasons or "the topic changed" in reasons
        members = [member for episode in episodes for member in episode["members"]]
        assert members == [o.id for o in ana.audit.observations]
        assert replay(ana.trace, ana._resolved).difference is None


def test_segments_off_writes_nothing():
    with start("perception.attention") as ana:
        ana.step(at("09:00"), [told("sam", "a", "09:00", content="Hello.")])
        assert "perception.segments" not in ana.audit.module_state


def test_unattended_contradiction_is_still_staged():
    extra = "\n".join(
        [
            memory(),
            '[settings."perception.attention"]',
            "places = 1",
        ]
    )
    modules = (
        "perception.attention",
        "memory.interstitial",
        "memory.consolidation",
        "memory.working",
    )
    with Instance(resolve(parse_profile(profile(*modules, extra=extra)), BUILT_IN)) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "goal",
                    "09:00",
                    content="Help plan the oven task.",
                    goals=(
                        GoalRequest("plan the oven", done_when=(Claim("oven", "solved", True),)),
                    ),
                )
            ],
        )
        ana.step(
            at("09:01"),
            [told("sam", "d1", "09:01", Claim("door", "state", "open"), content="Door open.")],
        )
        ana.step(
            at("09:02"),
            [
                told(
                    "sam",
                    "d2",
                    "09:02",
                    Claim("door", "state", "open"),
                    content="Door still open.",
                )
            ],
        )
        ana.step(
            at("09:03"),
            [
                told(
                    "sam",
                    "oven",
                    "09:03",
                    Claim("oven", "solved", False),
                    content="The oven is still unsolved.",
                ),
                told(
                    "sam",
                    "lock",
                    "09:03",
                    Claim("door", "state", "locked"),
                    content="The door is locked.",
                ),
            ],
        )
        rare = ana.audit.observations[-1]
        assert ana._state.attended[rare.id] == "unattended"
        spaces = {holding.space for holding in ana.audit.holdings if holding.record_id == rare.id}
        assert Space.STAGED in spaces
        assert rare.id in {observation.id for observation in ana.audit.observations}
        assert replay(ana.trace, ana._resolved).difference is None


def test_field_tension_is_examined_as_an_imagined_thought_not_a_belief():
    modules = (
        "memory.interstitial",
        "memory.consolidation",
        "memory.working",
        "similarity.lexical",
        "field.latent",
        "thinking.appraisal",
    )
    extra = "\n".join(
        [
            memory(),
            "[budget]",
            "inference_calls = 2",
            "[services.generate]",
            'location = "local"',
            'driver = "openai-compatible"',
            'endpoint = "http://127.0.0.1:9/v1"',
            'model = "fixture"',
        ]
    )
    with Instance(resolve(parse_profile(profile(*modules, extra=extra)), BUILT_IN)) as ana:
        ana.step(
            at("09:00"),
            [told("sam", "a", "09:00", Claim("door", "state", "open"), content="Door open.")],
        )
        ana.step(
            at("09:01"),
            [told("sam", "b", "09:01", Claim("door", "state", "shut"), content="Door shut.")],
        )
        ana.step(at("09:02"))
        notes = [note for entry in ana.trace for note in entry.get("notes", [])]
        imagined = [thought for thought in ana.audit.thoughts if thought.request.imagined]
        assert any(note.get("what") == "tension" for note in notes)
        assert imagined
        assert all(thought.request.form == "association" for thought in imagined)
        assert all(thought.request.says == "these two records conflict" for thought in imagined)
        # Field output never becomes a new factual kind of belief.
        assert all(belief.kind != "imagined" for belief in ana.audit.beliefs)
        assert replay(ana.trace, ana._resolved).difference is None


def test_appraisal_without_the_field_forms_no_tension_thought():
    with start("thinking.appraisal") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "a", "09:00", Claim("door", "state", "open"), content="Door open.")],
        )
        notes = [note for entry in ana.trace for note in entry.get("notes", [])]
        assert not any(note.get("what") == "tension" for note in notes)
        assert "field.latent" not in {run.module_id for run in ana.step(at("09:01")).ran}
