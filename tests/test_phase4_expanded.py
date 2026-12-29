"""Expanded Phase 4 contracts: sensory commitment, discovery, pressure, field and memory."""

from datetime import timedelta

from host import at, profile, service, told
from workshop import memory

from mcr import (
    BUILT_IN,
    Answer,
    AnswerOutcome,
    Claim,
    GoalRequest,
    Instance,
    SourceRef,
    Topic,
    load_profile,
    parse_profile,
    replay,
    resolve,
)
from mcr.candidates import validate


def start(
    *modules: str, perception: str = "legacy", extra: str = "", **settings: object
) -> Instance:
    bits = [memory(**settings)] if settings else []
    if extra:
        bits.append(extra)
    instance = [f'perception = "{perception}"']
    return Instance(
        resolve(
            parse_profile(profile(*modules, extra="\n".join(bits), instance=instance)),
            BUILT_IN,
        )
    )


def notes(instance: Instance) -> list[dict]:
    return [note for entry in instance.trace for note in entry.get("notes", [])]


def test_legacy_still_commits_structured_input_on_arrival():
    with start("memory.working") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "n1", "09:00", Claim("crate", "count", 3), content="Three crates.")],
        )
        assert ana.audit.beliefs
        assert ana.audit.beliefs[0].value == 3


def test_unattended_sensory_input_forms_no_belief_or_durable_hold():
    with start(
        "perception.attention",
        "memory.working",
        "memory.interstitial",
        "memory.consolidation",
        perception="sensory",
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
        assert ana._state.sensory[noise.id] == "unattended"
        assert noise.id not in ana._state.committed
        assert all(belief.topic.subject != "hallway" for belief in ana.audit.beliefs)
        held = {holding.record_id for holding in ana.audit.holdings}
        assert noise.id not in held
        assert replay(ana.trace, ana._resolved).difference is None


def test_trusted_correction_still_invalidates_in_sensory_mode():
    with start("perception.attention", perception="sensory") as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "n1",
                    "09:00",
                    Claim("crate", "count", 3),
                    content="Three crates.",
                    channel="evidence",
                )
            ],
        )
        assert ana.audit.beliefs[0].value == 3
        ana.step(
            at("09:01"),
            [
                told(
                    "sam",
                    "n2",
                    "09:01",
                    Claim("crate", "count", 4),
                    content="Correction: four crates.",
                    corrects=(SourceRef("sam", "n1"),),
                )
            ],
        )
        assert ana._state.belief(Topic("crate", "count")).value == 4


def test_zero_effort_leaves_sensory_input_pending():
    with start("perception.attention", "memory.working", perception="sensory") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "n1", "09:00", Claim("crate", "count", 3), content="Three crates.")],
            effort=0,
        )
        observation = ana.audit.observations[-1]
        assert ana._state.sensory[observation.id] == "pending"
        assert observation.id not in ana._state.committed
        assert ana.audit.beliefs == ()
        ana.step(at("09:01"))
        assert ana._state.sensory[observation.id] in {"attended", "unattended", "committed"}
        assert replay(ana.trace, ana._resolved).difference is None


def test_attention_off_restores_legacy_even_if_profile_asks_for_sensory():
    with start("memory.working", perception="sensory") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "n1", "09:00", Claim("crate", "count", 3), content="Three crates.")],
        )
        assert ana.audit.beliefs[0].value == 3


def test_forty_five_alternating_speakers_keep_unique_episode_ids():
    with start("perception.attention", "perception.segments") as ana:
        for index in range(45):
            speaker = "sam" if index % 2 == 0 else "bea"
            ana.step(
                at("09:00") + timedelta(minutes=index),
                [
                    told(
                        speaker,
                        f"m{index}",
                        "09:00",
                        content=f"Turn {index}.",
                        captured_at=at("09:00") + timedelta(minutes=index),
                    )
                ],
            )
        state = ana.audit.module_state["perception.segments"]
        ids = [episode["id"] for episode in state["episodes"]]
        dropped = [episode["id"] for episode in state.get("dropped", [])]
        all_ids = dropped + ids
        assert len(all_ids) == 45
        assert len(set(all_ids)) == 45
        snapshot = ana.snapshot()
        restored = Instance.restore(ana._resolved, snapshot)
        assert restored.audit.module_state["perception.segments"]["next_id"] == 46
        restored.close()


def test_gap_is_measured_from_the_previous_observation():
    with start("perception.attention", "perception.segments") as ana:
        start_at = at("09:00")
        for index, minutes in enumerate((0, 20, 40)):
            when = start_at + timedelta(minutes=minutes)
            ana.step(
                when,
                [
                    told(
                        "sam",
                        f"g{index}",
                        "09:00",
                        content=f"Message {index}.",
                        captured_at=when,
                    )
                ],
            )
        episodes = ana.audit.module_state["perception.segments"]["episodes"]
        reasons = [episode["reason"] for episode in episodes]
        assert "enough time passed" not in reasons
        later = start_at + timedelta(minutes=70)
        ana.step(
            later,
            [told("sam", "g3", "09:00", content="After a pause.", captured_at=later)],
        )
        episodes = ana.audit.module_state["perception.segments"]["episodes"]
        assert episodes[-1]["reason"] == "enough time passed"


def test_attention_shift_persists_across_steps():
    extra = "\n".join([memory(), '[settings."perception.attention"]', "places = 1"])
    with Instance(
        resolve(
            parse_profile(
                profile("perception.attention", "perception.segments", extra=extra)
            ),
            BUILT_IN,
        )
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
        ana.step(at("09:01"), [told("sam", "aside", "09:01", content="A spare cloth is folded.")])
        ana.step(
            at("09:02"),
            [
                told(
                    "sam",
                    "oven",
                    "09:02",
                    Claim("oven", "solved", False),
                    content="Oven still open.",
                )
            ],
        )
        reasons = [
            episode["reason"]
            for episode in ana.audit.module_state["perception.segments"]["episodes"]
        ]
        assert "attention shifted" in reasons


def test_discovery_proposes_novel_topics_from_fixture_answers():
    extra = "\n".join(
        [
            "[budget]",
            "inference_calls = 4",
            service("generate"),
            '[settings."perception.attention"]',
            "compete = true",
        ]
    )
    with Instance(
        resolve(
            parse_profile(
                profile(
                    "perception.attention",
                    "perception.discovery",
                    extra=extra,
                    instance=['perception = "sensory"'],
                )
            ),
            BUILT_IN,
        )
    ) as ana:
        report = ana.step(
            at("10:00"),
            [told("bea", "m1", "10:00", content="The kiln glaze is celadon.")],
        )
        assert report.questions
        answer = Answer(
            report.questions[0].id,
            AnswerOutcome.OK,
            text=(
                '{"candidates":[{"subject":"kiln glaze","attribute":"color","value":"celadon",'
                '"value_type":"str","confidence":0.9,"modality":"asserted","polarity":"affirmed","span":[4,24]}]}'
            ),
        )
        ana.step(at("10:00"), answers=[answer])
        candidates = ana.audit.module_state["perception.discovery"]["candidates"]
        assert candidates[0]["subject"] == "kiln glaze"
        assert any(belief.topic.subject == "kiln glaze" for belief in ana.audit.beliefs)
        assert all(belief.status != "held" for belief in ana.audit.beliefs)
        assert candidates[0]["status"] == "tentative"
        assert all(belief.kind != "imagined" for belief in ana.audit.beliefs)


def test_questions_and_malformed_candidates_are_rejected():
    bad, reason = validate({"subject": "kiln", "attribute": "color"}, "o1")
    assert bad is None
    assert "type" in reason or "value" in reason
    question, _ = validate(
        {
            "subject": "kiln",
            "attribute": "color",
            "value": "celadon",
            "value_type": "str",
            "modality": "question",
            "confidence": 0.9,
        },
        "o1",
    )
    assert question is not None
    assert question["status"] == "discarded"


def test_exception_changes_only_the_matching_scope():
    with start("perception.attention", "memory.exceptions", perception="sensory") as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "u1",
                    "09:00",
                    Claim("gate", "usual", "open"),
                    content="The gate is usually open.",
                    channel="evidence",
                    scope="yard",
                )
            ],
        )
        ana.step(
            at("09:01"),
            [
                told(
                    "sam",
                    "e1",
                    "09:01",
                    Claim("gate", "usual", "barred"),
                    content="Tonight the yard gate is barred.",
                    channel="evidence",
                    scope="yard-night",
                )
            ],
        )
        held = ana._state.exceptions
        assert held
        item = next(iter(held.values()))
        assert item["scope"] == "yard-night"
        assert item["instead"] == "barred"
        ana.step(
            at("09:02"),
            [
                told(
                    "sam",
                    "r1",
                    "09:02",
                    Claim("gate", "usual", "open"),
                    content="The gate is open again.",
                    channel="evidence",
                    scope="yard-night",
                )
            ],
        )
        assert any(item["status"] == "reversed" for item in ana._state.exceptions.values())


def test_repeated_readings_are_not_independent_support():
    extra = "\n".join(["[budget]", "inference_calls = 4", service("decide")])
    with Instance(
        resolve(parse_profile(profile("perception.interpretation", extra=extra)), BUILT_IN)
    ) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "operator",
                    "m1",
                    "09:00",
                    Claim("part-7", "status", "missing"),
                    content="Missing.",
                )
            ],
        )
        first = ana.audit.beliefs[0]
        ana.step(
            at("09:01"),
            [
                told(
                    "perception.interpretation",
                    "r1",
                    "09:01",
                    Claim("part-7", "status", "missing"),
                    interprets=(SourceRef("operator", "m1"),),
                    content="",
                )
            ],
        )
        latest = ana.audit.beliefs[0]
        assert latest.value == first.value
        sources = {item for group in latest.support for item in group}
        assert len(sources) <= 2


def test_pressure_streams_are_independent_and_artificial_load_creates_no_experience():
    extra = "\n".join(
        [
            '[settings."resources.artificial"]',
            'kind = "cyclical"',
            "seed = 3",
            "peak = 4",
        ]
    )
    with start(
        "resources.artificial",
        "resources.pressure",
        extra=extra,
    ) as ana:
        ana.step(at("09:00"))
        first = ana.audit.module_state["resources.pressure"]["last"]
        ana.step(
            at("09:01"),
            [told("sam", "n1", "09:01", content="A cart arrived.")],
        )
        second = ana.audit.module_state["resources.pressure"]["last"]
        assert first["environmental"]["unit"] == "arrivals"
        assert second["environmental"]["value"] == 1
        assert first["computational"]["artificial"] != second["computational"]["artificial"]
        assert ana.audit.observations[-1].input.content == "A cart arrived."
        assert len(ana.audit.observations) == 1
        replayed = replay(ana.trace, ana._resolved)
        assert replayed.difference is None
        with start("resources.artificial", "resources.pressure", extra=extra) as other:
            other.step(at("09:00"))
            assert (
                other.audit.module_state["resources.artificial"]["last"]["load"]
                == first["computational"]["artificial"]
            )


def test_weighted_relations_keep_attraction_and_repulsion_apart():
    extra = "\n".join(
        [
            memory(),
            '[settings."field.latent"]',
            'relations = "weighted"',
            'geometry = "closeness"',
        ]
    )
    modules = (
        "memory.interstitial",
        "memory.consolidation",
        "memory.working",
        "similarity.lexical",
        "field.latent",
    )
    with Instance(resolve(parse_profile(profile(*modules, extra=extra)), BUILT_IN)) as ana:
        ana.step(
            at("09:00"),
            [told("sam", "a", "09:00", Claim("hatch", "state", "open"), content="Hatch open.")],
        )
        ana.step(
            at("09:01"),
            [
                told(
                    "sam",
                    "b",
                    "09:01",
                    Claim("hatch", "state", "open"),
                    content="Hatch still open.",
                )
            ],
        )
        ana.step(
            at("09:02"),
            [told("sam", "c", "09:02", Claim("hatch", "state", "shut"), content="Hatch shut.")],
        )
        weighted = ana.audit.module_state["field.latent"].get("weighted", {})
        assert weighted
        assert any(edge["attraction"] > 0 or edge["repulsion"] > 0 for edge in weighted.values())
        nuclei = ana.audit.module_state["field.latent"].get("nuclei", [])
        assert nuclei
        assert all(belief.kind != "imagined" for belief in ana.audit.beliefs)
        assert replay(ana.trace, ana._resolved).difference is None


def test_categorical_field_arm_stays_available():
    extra = memory()
    modules = (
        "memory.interstitial",
        "memory.consolidation",
        "memory.working",
        "similarity.lexical",
        "field.latent",
    )
    with Instance(resolve(parse_profile(profile(*modules, extra=extra)), BUILT_IN)) as ana:
        ana.step(
            at("09:00"),
            [told("sam", "a", "09:00", Claim("hatch", "state", "open"), content="Hatch open.")],
        )
        state = ana.audit.module_state["field.latent"]
        assert "relations" in state
        assert state.get("weighted", {}) == {}


def test_elastic_memory_counts_bytes_and_marks_loss():
    extra = "\n".join(
        [
            memory(),
            '[settings."memory.elastic"]',
            "bytes = 40",
            '[settings."perception.attention"]',
            "compete = true",
        ]
    )
    modules = (
        "perception.attention",
        "memory.working",
        "memory.elastic",
        "recall.cued",
    )
    with Instance(
        resolve(
            parse_profile(
                profile(*modules, extra=extra, instance=['perception = "sensory"'])
            ),
            BUILT_IN,
        )
    ) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "ana",
                    "n1",
                    "09:00",
                    content="The long brass fitting sits behind the unused kiln shelf tonight.",
                    channel="evidence",
                )
            ],
        )
        state = ana.audit.module_state["memory.elastic"]
        assert "cognitive_bytes" in state
        assert "audit_bytes" in state
        assert state["cognitive_bytes"] != state["audit_bytes"] or state["nodes"]


def test_impulses_do_not_create_beliefs_and_sleep_can_wake():
    with start("thinking.impulses", "resources.sleep") as ana:
        ana.step(at("09:00"), [told("sam", "n1", "09:00", content="Please look at the kiln.")])
        assert ana.audit.beliefs == ()
        assert any(note.get("what") == "impulse" for note in notes(ana))
        ana.step(at("09:01"))
        ana.step(at("09:02"))
        ana.step(at("09:03"), [told("sam", "n2", "09:03", content="Wake up.")])
        assert any(note.get("what") == "woke" for note in notes(ana))


def test_integrated_profile_runs_offline_and_replays():
    resolved = resolve(load_profile("examples/integrated.toml"), BUILT_IN)
    with Instance(resolved) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "n1",
                    "09:00",
                    Claim("kiln", "state", "hot"),
                    content="The kiln is hot.",
                    channel="evidence",
                )
            ],
        )
        assert replay(ana.trace, resolved).difference is None
        snapshot = ana.snapshot()
        restored = Instance.restore(resolved, snapshot)
        assert restored.audit.observations[0].id == ana.audit.observations[0].id
        restored.close()


def test_burst_overflow_displaces_pending_sensory_records():
    with start(
        "perception.attention",
        "memory.working",
        perception="sensory",
        sensory=2,
    ) as ana:
        ana.step(at("09:00"), effort=0)
        for index in range(4):
            ana.step(
                at("09:00") + timedelta(minutes=index + 1),
                [
                    told(
                        "sam",
                        f"b{index}",
                        "09:00",
                        content=f"Burst {index}.",
                        captured_at=at("09:00") + timedelta(minutes=index + 1),
                    )
                ],
                effort=0,
            )
        displaced = [
            observation_id
            for observation_id, status in ana._state.sensory.items()
            if status == "displaced"
        ]
        pending = [
            observation_id
            for observation_id, status in ana._state.sensory.items()
            if status == "pending"
        ]
        assert displaced
        assert len(pending) <= 2
        assert all(observation_id not in ana._state.committed for observation_id in displaced)
        assert any(note.get("what") == "displaced" for note in notes(ana))


def test_unattended_plain_words_do_not_enqueue_interpretation():
    extra = "\n".join(["[budget]", "inference_calls = 4", service("decide")])
    with Instance(
        resolve(
            parse_profile(
                profile(
                    "perception.attention",
                    "perception.interpretation",
                    extra=extra,
                    instance=['perception = "sensory"'],
                )
            ),
            BUILT_IN,
        )
    ) as ana:
        report = ana.step(
            at("10:00"),
            [told("bea", "m1", "10:00", content="The hallway light is on.")],
        )
        assert report.questions == ()
        assert ana.audit.beliefs == ()


def test_repeated_distractors_lose_competitive_influence():
    extra = "\n".join(['[settings."perception.attention"]', "compete = true", "places = 1"])
    with Instance(
        resolve(
            parse_profile(
                profile(
                    "perception.attention",
                    extra=extra,
                    instance=['perception = "sensory"'],
                )
            ),
            BUILT_IN,
        )
    ) as ana:
        for index in range(3):
            ana.step(
                at("09:00") + timedelta(minutes=index),
                [
                    told(
                        "sam",
                        f"d{index}",
                        "09:00",
                        content="The same hallway tone.",
                        captured_at=at("09:00") + timedelta(minutes=index),
                    )
                ],
            )
        familiar = ana.audit.module_state["perception.attention"]["familiarity"]
        assert any(item["count"] >= 2 for item in familiar.values())
        ana.step(
            at("09:10"),
            [told("sam", "chg", "09:10", content="The hallway tone changed to a siren.")],
        )
        last = ana.audit.observations[-1]
        assert ana._state.attended[last.id] == "attended"


def test_modules_off_write_no_new_state():
    with start("memory.working") as ana:
        ana.step(at("09:00"), [told("sam", "n1", "09:00", content="Hello.")])
        for module_id in (
            "perception.discovery",
            "resources.pressure",
            "memory.elastic",
            "thinking.impulses",
            "resources.sleep",
        ):
            assert module_id not in ana.audit.module_state
