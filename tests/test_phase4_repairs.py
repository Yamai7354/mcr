"""Regression tests for the independent Phase 4 repair pass (offline only)."""

from datetime import timedelta

from host import at, told
from test_phase4_expanded import start

from mcr import Claim, Topic, replay
from mcr.candidates import as_claim, validate
from mcr.elastic_codec import decode_edges, decode_nodes
from mcr.exceptions import matching


def test_generated_candidates_cannot_assign_authority_or_invalid_source_offsets():
    raw = {
        "subject": "kiln",
        "attribute": "color",
        "value": "blue",
        "modality": "asserted",
        "confidence": 1.0,
        "span": [999, 1],
    }
    assert validate(raw, "o1", text="The kiln is blue.")[0] is None
    raw["span"] = [0, 999]
    assert validate(raw, "o1", text="The kiln is blue.")[0] is None
    raw["span"] = [0, 17]
    raw["provenance"] = "host"
    assert validate(raw, "o1", text="The kiln is blue.")[0] is None
    raw["provenance"] = "generated"
    candidate, error = validate(raw, "o1", text="The kiln is blue.", scope="shop")
    assert not error
    assert candidate is not None
    assert as_claim(candidate).tentative
    raw["scope"] = "other"
    candidate, _ = validate(raw, "o1", text="The kiln is blue.", scope="shop")
    assert as_claim(candidate) is None


def test_pressure_consumes_real_effort_and_protects_maintenance():
    outcomes = {}
    for kind in ("quiet", "constant"):
        extra = (
            f'[settings."resources.artificial"]\nkind = "{kind}"\npeak = 100\n'
            '[settings."perception.attention"]\ncompete = true'
        )
        with start(
            "resources.artificial",
            "resources.pressure",
            "perception.attention",
            "memory.working",
            perception="sensory",
            extra=extra,
        ) as ana:
            inputs = [told("sam", str(i), "09:00", content=f"Object {i} moved") for i in range(4)]
            ana.step(at("09:00"), inputs, effort=15)
            report = ana.audit.module_state["resources.pressure"]["last"]["computational"]
            outcomes[kind] = (
                report["charged"],
                sum(mark == "attended" for mark in ana._state.attended.values()),
            )
            assert list(ana.trace)[-1]["budget"]["effort"][0] <= 15
            assert ans_no_synthetic(ana, inputs)
            assert replay(ana.trace, ana._resolved).difference is None
    assert outcomes["quiet"] == (0, 4)
    assert outcomes["constant"][0] > 0
    assert outcomes["constant"][1] < outcomes["quiet"][1]


def ans_no_synthetic(ana, inputs):
    return len(ana.audit.observations) == len(inputs)


def test_exception_expires_and_same_value_in_other_scope_does_not_reverse():
    with start("memory.exceptions") as ana:
        first = at("09:00")
        second = at("09:01")
        ana.step(first, [told("sam", "a", "09:00", Claim("gate", "state", "open"), scope="yard")])
        ana.step(
            second,
            [told("sam", "b", "09:01", Claim("gate", "state", "locked"), scope="yard-night")],
        )
        ana.step(
            at("09:02"), [told("sam", "c", "09:02", Claim("gate", "state", "open"), scope="yard")]
        )
        assert matching(ana._state, Topic("gate", "state"), "yard-night", at("09:02"))
        assert not matching(ana._state, Topic("gate", "state"), "yard", at("09:02"))
        later = second + timedelta(days=3)
        ana.step(later)
        assert matching(ana._state, Topic("gate", "state"), "yard-night", later) is None
        assert any(item["status"] == "expired" for item in ana._state.exceptions.values())
        assert replay(ana.trace, ana._resolved).difference is None


def test_weighted_field_contributes_to_recall_and_waves_do_not_repeat():
    from test_field import MODULES, OPEN, a_morning, live_through, workdays
    from test_field import start as start_field

    weighted = '[budget]\neffort = 5000\n[settings."field.latent"]\nrelations = "weighted"'
    with start_field(
        *MODULES, "similarity.lexical", "recall.cued", "field.latent", extra=weighted, context=50
    ) as ana:
        live_through(ana, workdays(12))
        last = a_morning(14, OPEN)
        report = ana.step(last.captured_at, [last])
        assert any("field-weighted" in item.routes for item in report.recalled)
        assert all("field" not in item.routes for item in report.recalled)
        before = ana.audit.module_state["field.latent"]["waves_formed"]
        ana.step(last.captured_at + timedelta(minutes=1))
        state = ana.audit.module_state["field.latent"]
        assert state["waves_formed"] == before
        for item in state["reified"].values():
            for linked in item["links"]:
                assert set(item["endpoints"]) & set(state["reified"][linked]["endpoints"])
        assert replay(ana.trace, ana._resolved).difference is None


def test_discovery_handoff_validates_novel_claims_once_and_rejects_hallucinations():
    import json

    from host import service

    from mcr import Answer, AnswerOutcome, Chosen, SourceRef

    extra = "\n".join(["[budget]", "inference_calls = 4", service("generate"), service("decide")])
    with start("perception.discovery", "perception.interpretation", extra=extra) as ana:
        text = "The kiln is blue."
        first = ana.step(at("09:00"), [told("sam", "a", "09:00", content=text)])
        assert [work.request.role for work in first.questions] == ["generate"]
        candidates = [
            {
                "subject": "kiln",
                "attribute": "color",
                "value": value,
                "confidence": 1.0,
                "span": [0, len(text)],
            }
            for value in ["blue", "red"]
        ]
        second = ana.step(
            at("09:01"),
            answers=[
                Answer(
                    first.questions[0].id,
                    AnswerOutcome.OK,
                    text=json.dumps({"candidates": candidates}),
                )
            ],
        )
        assert not ana.audit.beliefs
        assert len(ana.audit.observations) == 1
        assert [work.request.role for work in second.questions] == ["decide"]
        checked = second.questions[0]
        assert [q.id for q in checked.request.questions] == ["c1", "c2"]
        ana.step(
            at("09:02"),
            answers=[
                Answer(
                    checked.id,
                    AnswerOutcome.OK,
                    chosen=(Chosen("c1", "supported"), Chosen("c2", "unsupported")),
                )
            ],
        )
        belief = ana._state.belief(Topic("kiln", "color"))
        assert belief.value == "blue" and belief.status == "held"
        assert len(belief.support) == 1
        assert ana.audit.observations[-1].input.interprets == (SourceRef("sam", "a"),)
        assert ana.audit.observations[-1].input.source == "perception.interpretation"
        assert not ana.step(at("09:03")).questions
        assert replay(ana.trace, ana._resolved).difference is None


def test_discovery_handoff_waits_for_validation_and_stale_source_cannot_commit():
    import json

    from host import service

    from mcr import Answer, AnswerOutcome, Chosen, SourceRef

    extra = "\n".join(["[budget]", "inference_calls = 4", service("generate"), service("decide")])
    with start("perception.discovery", "perception.interpretation", extra=extra) as ana:
        text = "The kiln is blue."
        first = ana.step(at("09:00"), [told("sam", "a", "09:00", content=text)])
        raw = {
            "candidates": [
                {
                    "subject": "kiln",
                    "attribute": "color",
                    "value": "blue",
                    "span": [0, len(text)],
                    "confidence": 1,
                }
            ]
        }
        second = ana.step(
            at("09:01"),
            answers=[Answer(first.questions[0].id, AnswerOutcome.OK, text=json.dumps(raw))],
        )
        checked = second.questions[0]
        ana.step(
            at("09:02"),
            [
                told(
                    "sam",
                    "b",
                    "09:02",
                    Claim("kiln", "color", "green"),
                    corrects=(SourceRef("sam", "a"),),
                )
            ],
            answers=[Answer(checked.id, AnswerOutcome.OK, chosen=(Chosen("c1", "supported"),))],
        )
        assert ana._state.belief(Topic("kiln", "color")).value == "green"
        assert not any(o.input.interprets for o in ana.audit.observations)
        assert replay(ana.trace, ana._resolved).difference is None


def test_discovery_empty_result_does_not_suppress_closed_interpretation():
    from host import service

    from mcr import Answer, AnswerOutcome, Chosen

    extra = "\n".join(["[budget]", "inference_calls = 4", service("generate"), service("decide")])
    with start("perception.discovery", "perception.interpretation", extra=extra) as ana:
        ana.step(at("09:00"), [told("sam", "a", "09:00", Claim("kiln", "color", "blue"))])
        first = ana.step(at("09:01"), [told("sam", "b", "09:01", content="The kiln is blue.")])
        second = ana.step(
            at("09:02"),
            answers=[Answer(first.questions[0].id, AnswerOutcome.OK, text='{"candidates": []}')],
        )
        assert len(second.questions) == 1
        work = second.questions[0]
        assert work.request.role == "decide"
        assert work.request.questions[0].id == "q0"
        ana.step(
            at("09:03"), answers=[Answer(work.id, AnswerOutcome.OK, chosen=(Chosen("q0", "v0"),))]
        )
        assert ana._state.belief(Topic("kiln", "color")).value == "blue"
        assert replay(ana.trace, ana._resolved).difference is None


def test_weighted_field_nucleus_needs_later_support_and_correction_removes_it():
    from test_field import start as start_field

    from mcr import SourceRef

    settings = '[budget]\neffort = 5000\n[settings."field.latent"]\nrelations = "weighted"'
    modules = (
        "memory.interstitial",
        "memory.working",
        "memory.consolidation",
        "similarity.lexical",
        "field.latent",
    )
    with start_field(*modules, extra=settings) as ana:

        def seed():
            data = ana.audit.module_state["field.latent"]
            return next(
                n for n in data["nuclei"] if set(n["members"]) == {"ana/o1", "ana/o2"}
            ), data

        for minute, name in [(0, "a"), (1, "b")]:
            ana.step(
                at(f"09:0{minute}"),
                [
                    told(
                        "sam",
                        name,
                        f"09:0{minute}",
                        Claim("kiln", "color", "blue"),
                        content="The kiln is blue.",
                    )
                ],
            )
        assert seed()[0]["status"] == "provisional"
        ana.step(at("09:02"))
        assert seed()[0]["status"] == "provisional"
        ana.step(
            at("09:03"),
            [
                told(
                    "bea", "c", "09:03", Claim("kiln", "color", "blue"), content="The kiln is blue."
                )
            ],
        )
        nucleus, data = seed()
        assert nucleus["status"] == "stable" and nucleus["confirmed_by"] == ["ana/o3"]
        key = "ana/o1|ana/o2"
        assert data["weighted"][key]["attraction"] > 0.6
        ana.step(
            at("09:04"),
            [
                told(
                    "bea",
                    "d",
                    "09:04",
                    Claim("kiln", "color", "green"),
                    content="The kiln is green.",
                )
            ],
        )
        nucleus, data = seed()
        assert nucleus["status"] == "contested"
        assert data["weighted"][key]["repulsion"] > 0
        ana.step(
            at("09:05"),
            [
                told(
                    "bea",
                    "e",
                    "09:05",
                    content="Disregard my last statement.",
                    corrects=(SourceRef("bea", "d"),),
                )
            ],
        )
        nucleus, data = seed()
        assert nucleus["status"] == "stable"
        assert data["weighted"][key]["repulsion"] == 0
        assert replay(ana.trace, ana._resolved).difference is None


def test_weighted_edge_can_attract_and_repel_at_the_same_time():
    from test_field import start as start_field

    settings = '[budget]\neffort = 5000\n[settings."field.latent"]\nrelations = "weighted"'
    modules = (
        "memory.interstitial",
        "memory.working",
        "memory.consolidation",
        "similarity.lexical",
        "field.latent",
    )
    with start_field(*modules, extra=settings) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "a",
                    "09:00",
                    Claim("kiln", "color", "blue"),
                    Claim("kiln", "temperature", 800),
                )
            ],
        )
        ana.step(
            at("09:01"),
            [
                told(
                    "sam",
                    "b",
                    "09:01",
                    Claim("kiln", "color", "blue"),
                    Claim("kiln", "temperature", 900),
                )
            ],
        )
        edge = ana.audit.module_state["field.latent"]["weighted"]["ana/o1|ana/o2"]
        assert edge["attraction"] > 0 and edge["repulsion"] > 0
        assert replay(ana.trace, ana._resolved).difference is None


def test_elastic_compression_changes_cognitive_view_not_immutable_audit():
    from mcr import Instance
    from mcr.data import to_line
    from mcr.view import Reach

    extra = '[settings."memory.elastic"]\nbytes = 40\ndurable = 0'
    text = "The brass fitting with the scratched serial number is behind the shelf. \u00e9"
    with start("memory.working", "memory.elastic", extra=extra) as ana:
        ana.step(
            at("09:00"),
            [told("sam", "a", "09:00", Claim("fitting", "place", "shelf"), content=text)],
        )
        state = ana.audit.module_state["memory.elastic"]
        payload = {
            key: state[key]
            for key in ("nodes", "runs", "edges", "lifecycle", "accounts", "repairs")
        }
        assert state["cognitive_bytes"] == len(to_line(payload).encode("utf-8"))
        assert state["overflow_bytes"] == state["cognitive_bytes"] - 40 > 0
        assert decode_nodes(state)["ana/o1"]["resolution"] < 1
        reach = Reach(ana._state, ana._reach, ana._memory)
        assert reach.observations["ana/o1"].input.content != text
        assert "ana/o1" in reach.worn
        assert ana.audit.observations[0].input.content == text
        assert not state["edges"]  # no fabricated field edges with the field off
        ana.step(at("09:01"))
        assert (
            decode_nodes(ana.audit.module_state["memory.elastic"])["ana/o1"]["detail"]
            == decode_nodes(state)["ana/o1"]["detail"]
        )
        restored = Instance.restore(ana._resolved, ana.snapshot())
        try:
            assert (
                Reach(restored._state, restored._reach, restored._memory)
                .observations["ana/o1"]
                .input.content
                != text
            )
            assert restored.audit.observations[0].input.content == text
        finally:
            restored.close()
        assert replay(ana.trace, ana._resolved).difference is None


def test_elastic_links_are_field_relations_and_dormant_edges_contribute_to_recall():
    from test_field import start as start_field

    extra = "\n".join(
        [
            "[budget]",
            "effort = 5000",
            '[settings."field.latent"]',
            'relations = "weighted"',
            '[settings."memory.elastic"]',
            "bytes = 40",
        ]
    )
    modules = (
        "memory.interstitial",
        "memory.working",
        "memory.consolidation",
        "similarity.lexical",
        "field.latent",
        "recall.cued",
        "memory.elastic",
    )
    with start_field(*modules, extra=extra, context=50) as ana:
        for minute, name in [(0, "a"), (1, "b")]:
            ana.step(
                at(f"09:0{minute}"),
                [
                    told(
                        "sam",
                        name,
                        f"09:0{minute}",
                        Claim("kiln", "color", "blue"),
                        content="The kiln is blue.",
                    )
                ],
            )
        data = ana.audit.module_state["memory.elastic"]
        field = ana.audit.module_state["field.latent"]["weighted"]
        assert data["edges"]
        assert set(data["edges"]) <= {edge["id"] for edge in field.values()}
        assert all(edge["status"] == "dormant" for edge in decode_edges(data).values())
        report = ana.step(at("09:02"), [told("bea", "c", "09:02", Claim("kiln", "color", "blue"))])
        assert any("elastic-dormant" in item.routes for item in report.recalled)
        assert all("field-weighted" not in item.routes for item in report.recalled)
        assert replay(ana.trace, ana._resolved).difference is None


def test_previous_impulse_changes_attention_and_survives_snapshot():
    from mcr import Instance

    extra = '[settings."perception.attention"]\nplaces = 1\ncompete = true'
    winners = {}
    for enabled in (False, True):
        modules = ("perception.attention",) + (("thinking.impulses",) if enabled else ())
        with start(*modules, perception="sensory", extra=extra) as ana:
            ana.step(at("09:00"), [told("sam", "a", "09:00", content="Please look at the kiln.")])
            if enabled:
                assert "thinking.impulses|impulses" in ana._state.feedback
            else:
                assert not ana._state.feedback
            restored = Instance.restore(ana._resolved, ana.snapshot())
            try:
                inputs = [
                    told("sam", "b", "09:01", content="A lantern flickers."),
                    told("sam", "c", "09:01", content="The kiln hums."),
                ]
                ana.step(at("09:01"), inputs)
                restored.step(at("09:01"), inputs)
                winners[enabled] = ana._state.sensory["ana/o3"]
                assert restored._state.sensory == ana._state.sensory
                assert replay(ana.trace, ana._resolved).difference is None
            finally:
                restored.close()
    assert winners[False] == "unattended"
    assert winners[True] == "committed"


def test_negative_impulse_decays_without_disappearing_immediately():
    extra = '[settings."perception.attention"]\nplaces = 1\ncompete = true'
    with start(
        "perception.attention", "thinking.impulses", perception="sensory", extra=extra
    ) as ana:
        ana.step(at("09:00"), [told("sam", "a", "09:00", content="Do not look at the kiln.")])
        ana.step(
            at("09:01"),
            [
                told("sam", "b", "09:01", content="The kiln hums."),
                told("sam", "c", "09:01", content="A lantern flickers."),
            ],
        )
        assert ana._state.sensory["ana/o2"] == "unattended"
        assert ana._state.sensory["ana/o3"] == "committed"
        assert any(
            i["amplitude"] == -0.3 for i in ana.audit.module_state["thinking.impulses"]["active"]
        )
        assert replay(ana.trace, ana._resolved).difference is None


def test_sleep_reallocates_places_and_defers_inference_until_real_wake():
    from host import service

    from mcr import GoalRequest, Space

    extra = "\n".join(
        [
            "[budget]",
            "inference_calls = 4",
            service("generate"),
            '[settings."resources.sleep"]',
            "after_idle = 1",
            "working_fraction = 0.0",
        ]
    )
    with start(
        "resources.sleep",
        "resources.pressure",
        "memory.working",
        "perception.discovery",
        extra=extra,
    ) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "a",
                    "09:00",
                    content="The kiln needs checking.",
                    goals=(GoalRequest("check kiln", done_when=(Claim("kiln", "checked", True),)),),
                )
            ],
            inference_calls=0,
        )
        assert any(h.space is Space.WORKING for h in ana.audit.holdings)
        rested = ana.step(at("09:01"))
        sleep = ana.audit.module_state["resources.sleep"]
        assert sleep["asleep"] and sleep["reserved"] > 0
        assert not any(h.space is Space.WORKING for h in ana.audit.holdings)
        assert not rested.questions
        assert ana.trace.entries[-1]["budget"]["inference_calls"] == [0, 4]
        woke = ana.step(at("09:02"), [told("sam", "b", "09:02", content="The lamp is on.")])
        assert woke.questions
        assert any(h.space is Space.WORKING for h in ana.audit.holdings)
        assert ana.audit.module_state["resources.sleep"]["rebound"]
        ana.step(at("09:03"), [told("sam", "c", "09:03", content="Another sound.")])
        assert not ana.audit.module_state["resources.sleep"]["rebound"]
        assert replay(ana.trace, ana._resolved).difference is None


def test_motive_learning_requires_real_receipt_and_is_deduplicated():
    from mcr import Effect, GoalRequest, Option, Outcome, Receipt

    with start("thinking.motives") as ana:
        report = ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "a",
                    "09:00",
                    content="It worked!",
                    goals=(GoalRequest("move kiln", options=(Option(Effect("move", "kiln")),)),),
                )
            ],
            may_offer=True,
        )
        assert not ana.audit.module_state["thinking.motives"]["associations"]
        assert report.offers
        receipt = Receipt(report.offers[0].id, Outcome.DONE, reported_by="host")
        ana.step(at("09:01"), receipts=[receipt])
        learned = ana.audit.module_state["thinking.motives"]["associations"]
        assert len(learned) == 1
        assert next(iter(learned.values()))["wins"] == 1
        ana.step(at("09:02"), receipts=[receipt])
        assert ana.audit.module_state["thinking.motives"]["associations"] == learned
        assert replay(ana.trace, ana._resolved).difference is None


def test_elastic_pressure_preserves_active_exception_wording_and_reports_overflow():
    extra = '[settings."memory.elastic"]\nbytes = 40\ndurable = 0'
    with start("memory.exceptions", "memory.elastic", extra=extra) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "a",
                    "09:00",
                    Claim("kiln", "color", "blue"),
                    content="The kiln is usually a bright shade of blue.",
                )
            ],
        )
        exception = "The kiln is temporarily green during this maintenance window."
        ana.step(
            at("09:01"),
            [told("sam", "b", "09:01", Claim("kiln", "color", "green"), content=exception)],
        )
        elastic = ana.audit.module_state["memory.elastic"]
        assert decode_nodes(elastic)["ana/o1"]["resolution"] < 1
        assert decode_nodes(elastic)["ana/o2"]["detail"] == exception
        assert elastic["overflow_bytes"] > 0
        assert replay(ana.trace, ana._resolved).difference is None


def test_settling_parks_only_stalled_candidate_and_actual_cue_reopens_it():
    from mcr import Mentions, StopCause, ThoughtForm, ThoughtRequest, ThoughtStatus

    extra = "\n".join(
        [
            '[settings."resources.sleep"]',
            "after_idle = 1",
            "working_fraction = 0.0",
            '[settings."thinking.settling"]',
            "idle_steps = 1",
        ]
    )
    with start("resources.sleep", "thinking.settling", working=1, extra=extra) as ana:
        ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "a",
                    "09:00",
                    content="Ideas",
                    thoughts=(
                        ThoughtRequest(ThoughtForm.STATEMENT, says="First thought"),
                        ThoughtRequest(
                            ThoughtForm.STATEMENT,
                            says="Second thought",
                            return_when=(Mentions("kiln"),),
                        ),
                    ),
                )
            ],
        )
        assert ana.audit.thoughts[-1].status is ThoughtStatus.CANDIDATE
        ana.step(at("09:01"))
        parked = ana.audit.thoughts[-1]
        assert parked.status is ThoughtStatus.DORMANT
        assert parked.stopped is StopCause.INTERRUPTED
        ana.step(at("09:02"), [told("sam", "b", "09:02", content="The kiln is running.")])
        reopened = [t for t in ana.audit.thoughts if t.id == parked.id][-1]
        assert reopened.returns > parked.returns
        assert any(
            n.get("what") == "reopened" and n.get("thought") == parked.id
            for n in ana.trace.entries[-1]["notes"]
        )
        assert replay(ana.trace, ana._resolved).difference is None


def test_compact_elastic_metadata_reduces_retained_bytes_without_losing_ids():
    from mcr.data import to_line
    from mcr.elastic_codec import pack
    from mcr.view import Reach

    budget = 1300
    extra = f'[budget]\neffort = 5000\n[settings."memory.elastic"]\nbytes = {budget}\ndurable = 0'
    with start("memory.working", "memory.elastic", extra=extra) as ana:
        for i in range(20):
            minute = f"09:{i:02}"
            ana.step(
                at(minute),
                [
                    told(
                        "sam",
                        str(i),
                        minute,
                        Claim(f"part{i}", "location", "rack"),
                        content=f"Part {i} is on the rack awaiting inspection later this afternoon.",
                    )
                ],
            )
        state = ana.audit.module_state["memory.elastic"]
        decoded = decode_nodes(state)
        assert len(decoded) == 20
        assert state["nodes"] != decoded
        assert state["cognitive_bytes"] == len(to_line(pack(state)).encode("utf-8"))
        assert state["cognitive_bytes"] <= budget
        verbose = pack(state) | {
            "nodes": decoded,
            "runs": [],
            "lifecycle": dict.fromkeys(decoded, "contracted"),
        }
        assert len(to_line(verbose).encode("utf-8")) > budget
        assert set(decoded) == {o.id for o in ana.audit.observations}
        assert all(n["resolution"] < 1 for n in decoded.values())
        reach = Reach(ana._state, ana._reach, ana._memory)
        assert all(
            o.input.content != ana._state.observations[o.id].input.content
            for o in reach.observations.values()
        )
        assert replay(ana.trace, ana._resolved).difference is None


def test_dormant_relation_recovers_endpoint_after_loss_of_ordinary_holding():
    from host import Host, profile
    from workshop import memory

    from mcr import BUILT_IN, LetGo, Phase, RecordType
    from mcr.view import Reach

    host = Host(tuple(BUILT_IN))

    def displace(context):
        if context.step == 3:
            context.memory.append(LetGo("ana/o1", "fixture: displaced from ordinary memory"))

    host.module(
        "test.displace", Phase.PERCEIVE, remembers=True, reads=(RecordType.MEMORY,), on_run=displace
    )
    extra = "\n".join(
        [
            memory(sensory=1, context=50),
            "[budget]",
            "effort = 5000",
            '[settings."field.latent"]',
            'relations="weighted"',
            '[settings."memory.elastic"]',
            "bytes=40",
        ]
    )
    modules = (
        "test.displace",
        "memory.interstitial",
        "memory.working",
        "memory.consolidation",
        "similarity.lexical",
        "field.latent",
        "recall.cued",
        "memory.elastic",
    )
    with host.start(profile(*modules, extra=extra)) as ana:
        for minute, name in [(0, "a"), (1, "b")]:
            when = f"09:0{minute}"
            ana.step(
                at(when),
                [
                    told(
                        "sam",
                        name,
                        when,
                        Claim("kiln", "color", "blue"),
                        content="The kiln is blue.",
                    )
                ],
            )
        report = ana.step(at("09:02"), [told("bea", "c", "09:02", Claim("kiln", "color", "blue"))])
        assert any(
            r.record_id == "ana/o1" and "elastic-dormant" in r.routes and r.included
            for r in report.recalled
        )
        assert all(
            r.record_id != "ana/o1" or r.routes == ("elastic-dormant",) for r in report.recalled
        )
        reach = Reach(ana._state, ana._reach, ana._memory)
        assert "ana/o1" in reach.observations
        assert reach.observations["ana/o1"].input.content != ana.audit.observations[0].input.content
        assert replay(ana.trace, ana._resolved).difference is None


def test_worn_identity_runs_survive_pressure_and_split_on_real_correction():
    from mcr import Instance, SourceRef
    from mcr.view import Reach

    extra = '[budget]\neffort = 5000\n[settings."memory.elastic"]\nbytes=600\ndurable=0'
    with start("memory.working", "memory.elastic", extra=extra, sensory=1, settled=5) as ana:
        for i in range(45):
            minute = f"09:{i:02}"
            ana.step(
                at(minute),
                [
                    told(
                        "sam",
                        str(i),
                        minute,
                        Claim(f"part{i}", "location", "rack"),
                        content=f"Part {i} waits at the rack until later this afternoon.",
                    )
                ],
            )
        before = ana.audit.module_state["memory.elastic"]
        assert before["cognitive_bytes"] <= 600
        assert before["runs"] and before["runs"][0][2] >= 30
        assert len(decode_nodes(before)) == 45
        assert "ana/o1" not in Reach(ana._state, ana._reach, ana._memory).observations
        restored = Instance.restore(ana._resolved, ana.snapshot())
        try:
            correction = told(
                "sam",
                "correction",
                "09:45",
                content="The earlier record was mistaken.",
                corrects=(SourceRef("sam", "0"),),
            )
            ana.step(at("09:45"), [correction])
            restored.step(at("09:45"), [correction])
            after = ana.audit.module_state["memory.elastic"]
            assert restored.audit.module_state["memory.elastic"] == after
            assert after["cognitive_bytes"] <= 600
            assert len(decode_nodes(after)) == 46
            assert decode_nodes(after)["ana/o1"]["corrected_by"] == "ana/o46"
            assert decode_nodes(after)["ana/o1"]["detail"] == ""
            assert after["runs"][0][1] == 2
        finally:
            restored.close()
        assert replay(ana.trace, ana._resolved).difference is None
