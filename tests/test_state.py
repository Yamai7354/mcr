"""What does an instance hold after being told things, and who can see it?"""

import random

import pytest
from host import Host, at, profile, told

from mcr import (
    BeliefChange,
    BeliefKind,
    BeliefStatus,
    Claim,
    Input,
    IntakeOutcome,
    Phase,
    RecordType,
    SourceRef,
    StepError,
    Topic,
    UndeclaredReadError,
)

PART = Topic("part-7", "status")
MISSING = Claim("part-7", "status", "missing")
FOUND = Claim("part-7", "status", "found")


@pytest.fixture
def ana():
    with Host().start(profile()) as instance:
        yield instance


def current(instance, topic=PART):
    return instance.audit.history(topic)[-1]


def test_an_observation_keeps_everything_the_host_said_and_when_it_arrived(ana):
    item = told("operator", "m1", "09:05", MISSING, happened_at=at("09:00"), content="It's missing")
    ana.step(at("09:30"), [item])

    [observation] = ana.audit.observations
    assert observation.input == item
    assert observation.arrived_at == at("09:30")
    assert (observation.id, observation.step) == ("ana/o1", 1)


@pytest.mark.parametrize(
    ("item", "reasons"),
    [
        (
            Input(),
            {
                "actor is missing",
                "source is missing",
                "source_id is missing",
                "scope is missing",
                "captured_at is missing",
                "has no content, claims, correction, goal, thought or telling",
            },
        ),
        (told("operator", "m1", "09:00", MISSING, to="bea"), {"addressed to bea, not ana"}),
        (
            told("operator", "m1", "09:00", MISSING, captured_at=at("09:00").replace(tzinfo=None)),
            {"captured_at needs a time zone"},
        ),
        (
            told("operator", "m1", "11:00", MISSING),
            {"captured_at is later than the current world time"},
        ),
        (
            told("operator", "m1", "09:00", MISSING, happened_at=at("09:30")),
            {"happened_at is later than captured_at"},
        ),
        (
            told("operator", "m1", "09:00", MISSING, FOUND),
            {"makes two claims about part-7, status"},
        ),
        (
            told("operator", "m1", "09:00", corrects=(SourceRef("bea", "m9"),)),
            {"corrects bea m9, which was never received"},
        ),
        (
            told("operator", "m1", "09:00", Claim("shelf", "width", float("nan"))),
            {"the claim about shelf, width is not a finite number"},
        ),
    ],
)
def test_bad_input_is_refused_with_every_reason_and_changes_nothing(ana, item, reasons):
    [result] = ana.step(at("10:00"), [item]).received

    assert result.outcome is IntakeOutcome.REJECTED
    assert set(result.reasons) == reasons
    assert ana.audit.intake == (result,)
    assert ana.audit.observations == ana.audit.beliefs == ()


def test_a_message_delivered_twice_counts_once(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
    report = ana.step(at("09:20"), [told("operator", "m1", "09:15", MISSING)])

    [result] = report.received
    assert (result.outcome, result.observation_id) == (IntakeOutcome.DUPLICATE, "ana/o1")
    assert report.changes == ()
    assert len(ana.audit.observations) == 1


def test_a_source_id_reused_for_something_else_is_refused(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
    [result] = ana.step(at("09:20"), [told("operator", "m1", "09:00", FOUND)]).received
    assert result.outcome is IntakeOutcome.REJECTED
    assert current(ana).value == "missing"


def test_sources_that_disagree_about_one_moment_leave_the_belief_in_question(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
    ana.step(at("09:20"), [told("bea", "m1", "09:00", FOUND)])

    belief = current(ana)
    assert (belief.value, belief.status) == ("missing", BeliefStatus.IN_QUESTION)
    assert (belief.support, belief.against) == ((frozenset({"ana/o1"}),), ("ana/o2",))
    assert [o.input.source for o in ana.audit.observations] == ["operator", "bea"]

    ana.step(at("10:00"), [told("ana", "saw-1", "10:00", FOUND)])
    belief = current(ana)
    assert (belief.value, belief.status, belief.kind) == (
        "found",
        BeliefStatus.HELD,
        BeliefKind.OBSERVED,
    )


def test_a_correction_reaches_one_actor_and_leaves_the_old_evidence_readable():
    host = Host()
    with host.start(profile()) as ana, host.start(profile(instance_id="bea")) as bea:
        for instance in (ana, bea):
            instance.step(at("09:10"), [told("operator", "m1", "09:00", MISSING, to=instance.id)])
        before = bea.audit.beliefs
        ana.step(
            at("10:30"),
            [told("bea", "m2", "10:30", FOUND, corrects=(SourceRef("operator", "m1"),))],
        )

        first, second = ana.audit.history(PART)
        assert (first.value, first.support) == ("missing", (frozenset({"ana/o1"}),))
        assert (second.value, second.revision, second.because) == ("found", 2, "ana/o2")
        assert second.change is BeliefChange.CORRECTED
        assert ana.audit.observations[0].input.claims == (MISSING,)
        assert bea.audit.beliefs == before


def test_a_change_in_the_world_is_not_recorded_as_a_correction(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
    ana.step(at("10:10"), [told("bea", "m1", "10:00", FOUND)])
    assert current(ana).change is BeliefChange.UPDATED


def test_correcting_the_only_evidence_leaves_the_belief_unsupported(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
    ana.step(at("09:20"), [told("operator", "m2", "09:15", corrects=(SourceRef("operator", "m1"),))])
    belief = current(ana)
    assert (belief.value, belief.status, belief.support) == (None, BeliefStatus.UNSUPPORTED, ())


def test_undoing_a_correction_restores_the_original_evidence(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", MISSING)])
    ana.step(at("09:20"), [told("bea", "m1", "09:15", FOUND, corrects=(SourceRef("operator", "m1"),))])
    ana.step(at("09:30"), [told("bea", "m2", "09:25", corrects=(SourceRef("bea", "m1"),))])
    belief = current(ana)
    assert (belief.value, belief.support) == ("missing", (frozenset({"ana/o1"}),))
    assert belief.change is BeliefChange.CORRECTED


def test_an_earlier_spell_with_the_same_value_is_not_support(ana):
    messages = [("m1", "09:00", MISSING), ("m2", "10:00", FOUND), ("m3", "11:00", MISSING)]
    ana.step(at("12:00"), [told("operator", *message) for message in messages])
    assert current(ana).support == (frozenset({"ana/o3"}),)

    ana.step(at("12:10"), [told("operator", "m4", "12:05", corrects=(SourceRef("operator", "m2"),))])
    assert current(ana).support == (frozenset({"ana/o1"}), frozenset({"ana/o3"}))


def test_belief_does_not_depend_on_the_order_messages_arrive():
    messages = [
        told("operator", "m1", "09:00", MISSING),
        told("bea", "m1", "13:00", FOUND),
        told("cy", "m1", "13:30", MISSING),
        told("operator", "m2", "13:30", MISSING),
        told("dee", "m1", "11:00", FOUND),
    ]
    results = set()
    for seed in range(20):
        shuffled = random.Random(seed).sample(messages, len(messages))
        with Host().start(profile()) as instance:
            for minute, message in enumerate(shuffled, start=10):
                instance.step(at(f"14:{minute}"), [message])
            belief = current(instance)
            by_id = {o.id: o.input.ref for o in instance.audit.observations}
            support = frozenset(by_id[id_] for group in belief.support for id_ in group)
            results.add((belief.value, belief.status, support))
    assert results == {
        ("missing", BeliefStatus.HELD, frozenset({SourceRef("cy", "m1"), SourceRef("operator", "m2")}))
    }


def test_true_is_not_mistaken_for_one(ana):
    ana.step(at("09:10"), [told("operator", "m1", "09:00", Claim("lamp", "on", 1))])
    ana.step(at("09:20"), [told("operator", "m2", "09:15", Claim("lamp", "on", True))])
    assert current(ana, Topic("lamp", "on")).value is True


def test_text_nobody_interpreted_stays_unread_and_changes_no_belief(ana):
    ana.step(
        at("09:10"),
        [
            told("bea", "m1", "09:00", content="Bea found it"),
            told("bea", "m2", "09:01", content="Hello", claims=()),
            told("bea", "m3", "09:02", MISSING, content="It's missing"),
        ],
    )
    assert ana.audit.unread == {"ana/o1"}
    assert len(ana.audit.beliefs) == 1


def test_a_module_reaches_recent_records_while_the_audit_keeps_everything():
    seen = []

    def look(context):
        view = context.view
        belief = view.belief(PART)
        seen.append(
            (
                [o.id for o in view.observations],
                belief.value,
                view.observation("ana/o1"),
                view.past_beliefs(PART),
                [o.id for o in view.unread],
            )
        )

    host = Host()
    reads = [RecordType.OBSERVATIONS, RecordType.BELIEFS]
    host.module("a.looks", Phase.RECALL, reads=reads, on_run=look)
    with host.start(profile("a.looks", instance=["reach = 2"])) as ana:
        report = ana.step(
            at("12:00"),
            [
                told("operator", "m1", "09:00", MISSING),
                told("bea", "m1", "10:00", content="Any luck?"),
                told("bea", "m2", "11:00", FOUND),
            ],
        )
        assert len(ana.audit.observations) == 3
        assert len(ana.audit.history(PART)) == 2

    assert seen == [(["ana/o2", "ana/o3"], "found", None, (), ["ana/o2"])]
    assert report.out_of_reach == 1


def test_reading_an_undeclared_record_type_aborts_the_step():
    host = Host()
    host.module(
        "a.peeks",
        reads=[RecordType.OBSERVATIONS],
        on_run=lambda context: context.view.beliefs,
    )
    with host.start(profile("a.peeks")) as ana:
        with pytest.raises(StepError) as caught:
            ana.step(at("09:00"))
    assert isinstance(caught.value.__cause__, UndeclaredReadError)


def test_a_failed_step_commits_nothing_and_the_inputs_can_be_sent_again():
    broken = [True]

    def fail_while_broken(context):
        if broken:
            raise ValueError

    host = Host()
    host.module("a.fails", on_run=fail_while_broken)
    message = told("operator", "m1", "09:00", MISSING)
    with host.start(profile("a.fails")) as ana:
        with pytest.raises(StepError):
            ana.step(at("09:10"), [message])
        assert ana.audit.intake == ana.audit.observations == ana.audit.beliefs == ()

        broken.clear()
        report = ana.step(at("09:10"), [message])
        assert (report.step, report.received[0].outcome) == (1, IntakeOutcome.ACCEPTED)


def test_world_time_cannot_go_backward(ana):
    ana.step(at("10:00"))
    with pytest.raises(ValueError, match="backward"):
        ana.step(at("09:59"))
