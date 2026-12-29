"""Does experience change an individual by one set of rules, and does correction respect them?"""

from datetime import timedelta

import pytest
from host import Host, at, profile, told

from mcr import (
    Claim,
    Development,
    Generalize,
    Lesson,
    SourceRef,
    StepError,
    Topic,
)

TRUST = Topic("bea", "keeps promises")
BETRAYED, RELIABLE = Claim(*TRUST, False), Claim(*TRUST, True)
STEADY = Development(rate=0.5, resistance=0.2, half_life=None)


def learner(rule: Development = STEADY, instance=(), development="", to: str = "ana"):
    """An instance that learns caution from every new claim about Bea."""
    seen = []

    def study(context):
        for observation in context.view.observations:
            claims = observation.input.claims or ()
            counts = not context.view.was_corrected(observation.id)
            if counts and any(c.topic == TRUST for c in claims):
                toward = 1.0 if BETRAYED in claims else 0.0
                context.lessons.append(Lesson("caution/bea", toward, observation.id, (TRUST,)))
        quantity = context.learned.get("caution/bea")
        seen.append(quantity.value if quantity else None)

    host = Host()
    host.module("identity.style", reads=["observations"], develops={"caution": rule}, on_run=study)
    text = profile("identity.style", instance=instance, development=development)
    return host.start(text), seen


def caution(instance, seen, time) -> float:
    instance.step(time)
    return seen[-1]


def test_the_same_episode_moves_a_new_habit_more_than_an_old_one():
    def drop(episodes: int) -> float:
        ana, seen = learner(Development(rate=0.5, resistance=0.2, half_life=None, start=1.0))
        good = [told("bea", f"m{n}", "08:00", BETRAYED) for n in range(episodes)]
        ana.step(at("08:00"), good)
        before = caution(ana, seen, at("08:30"))
        ana.step(at("09:00"), [told("cy", "x", "09:00", RELIABLE)])
        return before - caution(ana, seen, at("09:00"))

    assert drop(1) > drop(4) > drop(8) > 0
    assert drop(8) == pytest.approx(drop(30)), "resistance has a ceiling"


def test_one_episode_counts_once_however_often_it_is_looked_at():
    ana, seen = learner()
    ana.step(at("09:00"), [told("bea", "m1", "09:00", BETRAYED)])
    values = {caution(ana, seen, at("09:30")) for _ in range(10)}
    assert values == {0.5}
    assert len(ana.audit.learned["identity.style/caution/bea"]) == 1


def test_disuse_returns_it_to_its_start_in_one_gap_or_many():
    def after(stops: list[int]) -> float:
        ana, seen = learner(Development(rate=0.5, half_life=timedelta(days=10), start=0.2))
        ana.step(at("09:00"), [told("bea", "m1", "09:00", BETRAYED)])
        return [caution(ana, seen, at("09:00") + timedelta(days=d)) for d in stops][-1]

    assert after([10]) == pytest.approx(0.4)  # halfway from 0.6 back to 0.2
    assert after([30]) == after([1, 2, 3, 11, 30])


@pytest.mark.parametrize(("setting", "remaining"), [("persist", 0.5), ("withdraw", 0.0)])
def test_correcting_a_belief_leaves_the_experience_and_the_setting_decides_the_rest(
    setting, remaining
):
    ana, seen = learner(instance=[f'on_correction = "{setting}"'])
    ana.step(at("09:00"), [told("cy", "m1", "09:00", BETRAYED)])
    lived = ana.audit.observations[0]
    ana.step(at("10:00"), [told("cy", "m2", "10:00", corrects=(SourceRef("cy", "m1"),))])

    assert ana.audit.history(TRUST)[-1].status == "unsupported"
    assert ana.audit.observations[0] == lived
    (item,) = ana.audit.learned["identity.style/caution/bea"]
    assert item.corrected
    assert caution(ana, seen, at("10:00")) == remaining
    assert ana.record["on_correction"] == {"value": setting, "source": "profile"}

    # It turns out the correction was the mistake.
    ana.step(at("11:00"), [told("cy", "m3", "11:00", corrects=(SourceRef("cy", "m2"),))])
    assert caution(ana, seen, at("11:00")) == 0.5
    assert not ana.audit.learned["identity.style/caution/bea"][0].corrected


def test_persist_and_withdraw_differ_only_in_what_was_learned():
    def run(setting):
        ana, _ = learner(instance=[f'on_correction = "{setting}"'])
        ana.step(at("09:00"), [told("cy", "m1", "09:00", BETRAYED)])
        ana.step(at("10:00"), [told("cy", "m2", "10:00", corrects=(SourceRef("cy", "m1"),))])
        kept = dict(vars(ana.audit))
        return kept.pop("learned"), kept

    (first, others), (second, same) = run("persist"), run("withdraw")
    assert others == same
    assert first != second


def test_a_later_change_in_the_world_is_not_a_correction():
    ana, _ = learner()
    ana.step(at("09:00"), [told("cy", "m1", "09:00", BETRAYED)])
    ana.step(at("10:00"), [told("cy", "m2", "10:00", RELIABLE)])
    items = ana.audit.learned["identity.style/caution/bea"]
    assert [item.corrected for item in items] == [False, False]


@pytest.mark.parametrize("setting", ["persist", "withdraw"])
@pytest.mark.parametrize("development", ["live", "frozen"])
def test_an_episode_that_never_happened_teaches_nothing_under_any_setting(setting, development):
    host = Host()
    ana, seen = learner(instance=[f'on_correction = "{setting}"'])
    ana.step(at("09:00"), [told("cy", "m1", "09:00", BETRAYED)])
    host.specs = ana_specs = [module.spec for module in ana._resolved.modules]
    assert ana_specs
    text = profile(
        "identity.style", instance=[f'on_correction = "{setting}"'], development=development
    )
    ana = type(ana).restore(host.resolve(text), ana.snapshot())
    meant_for_dee = (SourceRef("cy", "m1"),)
    ana.step(at("10:00"), [told("host", "r1", "10:00", never_happened=meant_for_dee)])
    (item,) = ana.audit.learned["identity.style/caution/bea"]
    assert item.withdrawn == "it never happened"
    assert caution(ana, seen, at("10:00")) == 0.0


@pytest.mark.parametrize("setting", ["persist", "withdraw"])
def test_frozen_development_uses_what_was_learned_and_changes_none_of_it(setting):
    correction = [f'on_correction = "{setting}"']
    ana, seen = learner(instance=correction)
    ana.step(at("09:00"), [told("cy", "m1", "09:00", BETRAYED)])
    host = Host(specs=[module.spec for module in ana._resolved.modules])
    frozen = profile("identity.style", instance=correction, development="frozen")
    ana = type(ana).restore(host.resolve(frozen), ana.snapshot())
    ana.step(at("10:00"), [told("dee", "m2", "10:00", BETRAYED)])
    ana.step(at("11:00"), [told("cy", "m3", "11:00", corrects=(SourceRef("cy", "m1"),))])
    assert caution(ana, seen, at("11:00")) == 0.5
    assert len(ana.audit.learned["identity.style/caution/bea"]) == 1


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        (
            lambda c: c.memory.append(
                Generalize(TRUST, False, ("ana/o1", "identity.style/caution/bea"), "a feeling")
            ),
            "identity.style/caution/bea is not within reach",
        ),
        (
            lambda c: c.lessons.append(Lesson("caution", 1.0, "identity.style/caution/bea")),
            "is not an episode",
        ),
        (lambda c: c.lessons.append(Lesson("mood", 1.0, "ana/o1")), "did not declare"),
        (lambda c: c.lessons.append(Lesson("caution", 7.0, "ana/o1")), "outside the bounds"),
    ],
)
def test_what_was_learned_is_never_evidence(change, complaint):
    host = Host()

    def study(context):
        if context.step == 1:
            context.lessons.append(Lesson("caution/bea", 1.0, "ana/o1", (TRUST,)))
        else:
            change(context)

    host.module("identity.style", develops={"caution": STEADY}, remembers=True, on_run=study)
    with host.start(profile("identity.style")) as ana:
        ana.step(at("09:00"), [told("cy", "m1", "09:00", BETRAYED)])
        with pytest.raises(StepError) as caught:
            ana.step(at("10:00"))
    assert complaint in str(caught.value.__cause__)
    assert ana.audit.history(TRUST)[-1].support == (frozenset({"ana/o1"}),)
