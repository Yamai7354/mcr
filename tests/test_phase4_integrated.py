"""Phase 4E: new modules switch cleanly, replay, and leave the Phase 3 profile intact."""

from pathlib import Path

from host import at, told
from test_perception import start

from mcr import BUILT_IN, Claim, Instance, load_profile, parse_profile, replay, resolve

ROOT = Path(__file__).resolve().parents[1]


def test_phase3_research_profile_still_omits_the_new_perception_modules():
    resolved = resolve(
        load_profile(ROOT / ".experiments" / "MCR-034" / "openrouter.toml"), BUILT_IN
    )
    on = {module.spec.id for module in resolved.modules}
    assert "perception.attention" not in on
    assert "perception.segments" not in on
    assert "perception.interpretation" in on
    assert len(on) == 22


def test_full_profile_runs_attention_and_segments_and_replays():
    resolved = resolve(parse_profile((ROOT / "examples" / "full.toml").read_text()), BUILT_IN)
    with Instance(resolved) as ana:
        report = ana.step(
            at("09:00"),
            [
                told(
                    "sam",
                    "a",
                    "09:00",
                    Claim("oven", "solved", False),
                    content="The oven task is open.",
                )
            ],
        )
        ran = {run.module_id for run in report.ran}
        assert "perception.attention" in ran
        assert "perception.segments" in ran
        assert replay(ana.trace, resolved).difference is None


def test_turning_attention_off_does_no_attention_work():
    with start("perception.segments", "memory.working") as ana:
        report = ana.step(at("09:00"), [told("sam", "a", "09:00", content="A crate moved.")])
        assert "perception.attention" not in {run.module_id for run in report.ran}
        assert "perception.attention" not in ana.audit.module_state
        assert "ana/o1" in {holding.record_id for holding in ana.audit.holdings}


def test_snapshot_restore_keeps_attention_marks():
    with start("perception.attention", "memory.working") as ana:
        ana.step(
            at("09:00"),
            [told("sam", "n1", "09:00", content="A blue folder is on the bench.")],
        )
        saved = ana.snapshot()
        marks = dict(ana._state.attended)
        restored = Instance.restore(ana._resolved, saved)
        assert restored._state.attended == marks
        assert replay(restored.trace, restored._resolved).difference is None


def test_plain_profile_still_runs_no_modules():
    resolved = resolve(load_profile(ROOT / "examples" / "plain.toml"), BUILT_IN)
    with Instance(resolved) as ana:
        report = ana.step(at("09:00"))
        assert report.ran == ()
        assert ana.audit.module_state == {}
        assert replay(ana.trace, resolved).difference is None
