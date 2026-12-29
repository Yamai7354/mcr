"""Stronger verification tests addressing Phase 3 review critiques of MCR-043 and MCR-044."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mcr import BUILT_IN, Claim, GoalRequest, Input, Instance, parse_profile, replay, resolve

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2027, 2, 1, 9, tzinfo=UTC)


def _full_state_digest(trace) -> str:
    """Hash full serialized trace content (not just event kinds)."""
    payload = json.dumps(list(trace), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def _profile(actor: str = "ana", development: str = "live"):
    raw = (ROOT / ".experiments" / "MCR-034" / "openrouter.toml").read_text(encoding="utf8")
    raw = raw.replace('id = "ana"', f'id = "{actor}"\ndevelopment = "{development}"', 1)
    return resolve(parse_profile(raw), BUILT_IN)


def test_mcr044_full_state_digest_distinguishes_swapped_histories():
    """Verify full-content trace digests differ on different histories and match on repeat."""
    def run(actor, claims):
        prof = _profile(actor)
        with Instance(prof) as a:
            for i, (topic, attr, val) in enumerate(claims):
                t = START + timedelta(minutes=i * 5)
                a.step(
                    t,
                    (Input(actor=actor, scope="shared", source="sam", source_id=str(i), captured_at=t, content=f"{topic} {attr}={val}", claims=(Claim(topic, attr, val),)),),
                    inference_calls=0,
                )
            assert replay(a.trace, prof).difference is None
            return _full_state_digest(a.trace)

    h1 = [("door_policy", "preferred", "side"), ("partner_alex", "reliable", True)]
    h2 = [("door_policy", "preferred", "main"), ("partner_alex", "reliable", False)]
    assert run("twin_a", h1) == run("twin_a", h1)  # identical repeat
    assert run("twin_a", h1) != run("twin_a", h2)  # genuinely different history digest
    assert run("twin_b", h1) != run("twin_b", h2)  # counterbalanced swap


def test_mcr043_frozen_profile_blocks_development_time_advance():
    """Verify development='frozen' prevents learning_time advancement vs development='live'."""
    def run(dev):
        prof = _profile("ana", development=dev)
        with Instance(prof) as a:
            a.step(
                START,
                (Input(actor="ana", scope="trust", source="alex", source_id="0", captured_at=START, content="alex verified", claims=(Claim("alex", "ok", True),), goals=(GoalRequest("Track alex", done_when=(Claim("alex", "done", True),)),)),),
                inference_calls=0,
            )
            a.step(START + timedelta(days=30), (), inference_calls=0)
            snap = a.snapshot()
            return snap.open(prof).learning_time

    live_lt = run("live")
    frozen_lt = run("frozen")
    assert live_lt is not None and live_lt == START + timedelta(days=30)
    assert frozen_lt is None or frozen_lt == START
