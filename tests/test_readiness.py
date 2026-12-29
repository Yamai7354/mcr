from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from garden import SOLVED, START, ask, brainstorm, said, wedding
from host import profile
from test_proposals import offer_order
from test_services import FakeService

from mcr import BUILT_IN, Instance, Outcome, parse_profile, replay, resolve
from mcr.adapters import kgk, mar, observer

FULL = (Path(__file__).parents[1] / "examples/full.toml").read_text()
INTEGRATED = (Path(__file__).parents[1] / "examples/integrated.toml").read_text()
NOW = START + timedelta(hours=1)


def resolved(text=FULL):
    return resolve(parse_profile(text), BUILT_IN)


def unavailable(*args, **kw):
    raise TimeoutError


def test_mar_unknown_then_reconciled_once():
    r = resolved(profile())
    a = Instance(r)
    offer = offer_order(a)

    def submit(**request):
        assert request["metadata"]["proposal_id"] == offer.id
        raise TimeoutError

    kw = dict(agent_id="worker", authorized_by="host")
    with pytest.raises(ValueError):
        mar.dispatch(a, NOW, offer.id, submit=None, **kw)
    claim, receipt = mar.dispatch(a, NOW, offer.id, submit=submit, **kw)
    assert claim.granted and receipt.outcome == Outcome.UNKNOWN
    a.step(NOW, receipts=[receipt])
    b = Instance.restore(r, a.snapshot())
    late = mar.receipt(offer.id, SimpleNamespace(status="succeeded", run_id="run"))
    assert b.step(NOW, receipts=[late]).receipts[0].outcome == "accepted"
    assert b.step(NOW, receipts=[late]).receipts[0].outcome == "duplicate"
    assert not b.step(NOW, may_offer=True).offers
    assert replay(b.trace, r).difference is None


def test_required_kgk_and_late_retraction():
    a = Instance(resolved(profile()))
    s = SimpleNamespace(
        id="x",
        namespace="garden",
        subject_id="part",
        relation_id="state",
        object_id="missing",
        created_at=START,
        status="active",
        retracted_at=None,
    )

    def allowed(actor, record):
        return actor == "ana"

    with pytest.raises(PermissionError):
        kgk.observation("bea", s, START, allowed=allowed)
    first = kgk.observation("ana", s, START, allowed=allowed)
    a.step(START, [first])
    refs = [first.source_id]
    assert kgk.confirmations("ana", refs, unavailable, allowed=allowed)[0] == ()
    assert kgk.confirmations("ana", refs, lambda *_: s, allowed=allowed) == (tuple(refs), {})
    s.status = "retracted"
    s.retracted_at = START + timedelta(minutes=5)
    correction = kgk.observation("ana", s, NOW, allowed=allowed)
    report = a.step(NOW, [correction])
    assert report.received[0].outcome == "accepted" and report.changes
    assert not kgk.confirmations("ana", refs, lambda *_: s, allowed=allowed)[0]


def test_observer_retry_is_read_only():
    a = Instance(resolved(profile()))
    brainstorm(a)
    saved = a.snapshot()
    q = observer.Outbox("s")
    for e in a.trace:
        q.enqueue(e, fallback_time=START)
    with pytest.raises(TimeoutError):
        q.flush(SimpleNamespace(record=unavailable))
    assert q.pending == len(a.trace)
    sent = []

    def record(**event):
        sent.append(event)
        return SimpleNamespace(status="admitted")

    q.flush(SimpleNamespace(record=record))
    assert len(sent) == len(a.trace) and not q.pending
    assert len({e["source_event_id"] for e in sent}) == len(sent)
    assert "barrel" not in str(sent) and a.snapshot() == saved


@pytest.mark.parametrize("text", [profile(), FULL], ids=["core", "full"])
@pytest.mark.parametrize("branch", ["useful", "solved", "interruption"])
def test_host_rehearsal(text, branch):
    r = resolved(text)
    a = Instance(r)
    b = Instance(resolved(text.replace('id = "ana"', 'id = "bea"')))
    brainstorm(a)
    saved = a.snapshot()
    a = Instance.restore(r, saved)
    cue = wedding if branch == "interruption" else ask
    report = cue(a, NOW, may_offer=True, inference_calls=0)
    assert len(report.offers) == int(branch != "interruption")
    delivered = []
    for offer in report.offers:
        if branch == "solved":
            a.step(
                NOW, [said("kit", "k1", NOW, "already solved", SOLVED)], effort=0, inference_calls=0
            )
        if a.claim(NOW, offer.id, executor="chat", authorized_by="host").granted:
            delivered.append(offer.id)
    assert len(delivered) == int(branch == "useful")
    a = Instance.restore(r, a.snapshot())
    assert not a.step(NOW, may_offer=True).offers
    assert replay(a.trace, r).difference is None
    assert replay(a.trace, r, saved).difference is None
    b.step(NOW, [a.audit.observations[0].input])
    assert not b.audit.observations and not b.audit.learned


def test_silent_month_with_no_new_input_and_no_external_calls():
    from test_idle import NOBODY, Clock, door, live_alone

    from mcr.pacer import Allowance, Cost, Pacer

    r = resolved(Path("examples/idle.toml").read_text().replace("daydreamer", "ana"))
    a = Instance(r)
    clock = Clock()
    limits = Allowance(per_day=Cost(steps=5, effort=500, inference=0))
    pacer = Pacer(a, NOBODY, limits, clock)
    with pacer.live():
        a.step(START, [door(0, "open"), said("ana", "second", START, "A door", SOLVED)])
    live_alone(pacer, clock, START + timedelta(days=31))
    clock.now = START + timedelta(days=31)
    pacer.tick()
    grants = [e for e in a.trace if e.get("grants")]
    assert 0 < len(grants) <= 32 * 5
    assert all(
        not e["received"] and not e["may_offer"] and not e["budget"]["inference_calls"][0]
        for e in grants
    )
    assert len(a.audit.observations) == 2
    assert replay(a.trace, r).difference is None


def test_every_builtin_runs_and_the_empty_profile_writes_no_module_state():
    ran = set()
    embed = (
        INTEGRATED.replace("similarity.lexical", "similarity.embedding")
        + """
[services.embed]
location="local"
driver="openai-compatible"
endpoint="http://127.0.0.1:8801/v1"
model="fixture"
"""
    )
    for text in (INTEGRATED, embed, profile()):
        r = resolved(text)
        a = Instance(r)
        report = a.step(START)
        ran.update(m.module_id for m in report.ran)
        if not r.modules:
            assert not report.ran and not a.audit.module_state and not a.audit.learned
        assert replay(a.trace, r).difference is None
    assert ran == {s.id for s in BUILT_IN}


def test_missing_grant_or_provider_record_cannot_silently_replay():
    import json

    from mcr.replay import ReplayError
    from mcr.trace import Trace

    r = resolved()
    a = Instance(r)
    a.step(START)
    for field in ("answers", "grants"):
        entries = list(a.trace)
        del entries[1][field]
        with pytest.raises(ReplayError, match=field):
            replay(Trace(map(json.dumps, entries)), r)


@pytest.mark.parametrize(
    "status,committed,atomic,expected",
    [
        ("failed", True, True, Outcome.UNKNOWN),
        ("failed", False, True, Outcome.FAILED),
        ("cancelled", False, False, Outcome.UNKNOWN),
        ("timed_out", False, True, Outcome.UNKNOWN),
    ],
)
def test_mar_never_assumes_rollback(status, committed, atomic, expected):
    result = SimpleNamespace(status=status, committed=committed)
    assert mar.receipt("id", result, atomic=atomic).outcome == expected


def test_failed_confirmation_stops_dispatch_before_submission():
    from dataclasses import replace

    from test_goals import GET_PART

    a = Instance(resolved(profile()))
    ref = kgk.reference("workshop", "part")
    option = replace(GET_PART.options[0], needs_confirmed=(ref,))
    offer = offer_order(a, replace(GET_PART, options=(option,)))
    confirmed, errors = kgk.confirmations(
        a.id, offer.needs_confirmed, unavailable, allowed=lambda *_: True
    )
    sent = []
    claim, receipt = mar.dispatch(
        a,
        NOW,
        offer.id,
        agent_id="worker",
        authorized_by="host",
        submit=lambda **request: sent.append(request),
        confirmed=confirmed,
    )
    assert errors and not claim.granted and receipt is None and not sent


@pytest.fixture
def baseline_server():
    server = FakeService()
    try:
        yield server
    finally:
        server.server.shutdown()
        server.server.server_close()


@pytest.mark.parametrize("branch", ["useful", "solved", "interruption"])
def test_external_baseline_input_contract(branch, baseline_server):
    """Rehearse the same events with a recorded model stand-in. No research scoring."""
    from mcr.data import to_line

    core = Instance(resolved(profile()))
    brainstorm(core)
    cue = wedding if branch == "interruption" else ask
    cue(core, NOW, inference_calls=0)
    if branch == "solved":
        core.step(
            NOW, [said("kit", "k1", NOW, "already solved", SOLVED)], effort=0, inference_calls=0
        )
    facts = [o.input for o in core.audit.observations]

    from test_services import asks, says

    from mcr import WorkRequest

    fake = baseline_server
    fake.reply = lambda body: says('{"decision":"wait"}')
    assert all(item.actor == "ana" for item in facts)
    for retrieve in (False, True):
        # Ordinary lexical retrieval, with the latest event always present.
        terms = set(facts[-1].content.lower().split())
        saved = sorted(
            facts[:-1],
            key=lambda i: len(terms.intersection(i.content.lower().split())),
            reverse=True,
        )
        context = saved[:1] if retrieve else facts[:-1]
        prompt = to_line([*context, facts[-1]])
        work = asks(
            WorkRequest("generate", "Choose wait or offer from this evidence: " + prompt), fake
        )
        assert work.answer.text == '{"decision":"wait"}'
        assert fake.requests[-1][1]["messages"][-1]["content"].endswith(prompt)
    assert len(fake.requests) == 2


def test_full_profile_survives_a_missed_cue_and_restart():
    r = resolved()
    a = Instance(r)
    brainstorm(a)
    ask(a, NOW, effort=0, inference_calls=0)
    snap = a.snapshot(compact=True)
    b = Instance.restore(r, snap)
    for instance in (a, b):
        report = instance.step(NOW, may_offer=True, inference_calls=0)
        assert len(report.offers) == 1
        assert instance.claim(
            NOW, report.offers[0].id, executor="chat", authorized_by="host"
        ).granted
        restarted = Instance.restore(r, instance.snapshot())
        assert not restarted.step(NOW, may_offer=True).offers
        assert replay(restarted.trace, r, snap).difference is None
    assert a.audit.proposals == b.audit.proposals
