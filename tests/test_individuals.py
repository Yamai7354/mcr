from datetime import timedelta

from host import at, profile, told

from mcr import BUILT_IN, Claim, Instance, SourceRef, parse_profile, replay, resolve
from mcr.modules.identity import IDENTITY

NOW = at("08:00")
IDS = [m.id for m in IDENTITY]


def individual(*modules, **kw):
    return resolve(parse_profile(profile(*(modules or IDS), **kw)), BUILT_IN)


def episode(n, **fields):
    return told(
        "ana",
        str(n) + str("success" in fields),
        "08:00",
        *(Claim(str(n), k, v) for k, v in fields.items()),
        scope="room" + str(n % 2),
    )


def note(report, module):
    return next(n for n in report.notes if n["module"] == module)


def practice(a, n, move="test", success=True):
    who = ["bea", "cy"][n % 2]
    first = a.step(NOW, [episode(n, task="repair", audience=who, aid="notes")])
    last = a.step(
        NOW, [episode(n, task="repair", audience=who, move=move, success=success, used="notes")]
    )
    return first, last


def test_specialization_reversal_and_frozen_restart():
    r = individual()
    a, b = Instance(r), Instance(r)
    for n in range(36):
        x, _ = practice(a, n)
        y, _ = practice(b, n, "ask")
    style = "identity.style"
    assert note(x, style)["move"] == "test" and note(y, style)["move"] == "ask"
    assert len(note(x, style)["episodes"]) == 35 and note(x, style)["cost"] == 1
    assert (
        a.audit.module_state["identity.dispositions"]["seed"]
        == b.audit.module_state["identity.dispositions"]["seed"]
    )
    assert note(a.step(NOW, [episode(100, task="other")]), style)["cost"] == 2
    saved = a.snapshot()
    frozen = Instance.restore(individual(development="frozen"), saved)
    before = frozen.audit.learned
    for n in range(40, 80):
        practice(frozen, n, "ask")
        first, _ = practice(a, n, "ask")
        if n == 42:
            assert note(first, style)["move"] == "test"
    assert note(first, style)["move"] == "ask"
    assert frozen.audit.learned == before
    assert note(practice(frozen, 81)[0], style)["move"] == "test"
    assert replay(a.trace, r, saved).difference is None


def test_prediction_must_precede_actual_use():
    a = Instance(individual())
    meta = "identity.metacognition"
    _, result = practice(a, 1, success=False)
    assert not note(result, meta)["compensated"]
    first, result = practice(a, 2, success=False)
    assert note(first, meta)["prediction"] < 0.5 and note(result, meta)["compensated"]
    a.step(NOW, [episode(3, task="repair", aid="calendar")])
    result = a.step(NOW, [episode(3, task="repair", success=True, used="notes")])
    assert not note(result, meta)["compensated"]


def test_betrayal_correction_history_and_decay():
    pair = [
        Instance(individual(instance=[f'on_correction="{mode}"']))
        for mode in ("persist", "withdraw")
    ]
    for i in range(18):
        for a in pair:
            a.step(NOW, [told("cy", str(i), "08:00", Claim("bea", "keeps promises", False))])
        assert pair[0].audit.beliefs == pair[1].audit.beliefs
    for a in pair:
        a.step(
            NOW,
            [
                told(
                    "cy",
                    "fixed",
                    "08:00",
                    corrects=tuple(SourceRef("cy", str(i)) for i in range(18)),
                )
            ],
        )
        assert all(x.corrected for x in a.audit.learned["identity.others/caution/bea"])

    def check(a, n, days):
        return note(
            a.step(NOW + timedelta(days=days), [episode(n, task="share", audience="bea")]),
            "identity.style",
        )["cautious"]

    assert [check(a, 20, 0) for a in pair] == [True, False]
    assert pair[0].audit.observations == pair[1].audit.observations
    assert pair[0].audit.beliefs == pair[1].audit.beliefs
    assert not check(pair[0], 21, 180)


def test_elastic_reserves_maintenance_without_borrowing_from_intake():
    r = individual("resources.elastic", "identity.style", "identity.self", "identity.metacognition")
    a = Instance(r)
    s = a.step(NOW, [episode(1, task="x")], effort=4)
    assert note(s, "resources.elastic")["backlog"] == 1
    a = Instance.restore(r, a.snapshot())
    s = a.step(NOW, [told("ana", "fix", "08:00", corrects=(SourceRef("ana", "1False"),))], effort=0)
    assert s.received[0].outcome == "accepted"
    assert a.audit.module_state["resources.elastic"]["backlog"] == 1
    s = a.step(NOW, effort=8)
    assert note(s, "resources.elastic")["repaid"] == 1 and s.effort_used <= 8
    assert replay(a.trace, r).difference is None


def test_compact_retains_correctable_support_and_freeze_stops_decay():
    r = individual(instance=['on_correction="withdraw"'])
    a = Instance(r)
    for n in range(16):
        practice(a, n)
    snap = a.snapshot(compact=True)
    assert len(snap.text) < len(a.snapshot().text)
    b = Instance.restore(r, snap)
    assert b.audit.learned == a.audit.learned
    b.step(NOW, [told("ana", "fix", "08:00", corrects=(SourceRef("ana", "0True"),))])
    assert b.audit.learned["identity.style/habit/repair"][0].withdrawn == "corrected"
    assert replay(b.trace, r, snap).difference is None
    frozen = individual(development="frozen")
    b = Instance.restore(frozen, snap)
    for year in range(1, 6):
        now = NOW + timedelta(days=365 * year)
        result = b.step(now, [episode(100 + year, task="repair")])
        assert note(result, "identity.style")["cost"] == 1
        b = Instance.restore(frozen, b.snapshot(compact=True))
    assert b.audit.learned == a.audit.learned
    assert replay(b.trace, frozen, snap).difference is None


def test_audience_changes_tone_separately_from_move_and_identities_are_private():
    a = Instance(individual(extra='[settings."identity.self"]\nideal="patient"'))
    a.step(
        NOW,
        [
            told("bea", "rating", "08:00", Claim("ana", "rating", True)),
            told("ana", "k", "08:00", Claim("3", "told", "bea")),
        ],
    )

    def choose(n, who):
        return note(a.step(NOW, [episode(n, task="repair", audience=who)]), "identity.style")

    neutral, formal, informed = choose(1, ""), choose(2, "bea"), choose(3, "bea")
    assert neutral["move"] == formal["move"] != informed["move"]
    assert neutral["tone"] != formal["tone"] == informed["tone"]
    view = a.audit.module_state["identity.self"]
    assert view["ideal"] == "patient" and view["reflected"]["bea"][1]
    assert not a.audit.learned
    assert Instance(individual()).audit.module_state == {}


def test_pre_model_move_reaches_the_actual_request_and_replays():
    from garden import DESIGN, START, UNSOLVED, ask, said
    from test_initiative import CUE, VAGUE, WRITES

    r = individual(*IDS, "thinking.deliberation", extra=WRITES)
    a = Instance(r)
    practice(a, 0)
    a.step(START, [said("rae", "r1", START, "Help", UNSOLVED, goals=(DESIGN,))])
    result = a.step(
        START,
        [
            said(
                "ana",
                "idea",
                START,
                "Leaking barrel",
                Claim("try", "task", "repair"),
                thoughts=(VAGUE,),
            )
        ],
    )
    assert note(result, "identity.style")["episodes"]
    [work] = ask(a, CUE).questions
    assert work.request.prompt.startswith("First move: test.")
    assert replay(a.trace, r).difference is None


def test_nudge_distinguishes_an_omission_from_a_rejected_candidate():
    a = Instance(individual())
    for n in range(10):
        practice(a, n)

    def move(n, **kw):
        return note(a.step(NOW, [episode(n, task="repair", **kw)]), "identity.style")

    first = move(15)
    assert "ask" not in first["candidates"]
    next_move = move(16, nudge="ask")
    assert next_move["rejected"]["ask"] == "habit and seed"
    assert next_move["move"] == first["move"]


def test_one_gap_or_many_is_the_same_for_habits_and_self_estimates():
    r = individual()
    a = Instance(r)
    for n in range(8):
        practice(a, n)
    b = Instance.restore(r, a.snapshot())
    for day in range(1, 90):
        b.step(NOW + timedelta(days=day))

    def probe(instance):
        report = instance.step(NOW + timedelta(days=90), [episode(90, task="repair")])
        return [{k: v for k, v in n.items() if k != "step"} for n in report.notes]

    assert probe(a) == probe(b)
