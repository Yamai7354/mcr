"""Do instances run exactly what their profiles say, separately from each other?"""

import socket
import threading

import pytest
from host import Host, at, profile

from mcr import Development, ModuleStartError, Phase, StepError


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("MCR tried to open a network connection")

    monkeypatch.setattr(socket, "socket", refuse)


def test_two_instances_run_their_own_profiles_without_network_or_threads(no_network):
    host = Host()
    host.module("recall.cued", Phase.RECALL)
    host.module("thinking.reflection", Phase.MAINTAIN)
    threads = threading.active_count()

    with (
        host.start(profile("recall.cued", instance_id="ana")) as ana,
        host.start(profile("recall.cued", "thinking.reflection", instance_id="bea")) as bea,
    ):
        ana.step(at("09:00"))
        bea.step(at("09:00"))
        ana.step(at("09:00"))
        assert threading.active_count() == threads

    assert [event for event in host.events if event[0] == "ana"] == [
        ("ana", "recall.cued", "built"),
        ("ana", "recall.cued", "ran recall 1"),
        ("ana", "recall.cued", "ran recall 2"),
        ("ana", "recall.cued", "closed"),
    ]
    assert ("bea", "thinking.reflection", "ran maintain 1") in host.events
    assert ("bea", "recall.cued", "ran recall 2") not in host.events


@pytest.mark.parametrize("position", ["off", None])
def test_a_module_that_is_off_is_never_built_or_called(position):
    host = Host()
    host.module("recall.cued")
    host.module("thinking.reflection")
    extra = f'"thinking.reflection" = "{position}"' if position else ""

    with host.start(profile("recall.cued", extra=extra)) as instance:
        for _ in range(3):
            instance.step(at("09:00"))
        assert instance.record["off"] == ["thinking.reflection"]

    assert {module_id for _, module_id, _ in host.events} == {"recall.cued"}


def test_modules_run_by_phase_then_dependency():
    host = Host()
    host.module("a.maintains", Phase.MAINTAIN, Phase.PERCEIVE)
    host.module("b.needs", Phase.RECALL, requires=["similarity"])
    host.module("c.provides", Phase.RECALL, provides=["similarity"])

    with host.start(profile("a.maintains", "b.needs", "c.provides")) as instance:
        ran = [(run.phase, run.module_id) for run in instance.step(at("09:00")).ran]

    assert ran == [
        (Phase.PERCEIVE, "a.maintains"),
        (Phase.RECALL, "c.provides"),
        (Phase.RECALL, "b.needs"),
        (Phase.MAINTAIN, "a.maintains"),
    ]


@pytest.mark.parametrize(("development", "learning"), [("live", True), ("frozen", False)])
def test_development_reaches_only_modules_that_learn_and_is_recorded(development, learning):
    host = Host()
    host.module("identity.style", develops={"habit": Development()})
    host.module("recall.cued")

    with host.start(profile("identity.style", "recall.cued", development=development)) as instance:
        instance.step(at("09:00"))
        recorded = {module["id"]: module["learning"] for module in instance.record["modules"]}

    assert host.setups["ana", "identity.style"].learning is learning
    assert host.setups["ana", "recall.cued"].learning is False
    assert recorded == {"identity.style": learning, "recall.cued": None}
    assert instance.record["development"] == {"value": development, "source": "profile"}


def test_a_failing_module_aborts_the_step_and_names_itself():
    host = Host()

    def fail_once(context):
        if host.events.count(("ana", "recall.cued", "ran recall 1")) == 1:
            raise ValueError("no cue")

    host.module("recall.cued", Phase.RECALL, on_run=fail_once)
    host.module("thinking.reflection", Phase.MAINTAIN)

    with host.start(profile("recall.cued", "thinking.reflection")) as instance:
        with pytest.raises(StepError, match=r"step 1 aborted by module recall\.cued") as caught:
            instance.step(at("09:00"))
        assert isinstance(caught.value.__cause__, ValueError)
        assert ("ana", "thinking.reflection", "ran maintain 1") not in host.events
        assert instance.step(at("09:00")).step == 1


def test_a_module_that_cannot_start_leaves_nothing_open():
    host = Host()

    def fail():
        raise OSError("file is missing")

    host.module("a.first")
    host.module("b.second", on_build=fail)

    with pytest.raises(ModuleStartError, match=r"b\.second"):
        host.start(profile("a.first", "b.second"))
    assert host.events == [("ana", "a.first", "built"), ("ana", "a.first", "closed")]


def test_a_closed_instance_refuses_to_step():
    instance = Host().start(profile())
    instance.close()
    instance.close()
    with pytest.raises(RuntimeError, match="closed"):
        instance.step(at("09:00"))
