"""Can a model help without being trusted, waited on, or told what must stay private?

A real HTTP server on this machine plays the inference service.
"""

import json
import socket
import subprocess
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from host import Host, at, profile, service, told
from test_goals import FOUND, GET_PART, MISSING

from mcr import (
    Answer,
    AnswerOutcome,
    Choice,
    Chosen,
    Instance,
    ProfileError,
    Question,
    RecordType,
    ServiceError,
    Services,
    StepError,
    Topic,
    WorkRequest,
    WorkStatus,
    read_env_file,
    replay,
    run_opportunity,
)

PART = Topic("part-7", "status")
KEY = "key-that-must-not-leak"
FOUND_YET = Question("q", "Was it found?", (Choice("y", "Yes"), Choice("n", "No")))
DECIDE = WorkRequest("decide", "It was behind the shelf.", questions=(FOUND_YET,))
WRITE = WorkRequest("generate", "Say something about shelves.")


class FakeService:
    """Gives scripted replies and remembers every request it received."""

    def __init__(self) -> None:
        self.reply = lambda body: {}
        self.requests: list[tuple[str, dict, str | None]] = []
        self.busiest = self._busy = 0
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake._lock:
                    fake._busy += 1
                    fake.busiest = max(fake.busiest, fake._busy)
                fake.requests.append((self.path, body, self.headers["Authorization"]))
                reply = fake.reply(body)
                with fake._lock:
                    fake._busy -= 1
                status, headers = 200, {}
                if isinstance(reply, tuple):
                    status, headers, reply = reply
                data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                try:
                    self.send_response(status)
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the caller stopped waiting

            def do_GET(self):  # what a followed redirect would arrive as
                fake.requests.append((self.path, {}, self.headers["Authorization"]))
                self.send_error(404)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()


@pytest.fixture
def fake():
    fake = FakeService()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def says(text, **more):
    message = {"message": {"content": text}, "finish_reason": "stop"}
    usage = {"prompt_tokens": 12, "completion_tokens": 3}
    return {"model": "test-1", "choices": [{**message, **more}], "usage": usage}


def asker(*requests, services=("generate", "decide"), reads=()):
    """A host whose one module asks its questions in the first step."""
    host = Host()

    def run(context):
        if context.step == 1:
            context.questions.extend(requests)

    host.module("a.asks", services=services, reads=reads, on_run=run)
    return host


def settings(*tables, calls=5, cloud=()):
    limits = f"[budget]\ninference_calls = {calls}"
    permissions = f"[permissions]\ncloud = {json.dumps(cloud)}"
    return "\n".join([limits, permissions, *tables])


def asks(request, fake, env=None, **more):
    """Ask one question through a real connection. Returns the finished work."""
    host = asker(request, services=(request.role,))
    tables = [service(request.role, endpoint=fake.url, **more)]
    resolved = host.resolve(profile("a.asks", extra=settings(*tables)))
    with Instance(resolved) as ana:
        run_opportunity(ana, Services.for_profile(resolved, env or {}), at("09:00"))
        assert replay(ana.trace, resolved).difference is None
        assert KEY not in ana.snapshot().text
        return ana.audit.work[-1]


def test_a_written_answer_comes_back_with_its_model_and_usage(fake):
    fake.reply = lambda body: says("Shelves hold things.")
    work = asks(WRITE, fake, {"THE_KEY": KEY}, key_env="THE_KEY")
    assert (work.status, work.answer.text) == (WorkStatus.ANSWERED, "Shelves hold things.")
    assert (work.answer.model, work.answer.input_tokens, work.answer.output_tokens) == (
        "test-1",
        12,
        3,
    )
    [(path, body, authorization)] = fake.requests
    assert (path, authorization) == ("/v1/chat/completions", f"Bearer {KEY}")
    assert body["messages"][-1]["content"] == WRITE.prompt


def test_the_model_can_be_named_in_the_environment(fake):
    fake.reply = lambda body: says("Hi.")
    asks(WRITE, fake, {"THE_MODEL": "chosen-by-operator"}, model_env="THE_MODEL")
    assert fake.requests[0][1]["model"] == "chosen-by-operator"


def test_how_long_a_model_may_think_is_sent_only_when_it_is_set(fake):
    fake.reply = lambda body: says("Hi.")
    asks(WRITE, fake)
    asks(WRITE, fake, reasoning_effort="low")
    assert [body.get("reasoning_effort") for _, body, _ in fake.requests] == [None, "low"]


def test_both_kinds_of_service_answer_the_same_closed_question(fake):
    fake.reply = lambda body: says('{"q": "y"}')
    written = asks(DECIDE, fake).answer.chosen
    fake.reply = lambda body: {
        "answers": {"q": {"choice": "y", "probabilities": {"y": 0.9, "n": 0.1}}}
    }
    decided = asks(DECIDE, fake, driver="systemone").answer.chosen
    assert written == (Chosen("q", "y"),)
    assert decided == (Chosen("q", "y", 0.9),)


@pytest.mark.parametrize(
    ("reply", "outcome", "detail"),
    [
        (b"<html>", AnswerOutcome.MALFORMED, "the reply is not JSON"),
        ({"choices": []}, AnswerOutcome.MALFORMED, "the reply has no message"),
        (says("yes"), AnswerOutcome.MALFORMED, "the answers are not a JSON object"),
        (says('{"q": "y'), AnswerOutcome.MALFORMED, "the answers are not a JSON object"),
        (says('{"q": "y"}', finish_reason="length"), AnswerOutcome.MALFORMED, "was cut off"),
        ((503, {}, b""), AnswerOutcome.UNAVAILABLE, "status 503"),
        ((401, {}, KEY.encode()), AnswerOutcome.FAILED, "status 401"),
    ],
)
def test_a_bad_reply_is_a_recorded_failure(fake, reply, outcome, detail):
    fake.reply = lambda body: reply
    work = asks(DECIDE, fake, {"THE_KEY": KEY}, key_env="THE_KEY")
    assert (work.status, work.answer.outcome) == (WorkStatus.FAILED, outcome)
    assert detail in work.reason


@pytest.mark.parametrize("text", ['{"q": "maybe"}', "{}", '{"q": "y", "extra": "y"}'])
def test_an_answer_outside_the_choices_is_never_used(fake, text):
    fake.reply = lambda body: says(text)
    work = asks(DECIDE, fake)
    assert work.status is WorkStatus.FAILED
    assert work.reason.startswith("malformed")


def test_a_slow_service_times_out(fake):
    fake.reply = lambda body: time.sleep(1.5) or says("late")
    started = time.monotonic()
    work = asks(WRITE, fake, timeout_seconds=1)
    assert time.monotonic() - started < 1.4
    assert work.answer.outcome is AnswerOutcome.TIMEOUT


def test_an_absent_service_is_reported_and_everything_else_carries_on():
    host = asker(WRITE, services=["generate"])
    resolved = host.resolve(profile("a.asks", extra=settings(service("generate"))))
    with Instance(resolved) as ana:
        reports = run_opportunity(
            ana,
            Services.for_profile(resolved),
            at("09:00"),
            [told("operator", "m1", "09:00", MISSING, goals=(GET_PART,))],
            may_offer=True,
        )
        assert ana.audit.work[-1].answer.outcome is AnswerOutcome.UNAVAILABLE
        assert [p.id for p in reports[-1].offers] == ["ana/p1"]


def test_a_redirect_is_not_followed(fake):
    elsewhere = FakeService()
    fake.reply = lambda body: (302, {"Location": elsewhere.url}, b"")
    work = asks(WRITE, fake, {"THE_KEY": KEY}, key_env="THE_KEY")
    elsewhere.server.shutdown()
    elsewhere.server.server_close()
    assert (work.status, elsewhere.requests) == (WorkStatus.FAILED, [])


def test_a_local_request_ignores_a_proxy(fake, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    fake.reply = lambda body: says("Here.")
    assert asks(WRITE, fake).status is WorkStatus.ANSWERED


def test_instances_that_share_services_share_their_slots(fake):
    fake.reply = lambda body: time.sleep(0.05) or says("Done.")
    host = asker(WRITE, services=["generate"])
    table = service("generate", endpoint=fake.url, slots=2)
    minds = [
        Instance(host.resolve(profile("a.asks", instance_id=name, extra=settings(table))))
        for name in ("ana", "bea", "cy", "dee", "eli")
    ]
    services = Services.for_profile(
        host.resolve(profile("a.asks", instance_id="ana", extra=settings(table)))
    )
    threads = [
        threading.Thread(target=run_opportunity, args=(mind, services, at("09:00")))
        for mind in minds
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(mind.audit.work[-1].status is WorkStatus.ANSWERED for mind in minds)
    assert fake.busiest == 2


def test_nothing_is_started_or_contacted_until_a_step_releases_a_question(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("MCR started a program or opened a connection")

    host = asker(WRITE, services=["generate"])
    resolved = host.resolve(profile("a.asks", extra=settings(service("generate"), calls=0)))
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    with Instance(resolved) as ana:
        run_opportunity(ana, Services.for_profile(resolved), at("09:00"))
        assert ana.audit.work[-1].status is WorkStatus.WAITING


def test_the_steps_of_one_opportunity_share_one_budget(fake):
    fake.reply = lambda body: says("More?")
    host = Host()
    host.module(
        "a.asks", services=["generate"], on_run=lambda context: context.questions.append(WRITE)
    )
    table = service("generate", endpoint=fake.url)
    resolved = host.resolve(profile("a.asks", extra=settings(table, calls=3)))
    with Instance(resolved) as ana:
        reports = run_opportunity(ana, Services.for_profile(resolved), at("09:00"))
    assert (len(reports), len(fake.requests)) == (4, 3)


# What the core does with answers, wherever they come from.


def answer(work_id="ana/w1", **more):
    return Answer(work_id, AnswerOutcome.OK, **more)


def test_an_answer_to_an_outdated_question_is_kept_and_not_used():
    host = asker(replace(WRITE, relies_on=(PART,)), services=["generate"])
    with host.start(profile("a.asks", extra=settings(service("generate")))) as ana:
        ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING)])
        news = [told("bea", "m1", "09:01", FOUND)]
        [result] = ana.step(at("09:01"), news, answers=[answer(text="Order it.")]).answers
        assert not result.used
        assert result.reason == "answered a stale question: ana/b1 changed meanwhile"
        assert ana.audit.work[-1].answer.text == "Order it."


def test_an_answer_reaches_only_the_mind_that_asked_and_only_once():
    host = asker(WRITE, services=["generate"])
    extra = settings(service("generate"))
    with (
        host.start(profile("a.asks", extra=extra)) as ana,
        host.start(profile("a.asks", instance_id="bea", extra=extra)) as bea,
    ):
        ana.step(at("09:00"))
        bea.step(at("09:00"))
        [wrong] = bea.step(at("09:01"), answers=[answer(text="Hi")]).answers
        assert (wrong.used, wrong.reason) == (False, "this instance never asked that")
        first, again = ana.step(at("09:01"), answers=[answer(text="Hi"), answer(text="Ha")]).answers
        assert (first.used, again.used) == (True, False)
        assert ana.audit.work[-1].answer.text == "Hi"


def test_a_question_sent_before_a_restore_is_given_up_and_can_be_asked_again():
    host = asker(WRITE, services=["generate"])
    resolved = host.resolve(profile("a.asks", extra=settings(service("generate"))))
    with Instance(resolved) as first:
        first.step(at("09:00"))
        saved = first.snapshot()
    with Instance.restore(resolved, saved) as second:
        work = second.audit.work[-1]
        assert (work.status, work.reason) == (
            WorkStatus.FAILED,
            "restored before an answer came",
        )
        [late] = second.step(at("09:01"), answers=[answer(text="Hi")]).answers
        assert not late.used


# What may leave the machine.

PRIVATE = {"stays_local": True}


def test_a_cloud_service_needs_permission_and_the_question_waits_for_it():
    host = asker(WRITE, services=["generate"])
    table = service("generate", "cloud")
    with host.start(profile("a.asks", extra=settings(table))) as ana:
        assert ana.step(at("09:00")).questions == ()
        work = ana.audit.work[-1]
        assert (work.status, work.reason) == (
            WorkStatus.BLOCKED,
            'permission: this instance may not send "generate" to the cloud',
        )
        ana.step(at("09:01"))
        assert len(ana.audit.work) == 2, "it does not repeat the refusal"
        saved = ana.snapshot()
    allowed = host.resolve(profile("a.asks", extra=settings(table, cloud=["generate"])))
    with Instance.restore(allowed, saved) as ana:
        assert [w.id for w in ana.step(at("09:02")).questions] == ["ana/w1"]


@pytest.mark.parametrize(
    ("request_", "inputs", "blocked"),
    [
        (
            replace(WRITE, about="ana/o1"),
            [told("operator", "m1", "09:00", content="My secret", **PRIVATE)],
            "ana/o1",
        ),
        (
            replace(WRITE, about="ana/o2", includes=("ana/g1",)),
            [
                told("operator", "m1", "09:00", goals=(GET_PART,), **PRIVATE),
                told("operator", "m2", "09:00", content="Hello"),
            ],
            "ana/g1",
        ),
        (
            replace(WRITE, relies_on=(PART,)),
            [
                told("operator", "m1", "08:00", MISSING, **PRIVATE),
                told("bea", "m1", "09:00", FOUND),
            ],
            "ana/b1",
        ),
    ],
)
def test_a_private_record_and_all_that_came_from_it_stay_here(request_, inputs, blocked):
    host = asker(request_, services=["generate"])
    here = settings(service("generate"))
    away = settings(service("generate", "cloud"), cloud=["generate"])
    with host.start(profile("a.asks", extra=away)) as ana:
        assert ana.step(at("09:00"), inputs).questions == ()
        assert ana.audit.work[-1].reason == f"permission: {blocked} must stay on this machine"
    with host.start(profile("a.asks", extra=here)) as ana:
        [sent] = ana.step(at("09:00"), inputs).questions
        assert blocked in sent.includes, "the trace names every record that was sent"


def test_a_request_that_cannot_fit_fails_before_it_is_sent():
    host = asker(WRITE, services=["generate"])
    table = service("generate", max_input_characters=10)
    with host.start(profile("a.asks", extra=settings(table))) as ana:
        assert ana.step(at("09:00")).questions == ()
        assert ana.audit.work[-1].reason == "too long for the service"


# Configuration.


def test_a_module_cannot_run_or_ask_without_a_configured_service():
    host = asker(WRITE, services=["generate"])
    with pytest.raises(ProfileError, match=r'needs a "generate" service'):
        host.resolve(profile("a.asks"))
    sneaky = asker(WRITE, services=[])
    with sneaky.start(profile("a.asks", extra=settings(service("generate")))) as ana:
        with pytest.raises(StepError) as caught:
            ana.step(at("09:00"))
        assert "did not declare" in str(caught.value.__cause__)


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        (replace(WRITE, questions=(FOUND_YET,)), "other roles take none"),
        (replace(DECIDE, questions=()), "needs questions"),
        (replace(WRITE, about="ana/o9"), "ana/o9 is not an observation, a goal or a thought"),
        (replace(DECIDE, questions=(FOUND_YET, FOUND_YET)), "share an ID"),
        (replace(DECIDE, questions=(replace(FOUND_YET, choices=()),)), "at least two choices"),
    ],
)
def test_a_module_that_asks_nonsense_is_stopped(bad, problem):
    with asker(bad).start(
        profile("a.asks", extra=settings(service("generate"), service("decide")))
    ) as ana:
        with pytest.raises(StepError) as caught:
            ana.step(at("09:00"))
        assert problem in str(caught.value.__cause__)


def test_secrets_are_named_in_the_record_and_missing_ones_are_reported(tmp_path):
    table = service("generate", endpoint_env="THE_URL", key_env="THE_KEY")
    resolved = asker().resolve(profile("a.asks", extra=settings(table, service("decide"))))
    assert resolved.record()["services"]["generate"]["key_env"] == "THE_KEY"

    path = tmp_path / ".env"
    path.write_bytes(
        b"\xef\xbb\xbfTHE_URL='http://127.0.0.1:9/v1'\n# note\n\nexport OTHER = a=b \n"
    )
    env = read_env_file(path)
    assert env == {"THE_URL": "http://127.0.0.1:9/v1", "OTHER": "a=b"}
    with pytest.raises(ServiceError, match="needs THE_KEY, which is not set"):
        Services.for_profile(resolved, env)


def test_a_private_belief_never_becomes_public_again():
    host = Host()
    host.module("a.idle", reads=[RecordType.BELIEFS])
    with host.start(profile("a.idle")) as ana:
        ana.step(at("09:00"), [told("operator", "m1", "09:00", MISSING, **PRIVATE)])
        ana.step(at("10:00"), [told("bea", "m1", "10:00", FOUND)])
        assert [belief.stays_local for belief in ana.audit.beliefs] == [True, True]


def test_an_embedding_comes_back_with_length_one(fake):
    fake.reply = lambda body: {"model": "e-1", "data": [{"embedding": [3, 4]}]}
    work = asks(WorkRequest("embed", "The side door is open."), fake)
    assert fake.requests[0][:2] == (
        "/v1/embeddings",
        {"model": "test", "input": ["The side door is open."]},
    )
    assert (work.answer.numbers, work.answer.model) == ((0.6, 0.8), "e-1")


@pytest.mark.parametrize("reply", [{"data": []}, {"data": [{"embedding": [0, 0]}]}, {}])
def test_an_embedding_that_says_nothing_is_a_failure(fake, reply):
    fake.reply = lambda body: reply
    assert asks(WorkRequest("embed", "Hello"), fake).answer.outcome is AnswerOutcome.MALFORMED
