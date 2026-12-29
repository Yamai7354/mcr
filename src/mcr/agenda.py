"""Work waiting for a service, and requests to be given time. Design: docs/time.md.

The core cannot wake itself. It tells the host when it would like to think again and why, and
the host decides.
"""

from collections.abc import Collection, Iterable
from dataclasses import replace
from datetime import UTC, datetime

from mcr.beliefs import changed_since, rely_on
from mcr.memory import Memory
from mcr.records import (
    LIVE_THOUGHT,
    SELF_CHOSEN,
    After,
    Answer,
    AnswerOutcome,
    AnswerResult,
    Goal,
    GoalStatus,
    OpportunityReason,
    OpportunityRequest,
    OpportunityStatus,
    ProposalStatus,
    Unread,
    Want,
    Work,
    WorkRequest,
    WorkStatus,
)
from mcr.resolver import ResolvedProfile
from mcr.state import State
from mcr.thoughts import exists, next_opening, next_times

_NEVER = datetime.max.replace(tzinfo=UTC)
_UNANSWERED = (OpportunityStatus.OPEN, OpportunityStatus.DEFERRED)


def queue_work(state: State, module_id: str, requests: Iterable[WorkRequest]) -> None:
    """Accept a module's requests. A request that makes no sense is a fault in the module."""
    for request in requests:
        problem = _problem(state, request)
        if problem:
            raise ValueError(f"cannot ask an inference service: {problem}")
        number = len(state.work) + 1
        relies_on = rely_on(state, request.relies_on)
        named = (request.about, *request.includes, *(r.belief_id for r in relies_on))
        state.add_work(
            Work(
                id=f"{state.instance_id}/w{number}",
                number=number,
                revision=1,
                request=request,
                requested_by=module_id,
                relies_on=relies_on,
                includes=tuple(dict.fromkeys(filter(None, named))),
                status=WorkStatus.WAITING,
                reason="asked for",
                step=state.steps,
                at=state.time,
            )
        )


def _problem(state: State, request: WorkRequest) -> str:
    if (request.role == "decide") != bool(request.questions):
        return '"decide" needs questions, and other roles take none'
    ids = [question.id for question in request.questions]
    if len(set(ids)) < len(ids):
        return "two questions share an ID"
    for question in request.questions:
        choices = {choice.id for choice in question.choices}
        if len(choices) < max(2, len(question.choices)):
            return f"question {question.id} needs at least two choices with different IDs"
    for id_ in filter(None, (request.about, *request.includes)):
        if id_ not in (state.observations | state.goals | state.thoughts):
            return f"{id_} is not an observation, a goal or a thought"
    return ""


def send_work(state: State, resolved: ResolvedProfile, limit: int) -> tuple[Work, ...]:
    """Drop questions whose premises changed, then send what is allowed and the budget covers.

    New input is read first, then the earliest deadline, then the oldest. The rest stays.
    """
    ready = []
    for work in list(state.current_work()):
        if work.status not in (WorkStatus.WAITING, WorkStatus.BLOCKED):
            continue
        changed = _changed_premise(state, work)
        obstacle = _obstacle(state, resolved, work)
        if changed:
            reason = f"{changed} changed before it was sent"
            _change_work(state, work, WorkStatus.DROPPED, reason)
        elif obstacle:
            if (work.status, work.reason) != (WorkStatus.BLOCKED, obstacle):
                _change_work(state, work, WorkStatus.BLOCKED, obstacle)
        elif _size(work.request) > resolved.services[work.request.role].max_input_characters:
            _change_work(state, work, WorkStatus.FAILED, "too long for the service")
        elif work.status is WorkStatus.BLOCKED:
            ready.append(_change_work(state, work, WorkStatus.WAITING, "no longer blocked"))
        else:
            ready.append(work)
    ready.sort(
        key=lambda work: (
            not work.request.goes_first,
            work.request.deadline or _NEVER,
            work.number,
        )
    )
    return tuple(_change_work(state, work, WorkStatus.SENT, "sent") for work in ready[:limit])


def _obstacle(state: State, resolved: ResolvedProfile, work: Work) -> str:
    """Why this may not be sent, or nothing. The whole request is refused, never trimmed."""
    if not any(module.spec.id == work.requested_by for module in resolved.modules):
        return f"{work.requested_by} is off"
    role = work.request.role
    service = resolved.services.get(role)
    if service is None:
        return f'no "{role}" service is configured'
    if service.location == "cloud":
        if role not in resolved.cloud:
            return f'permission: this instance may not send "{role}" to the cloud'
        private = [id_ for id_ in work.includes if state.stays_local(id_)]
        if private:
            return f"permission: {', '.join(private)} must stay on this machine"
    return ""


def _size(request: WorkRequest) -> int:
    texts = [request.prompt]
    for question in request.questions:
        texts += [question.ask, *(choice.means for choice in question.choices)]
    return sum(map(len, texts))


def take_answer(state: State, answer: Answer) -> AnswerResult:
    """Match an answer to its question. It is kept either way, and used only if still valid."""
    history = state.work.get(answer.work_id)
    if history is None:
        return AnswerResult(answer, False, "this instance never asked that")
    work = history[-1]
    if work.status is not WorkStatus.SENT:
        return AnswerResult(answer, False, f"not waiting for an answer: {work.status}")
    problem = _answer_problem(work, answer)
    if answer.outcome is not AnswerOutcome.OK or problem:
        reason = problem or ": ".join(filter(None, (answer.outcome, answer.detail)))
        _change_work(state, work, WorkStatus.FAILED, reason, answer)
        return AnswerResult(answer, False, reason)
    changed = _changed_premise(state, work)
    if changed:
        reason = f"answered a stale question: {changed} changed meanwhile"
        _change_work(state, work, WorkStatus.STALE, reason, answer)
        return AnswerResult(answer, False, reason)
    _change_work(state, work, WorkStatus.ANSWERED, "answered", answer)
    return AnswerResult(answer, True, "answered")


def _answer_problem(work: Work, answer: Answer) -> str:
    if answer.outcome is not AnswerOutcome.OK:
        return ""
    allowed = {q.id: {choice.id for choice in q.choices} for q in work.request.questions}
    if work.request.role == "embed":
        return "" if answer.numbers else "malformed: there are no numbers"
    if not allowed:
        return "" if answer.text.strip() else "malformed: the answer is empty"
    if sorted(chosen.question for chosen in answer.chosen) != sorted(allowed):
        return "malformed: not every question was answered exactly once"
    for chosen in answer.chosen:
        if chosen.choice not in allowed[chosen.question]:
            return f"malformed: {chosen.choice!r} is not a choice of {chosen.question}"
        if chosen.confidence is not None and not 0 <= chosen.confidence <= 1:
            return "malformed: a confidence must be from 0 to 1"
    return ""


def lose_track_of_work(state: State) -> None:
    """After a restore no answer is coming. Asking again does no harm beyond its cost."""
    for work in list(state.current_work()):
        if work.status is WorkStatus.SENT:
            _change_work(state, work, WorkStatus.FAILED, "restored before an answer came")


def unread(state: State) -> tuple[Unread, ...]:
    """Words nobody has understood yet, and why not."""
    latest = {w.request.about: w for w in state.current_work() if w.request.role != "embed"}
    ids = sorted(state.unread, key=lambda id_: state.observations[id_].number)
    return tuple(
        Unread(
            id_,
            "it was misread and needs a new reading"
            if id_ in state.read_by
            else _why_unread(latest.get(id_)),
        )
        for id_ in ids
    )


def _why_unread(work: Work | None) -> str:
    if work is None:
        return "nobody has read it"
    if work.status is WorkStatus.ANSWERED:
        return f"the answer to {work.id} did not settle what it says"
    return f"{work.id} is {work.status}: {work.reason}"


def _changed_premise(state: State, work: Work) -> str:
    if (
        work.request.goes_first
        and work.request.about in state.observations
        and not state.is_live(work.request.about)
    ):
        return work.request.about
    thought = state.thoughts.get(work.request.about, [None])[-1]
    if thought and thought.status not in LIVE_THOUGHT:
        return thought.id
    changed = next(filter(None, (changed_since(state, r) for r in work.relies_on)), None)
    return changed.id if changed else ""


def grant(state: State, request_id: str, may_offer: bool) -> None:
    request = _find(state, request_id)
    if request.status in _UNANSWERED:
        _change_request(state, request, OpportunityStatus.GRANTED, could_offer=may_offer)


def answer(
    state: State, request_id: str, status: OpportunityStatus, until: datetime | None
) -> OpportunityRequest:
    if status not in (OpportunityStatus.DEFERRED, OpportunityStatus.REFUSED):
        raise ValueError(f"A request can be deferred or refused here, not {status}.")
    if (status is OpportunityStatus.DEFERRED) != (until is not None):
        raise ValueError("Give a time when deferring, and only then.")
    if until is not None and until.tzinfo is None:
        raise ValueError("The time to defer until needs a time zone.")
    request = _find(state, request_id)
    if request.status not in _UNANSWERED:
        return request
    return _change_request(state, request, status, deferred_until=until)


def want(state: State, module_id: str, wants: Iterable[Want]) -> None:
    """Keep what a module would like time for, in place of what it wanted before."""
    wants = tuple(wants)
    for item in wants:
        if item.reason not in SELF_CHOSEN:
            raise ValueError(f"a module cannot ask for time for {item.reason}")
        if item.about and not exists(state, item.about):
            raise ValueError(f"cannot think about {item.about}, which does not exist")
    if wants or module_id in state.wants:
        state.wants[module_id] = wants


def update_requests(state: State, memory: Memory, modules: Collection[str]) -> None:
    """Ask for what is still wanted, and withdraw what no longer is.

    A refused request is not repeated while its subject stays the same.
    """
    wanted = {request.subject: request for request in _wanted(state, memory, modules)}
    settled = set()
    for request in list(state.current_requests()):
        if request.status in _UNANSWERED and request.subject not in wanted:
            _change_request(state, request, OpportunityStatus.WITHDRAWN)
        elif request.status is OpportunityStatus.DEFERRED:
            assert request.deferred_until is not None  # checked by answer
            if request.deferred_until <= state.time:
                _change_request(state, request, OpportunityStatus.OPEN)
        if request.status in (*_UNANSWERED, OpportunityStatus.REFUSED):
            settled.add(request.subject)
    for subject, request in wanted.items():
        if subject not in settled:
            number = len(state.requests) + 1
            state.add_request(replace(request, id=f"{state.instance_id}/r{number}", number=number))


def _wanted(state: State, memory: Memory, modules: Collection[str]) -> Iterable[OpportunityRequest]:
    for goal in state.current_goals():
        if memory.forgets(goal) and not memory.in_mind(state, goal.id):
            continue  # asking for time would give away what was forgotten
        for due in _next_times(state, goal):
            yield _request(
                state,
                OpportunityReason.DUE,
                goal.id,
                f"return to: {goal.request.aim}",
                wanted_from=due,
                wanted_before=goal.request.expires_at,
            )
    for thought in state.current_thoughts():
        for due in next_times(state, thought):
            yield _request(
                state,
                OpportunityReason.DUE,
                thought.id,
                f"return to: {thought.request.says or 'a thought'}",
                wanted_from=due,
            )
        opening = next_opening(state, thought)
        if opening:
            yield _request(
                state,
                OpportunityReason.READY_TO_OFFER,
                thought.id,
                "offer an idea once it no longer interrupts",
                wanted_from=opening,
                wants_to_offer=True,
            )
    for module_id, wants in state.wants.items():
        for item in wants if module_id in modules else ():
            yield replace(
                _request(
                    state,
                    item.reason,
                    item.about,
                    item.hopes_to,
                    wanted_from=item.wanted_from,
                    wanted_before=item.wanted_before,
                    inference=item.inference,
                ),
                effort=item.effort,
                cost_of_waiting=item.cost_of_waiting,
                asked_by=module_id,
            )
    for proposal in state.current_proposals():
        if proposal.status is ProposalStatus.CLAIMED and proposal.expect_by:
            yield _request(
                state,
                OpportunityReason.DUE,
                proposal.id,
                "learn how it ended",
                wanted_from=proposal.expect_by,
            )
        elif proposal.status is ProposalStatus.DRAFTED:
            yield _request(
                state,
                OpportunityReason.READY_TO_OFFER,
                proposal.id,
                f"offer: {proposal.effect.kind}",
                wants_to_offer=True,
            )
    waiting = [work for work in state.current_work() if work.status is WorkStatus.WAITING]
    if waiting:
        yield _request(
            state,
            OpportunityReason.WAITING_WORK,
            waiting[0].id,
            f"send {len(waiting)} waiting question(s)",
            inference=len(waiting),
        )


def _next_times(state: State, goal: Goal) -> Iterable[datetime]:
    for condition in goal.request.return_when:
        if not isinstance(condition, After):
            continue
        if condition.at > state.time and goal.status is GoalStatus.WAITING:
            yield condition.at
        elif condition.every and goal.status in (
            GoalStatus.WAITING,
            GoalStatus.OPEN,
            GoalStatus.MET,
        ):
            passed = max(0, (state.time - condition.at) // condition.every + 1)
            yield condition.at + passed * condition.every


def _request(
    state: State,
    reason: OpportunityReason,
    about: str,
    hopes_to: str,
    wanted_from: datetime | None = None,
    wanted_before: datetime | None = None,
    inference: int = 0,
    wants_to_offer: bool = False,
) -> OpportunityRequest:
    return OpportunityRequest(
        id="",
        number=0,
        revision=1,
        reason=reason,
        about=about,
        hopes_to=hopes_to,
        wanted_from=wanted_from or state.time,
        wanted_before=wanted_before,
        effort=1,
        inference=inference,
        wants_to_offer=wants_to_offer,
        status=OpportunityStatus.OPEN,
        step=state.steps,
    )


def _find(state: State, request_id: str) -> OpportunityRequest:
    history = state.requests.get(request_id)
    if history is None:
        raise ValueError(f"There is no opportunity request {request_id}.")
    return history[-1]


def _change_request(
    state: State, request: OpportunityRequest, status: OpportunityStatus, **more: object
) -> OpportunityRequest:
    revised = replace(
        request, revision=request.revision + 1, status=status, step=state.steps, **more
    )
    state.add_request(revised)
    return revised


def _change_work(
    state: State, work: Work, status: WorkStatus, reason: str, answer: Answer | None = None
) -> Work:
    revised = replace(
        work,
        revision=work.revision + 1,
        status=status,
        reason=reason,
        step=state.steps,
        at=state.time,
        answer=answer,
    )
    state.add_work(revised)
    return revised
