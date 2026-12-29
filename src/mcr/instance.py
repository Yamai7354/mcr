"""One isolated mind, stepped by its host."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from types import MappingProxyType, TracebackType
from typing import Any, Self

from mcr import (
    accounts,
    agenda,
    beliefs,
    goals,
    intake,
    learning,
    patterns,
    policy,
    proposals,
    recall,
    sensory,
    thoughts,
)
from mcr.contracts import Effort, Module, ModuleSetup, ModuleSpec, Phase, StepContext
from mcr.data import to_data, to_line
from mcr.errors import ModuleStartError, StepError
from mcr.memory import Memory
from mcr.records import (
    Account,
    Answer,
    AnswerResult,
    Attention,
    Belief,
    CaughtBy,
    Change,
    ClaimResult,
    Clock,
    Decision,
    Develop,
    Goal,
    Input,
    IntakeOutcome,
    IntakeResult,
    Leaving,
    Lesson,
    MemoryRequest,
    OpportunityRequest,
    OpportunityStatus,
    Pattern,
    Proposal,
    ProposalStatus,
    Reading,
    Recall,
    Recalled,
    Receipt,
    ReceiptResult,
    Reconstruct,
    Stop,
    TakeUp,
    Thought,
    ThoughtRequest,
    Unread,
    Wake,
    Want,
    Weight,
    Work,
    WorkRequest,
)
from mcr.resolver import ResolvedModule, ResolvedProfile
from mcr.snapshot import Snapshot
from mcr.state import WITHIN_ONE_EXCHANGE, State
from mcr.trace import Trace
from mcr.view import AccessibleView, Audit, Reach

_RECORD_NAMES = {
    Belief: "belief",
    Pattern: "pattern",
    Goal: "goal",
    Proposal: "proposal",
    Work: "work",
    OpportunityRequest: "request",
    Thought: "thought",
    Account: "account",
}


@dataclass(frozen=True)
class ModuleRun:
    phase: Phase
    module_id: str


@dataclass(frozen=True)
class StepReport:
    step: int
    received: tuple[IntakeResult, ...]
    """What became of each input, in the order given."""
    receipts: tuple[ReceiptResult, ...]
    changes: tuple[Change, ...]
    """Every new revision, in the order it was made."""
    wakes: tuple[Wake, ...]
    decision: Decision
    offers: tuple[Proposal, ...]
    """Everything the host may now claim, including earlier offers that still stand."""
    left: tuple[Leaving, ...]
    """What can no longer be brought to mind, and what became of it."""
    recalled: tuple[Recalled, ...]
    """What came to mind, strongest first, and why the rest was left out."""
    attention: tuple[Attention, ...]
    """Which thoughts got attention, what they beat, and every reason for and against."""
    notes: tuple[dict[str, Any], ...]
    """What modules said about their own work."""
    out_of_reach: int
    """Observations the instance can no longer reach. They remain in the audit."""
    answers: tuple[AnswerResult, ...]
    unread: tuple[Unread, ...]
    """Words not understood yet. They hold back actions in the same scope."""
    effort_used: int
    ran: tuple[ModuleRun, ...]
    skipped: tuple[ModuleRun, ...]
    """Modules that did not run because effort ran out."""
    questions: tuple[Work, ...]
    """What the host should send to an inference service now."""
    requests: tuple[OpportunityRequest, ...]
    """When the instance would like to think again, and why."""


class Instance:
    """Builds only the modules that are on. Nothing runs except inside step()."""

    def __init__(self, resolved: ResolvedProfile) -> None:
        self.id = resolved.instance_id
        self._record = resolved.record()
        self._state = State(self.id)
        self._state.record("start", profile=self._record)
        self._resolved = resolved
        self._reach = resolved.reach
        self._memory = Memory(
            resolved.memory,
            resolved.remembers,
            elastic=any(m.spec.id == "memory.elastic" for m in resolved.modules),
        )
        self._develops = resolved.development == "live"
        self._budget = {name: int(limit.value) for name, limit in resolved.budget.items()}
        self._closed = False
        self._modules: dict[str, Module] = {}
        for module in resolved.modules:
            self._start(module, resolved.is_learning(module))
        self._schedule = [
            (phase, module.spec)
            for phase in Phase
            for module in resolved.modules
            if phase in module.spec.phases
        ]

    @property
    def record(self) -> dict[str, Any]:
        """The resolved profile this instance is running."""
        return self._record

    @property
    def budget(self) -> dict[str, int]:
        """The profile's limits for one step."""
        return dict(self._budget)

    @property
    def clock(self) -> Clock:
        return Clock(self._state.now, self._state.last_arrival, self._state.steps)

    @property
    def audit(self) -> Audit:
        """The complete history, for the host and research. Modules never receive it."""
        return Audit(self._state)

    @property
    def trace(self) -> Trace:
        """What happened and why, for the host and research. Modules never receive it."""
        return Trace(self._state.trace)

    def step(
        self,
        now: datetime,
        inputs: Iterable[Input] = (),
        *,
        receipts: Iterable[Receipt] = (),
        answers: Iterable[Answer] = (),
        may_offer: bool = False,
        grants: str | None = None,
        effort: int | None = None,
        inference_calls: int | None = None,
    ) -> StepReport:
        """Give the instance one opportunity to take things in, think and decide.

        Without may_offer it can think and draft, and nothing new is offered. grants names the
        opportunity request this answers. The two budgets can lower the profile's limits for this
        step, never raise them.

        Everything the step does is committed together at the end. If it raises, nothing was
        committed and the host still has the inputs.
        """
        inputs, receipts, answers = tuple(inputs), tuple(receipts), tuple(answers)
        state = self._begin(now)
        state.steps += 1
        spending = Effort(self._limit("effort", effort))
        inference_limit = self._limit("inference_calls", inference_calls)
        if grants is not None:
            agenda.grant(state, grants, may_offer)
        settled = tuple(proposals.settle(state, receipt) for receipt in receipts)
        received = self._take_in(state, inputs, CaughtBy.PROPAGATION)
        # News comes before answers, so an answer to an outdated question is recognized.
        answered = tuple(agenda.take_answer(state, answer) for answer in answers)

        perceive = [entry for entry in self._schedule if entry[0] is Phase.PERCEIVE]
        perceive.sort(key=lambda entry: entry[1].id != "resources.elastic")
        recalling = [entry for entry in self._schedule if entry[0] is Phase.RECALL]
        weighing = [entry for entry in self._schedule if entry[0] is Phase.APPRAISE]
        thinking = [e for e in self._schedule if Phase.APPRAISE < e[0] < Phase.MAINTAIN]
        after = [entry for entry in self._schedule if entry[0] is Phase.MAINTAIN]
        readings: list[IntakeResult] = []
        shared: dict[str, Any] = {}
        notes: list[dict[str, Any]] = []
        ran = self._run(state, perceive, spending, readings, shared, notes)
        attention_out = shared.get("attention")
        if not isinstance(attention_out, dict) and self._sensory_mode():
            notes.append(
                {
                    "what": "pending",
                    "because": "attention did not run",
                    "observations": list(sensory.pending_ids(state)),
                }
            )
        if self._sensory_mode():
            notes.extend(sensory.bound_buffer(state, self._memory.settings.sensory))
        ran += self._run(state, recalling, spending, readings, shared, notes)
        recall.select(state, self._memory)
        thoughts.associate(state)
        ran += self._run(state, weighing, spending, readings, shared, notes)
        working_places = self._memory.settings.working
        if shared.get("sleep", {}).get("asleep"):
            working_places = int(working_places * shared["sleep"]["working_fraction"])
        attention = thoughts.attend(state, self._memory, spending, places_limit=working_places)
        ran += self._run(state, thinking, spending, readings, shared, notes)
        decision = policy.decide(state, self._memory)
        if may_offer:
            proposals.recheck(state, CaughtBy.FINAL_CHECK)
            proposals.offer(state)
        if "resources.elastic" in self._modules and "allocation" in shared:
            total, base, repaid = shared["allocation"]
            spending.limit = total
            borrowed = max(0, base - spending.left)
            name = "resources.elastic"
            ledger = json.loads(state.module_state.get(name, "{}"))
            backlog = ledger.get("backlog", 0) + borrowed - repaid
            state.module_state[name] = to_line({"backlog": backlog})
            state.module_state_versions[name] = next(
                m.spec.state_version for m in self._resolved.modules if m.spec.id == name
            )
            notes.append(
                dict(
                    module=name,
                    borrowed=borrowed,
                    repaid=repaid,
                    backlog=backlog,
                    maintenance_available=spending.left,
                )
            )
        # Pressure reserves real effort for maintenance. The elastic allocator
        # already restores the original limit when it ran; do not add twice.
        if "pressure" in shared and "allocation" not in shared:
            spending.limit += int(shared["pressure"]["computational"]["reserved"])
        if "sleep" in shared and "allocation" not in shared:
            spending.limit += int(shared["sleep"]["reserved"])
        # The delayed capability bus is committed only at the exchange boundary. It
        # exposes no previous output from a disabled provider or a skipped step.
        ran += self._run(state, after, spending, readings, shared, notes)
        state.feedback = {
            f"{provider}|{name}": to_line(shared[name])
            for module in self._resolved.modules
            for name in module.spec.uses_previous
            if (provider := module.capabilities.get(name)) and name in shared
        }
        if shared.get("sleep", {}).get("asleep"):
            # Queued work remains queued; no fresh model calls while resting.
            notes.append({"what": "sleep inference withheld", "requested_limit": inference_limit})
        send_limit = 0 if shared.get("sleep", {}).get("asleep") else inference_limit
        questions = agenda.send_work(state, self._resolved, send_limit)
        agenda.update_requests(state, self._memory, self._modules)

        self._memory.notice(state)
        out_of_reach = Reach(state, self._reach, self._memory).out_of_reach
        completed = set(ran)
        skipped = tuple(
            run
            for phase, spec in self._schedule
            if (run := ModuleRun(phase, spec.id)) not in completed
        )
        self._commit(
            state,
            "step",
            step=state.steps,
            may_offer=may_offer,
            grants=grants,
            budget={
                "effort": [spending.used, spending.limit],
                "inference_calls": [len(questions), inference_limit],
            },
            received=received,
            receipts=settled,
            answers=answered,
            readings=readings,
            decision=decision,
            recalled=state.recalled,
            attention=attention,
            notes=notes,
            out_of_reach=out_of_reach,
            modules=[{"id": run.module_id, "phase": run.phase.name.lower()} for run in ran],
            module_state={
                module_id: hashlib.sha256(line.encode()).hexdigest()
                for module_id, line in state.module_state.items()
            },
            skipped=[{"id": run.module_id, "phase": run.phase.name.lower()} for run in skipped],
        )
        return StepReport(
            step=state.steps,
            received=received,
            receipts=settled,
            changes=tuple(state.changes),
            wakes=tuple(state.wakes),
            decision=decision,
            offers=tuple(
                p for p in state.current_proposals() if p.status is ProposalStatus.OFFERED
            ),
            left=tuple(state.left),
            recalled=tuple(state.recalled),
            attention=attention,
            notes=tuple(notes),
            out_of_reach=out_of_reach,
            answers=answered,
            unread=agenda.unread(state),
            effort_used=spending.used,
            ran=ran,
            skipped=skipped,
            questions=questions,
            requests=tuple(
                r for r in state.current_requests() if r.status is OpportunityStatus.OPEN
            ),
        )

    def claim(
        self,
        now: datetime,
        proposal_id: str,
        *,
        executor: str,
        authorized_by: str,
        inputs: Iterable[Input] = (),
        confirmed: Iterable[str] = (),
        expect_by: datetime | None = None,
    ) -> ClaimResult:
        """Ask to carry out an offer, immediately before doing so.

        Pass anything learned since the last step as inputs, and it is taken into account.
        Act only if the result is granted. No module runs and no decision is made.
        """
        inputs, confirmed = tuple(inputs), tuple(confirmed)
        state = self._begin(now)
        received = self._take_in(state, inputs, CaughtBy.FINAL_CHECK)
        result = proposals.claim(state, proposal_id, executor, authorized_by, confirmed, expect_by)
        self._commit(
            state,
            "claim",
            proposal=proposal_id,
            executor=executor,
            authorized_by=authorized_by,
            confirmed=confirmed,
            expect_by=expect_by,
            received=received,
            granted=result.granted,
            reason=result.reason,
        )
        return result

    def answer_request(
        self,
        now: datetime,
        request_id: str,
        status: OpportunityStatus,
        until: datetime | None = None,
    ) -> OpportunityRequest:
        """Defer or refuse a request to think. To grant one, name it in step()."""
        state = self._begin(now)
        result = agenda.answer(state, request_id, status, until)
        self._commit(state, "answer", request=request_id, status=status, until=until)
        return result

    def _begin(self, now: datetime) -> State:
        if self._closed:
            raise RuntimeError(f'Instance "{self.id}" is closed.')
        state = self._state.copy()
        previous = state.now
        state.begin_exchange(now)
        if previous is None:
            state.learning_time = now
        elif self._develops:
            state.learning_time = (state.learning_time or previous) + (now - previous)
        else:
            state.learning_time = state.learning_time or previous
        self._memory.pass_time(state)
        return state

    def _take_in(
        self, state: State, inputs: tuple[Input, ...], caught_by: CaughtBy
    ) -> tuple[IntakeResult, ...]:
        """Learn first, then wake. A cancelled reminder must not fire."""
        received = tuple(intake.receive(state, item) for item in inputs)
        new = [
            result.observation_id
            for result in received
            if result.outcome is IntakeOutcome.ACCEPTED and result.observation_id
        ]
        sensory_mode = self._sensory_mode()
        committed_now = []
        for observation_id in new:
            observation = state.observations[observation_id]
            intake.review_unread(state, observation_id)
            if sensory.mark_arrival(state, observation, sensory_mode):
                self._commit_observation(state, observation_id)
                intake.review_unread(state, observation_id)
                committed_now.append(observation_id)
        if any(state.observations[id_].input.undoes for id_ in committed_now):
            learning.review(state, self._resolved.on_correction, self._develops)
        goals.review(state)
        proposals.expire_claims(state)
        self._memory.notice(state)
        goals.wake(state, committed_now, self._memory)
        thoughts.review(state)
        thoughts.wake(state, committed_now, self._memory)
        proposals.recheck(state, caught_by)
        self._memory.notice(state)
        self._deliver_reminders(state, caught_by)
        return received

    def _sensory_mode(self) -> bool:
        return self._resolved.perception == "sensory" and "perception.attention" in self._modules

    def _settle_attention(
        self, state: State, attention_out: dict[str, Any], notes: list[dict[str, Any]]
    ) -> None:
        marks = dict(attention_out.get("marks") or {})
        reattended = tuple(attention_out.get("reattended") or ())
        self._memory.apply_attention(state, marks, reattended)
        if self._sensory_mode():
            sensory.apply_marks(state, marks, reattended)
            for observation_id in self._commit_attended(state):
                self._memory.admit(state, observation_id, "attended")
            notes.extend(sensory.bound_buffer(state, self._memory.settings.sensory))

    def _commit_observation(self, state: State, observation_id: str) -> None:
        if observation_id in state.committed:
            return
        beliefs.apply(state, observation_id)
        goals.apply(state, observation_id)
        observation = state.observations[observation_id]
        for thought in observation.input.thoughts:
            about = (observation_id, *thought.about)
            thoughts.form(state, self.id, replace(thought, about=about))
        patterns.review(state, observation)
        state.committed.add(observation_id)
        if state.sensory.get(observation_id) != sensory.DISPLACED:
            state.sensory[observation_id] = sensory.COMMITTED

    def _commit_attended(self, state: State) -> list[str]:
        committed = []
        for observation_id, status in list(state.sensory.items()):
            if status == sensory.ATTENDED and observation_id not in state.committed:
                self._commit_observation(state, observation_id)
                intake.review_unread(state, observation_id)
                committed.append(observation_id)
        if committed:
            if any(state.observations[id_].input.undoes for id_ in committed):
                learning.review(state, self._resolved.on_correction, self._develops)
            goals.review(state)
            self._memory.notice(state)
            goals.wake(state, committed, self._memory)
            thoughts.review(state)
            thoughts.wake(state, committed, self._memory)
        return committed

    def _deliver_reminders(self, state: State, caught_by: CaughtBy) -> None:
        """Tell the individual what it had meant to do, as something from outside itself."""
        due, state.due_reminders = state.due_reminders, []
        reminders = []
        for wake in due:
            goal = state.goals[wake.goal_id][-1]
            origin = state.observations[goal.origin].input
            reminders.append(
                Input(
                    actor=self.id,
                    source="reminder",
                    source_id=wake.trigger,
                    scope=origin.scope,
                    captured_at=state.time,
                    content=f"You had meant to: {goal.request.aim}",
                    claims=(),
                    stays_local=origin.stays_local,
                )
            )
        if reminders:
            state.reminders += self._take_in(state, tuple(reminders), caught_by)

    def snapshot(self, *, compact: bool = False) -> Snapshot:
        """Everything needed to carry on later from exactly here."""
        return Snapshot.take(self._state, self._record, compact=compact)

    @classmethod
    def restore(cls, resolved: ResolvedProfile, snapshot: Snapshot) -> Self:
        """Carry on from a snapshot, possibly under a different profile.

        Work that was claimed and has no receipt becomes unknown, because the host may or may not
        have finished it in the meantime.
        """
        instance = cls._resume(resolved, snapshot)
        instance._note_restore()
        return instance

    @classmethod
    def _resume(cls, resolved: ResolvedProfile, snapshot: Snapshot) -> Self:
        state = snapshot.open(resolved)
        instance = cls(resolved)
        instance._state = state
        return instance

    def _note_restore(self) -> None:
        state = self._state.copy()
        for name in WITHIN_ONE_EXCHANGE:
            setattr(state, name, [])
        proposals.lose_track_of_claims(state)
        agenda.lose_track_of_work(state)
        self._commit(state, "restore", profile=self._record)

    def _limit(self, name: str, requested: int | None) -> int:
        limit = self._budget[name]
        if requested is None:
            return limit
        if requested < 0:
            raise ValueError(f"{name} cannot be negative.")
        return min(limit, requested)

    def _run(
        self,
        state: State,
        schedule: list[tuple[Phase, ModuleSpec]],
        effort: Effort,
        received: list[IntakeResult],
        capabilities: dict[str, Any],
        notes: list[dict[str, Any]],
    ) -> tuple[ModuleRun, ...]:
        """Run modules in order until effort runs out. Each run costs at least one operation."""
        ran = []
        reach = Reach(state, self._reach, self._memory) if schedule else None
        for phase, spec in schedule:
            assert reach is not None
            if not effort.spend(1):
                break
            view = AccessibleView(reach, spec.id, spec.reads)
            questions: list[WorkRequest] = []
            readings: list[Reading] = []
            remember: list[MemoryRequest] = []
            lessons: list[Lesson] = []
            suggested: list[Recall] = []
            provided: dict[str, Any] = {}
            noted: list[dict[str, Any]] = []
            thought: list[ThoughtRequest | Develop | TakeUp | Stop] = []
            weights: list[Weight] = []
            wants: list[Want] = []
            accounts_wanted: list[Reconstruct] = []
            wanted = spec.requires | spec.uses
            resolved_module = next(m for m in self._resolved.modules if m.spec.id == spec.id)
            previous = {
                name: json.loads(state.feedback[key])
                for name in spec.uses_previous
                if (provider := resolved_module.capabilities.get(name))
                and (key := f"{provider}|{name}") in state.feedback
            }
            asked = tuple(w for w in state.current_work() if w.requested_by == spec.id)
            memory = json.loads(state.module_state.get(spec.id, "{}"))
            context = StepContext(
                self.id,
                state.steps,
                phase,
                state.time,
                view,
                effort,
                memory,
                questions,
                asked,
                readings,
                remember,
                MappingProxyType(learning.learned_by(state, spec.id, spec.develops)),
                lessons,
                suggested,
                MappingProxyType(previous | {k: v for k, v in capabilities.items() if k in wanted}),
                provided,
                noted,
                thought,
                accounts_wanted,
                weights,
                wants,
            )
            try:
                self._modules[spec.id].run(context)
                if memory or spec.id in state.module_state:
                    state.module_state[spec.id] = to_line(memory)
                    state.module_state_versions[spec.id] = spec.state_version
                undeclared = {question.role for question in questions} - spec.services
                if undeclared:
                    raise ValueError(f"did not declare the service {', '.join(sorted(undeclared))}")
                agenda.queue_work(state, spec.id, questions)
                if readings:
                    received += self._read(state, spec.id, readings)
                if remember and not spec.remembers:
                    raise ValueError("did not declare that it changes memory")
                for request in remember:
                    self._memory.handle(state, request)
                for lesson in lessons if self._develops else ():
                    learning.learn(state, spec.id, spec.develops, lesson)
                if provided.keys() - spec.provides:
                    raise ValueError(f"did not declare that it provides {', '.join(provided)}")
                capabilities |= provided
                notes += [{"module": spec.id, **note} for note in noted]
                if phase is Phase.PERCEIVE and "attention" in provided:
                    self._settle_attention(state, provided["attention"], notes)
                    reach = Reach(state, self._reach, self._memory)
                if "exceptions" in provided:
                    state.exceptions = {
                        item["id"]: item for item in provided["exceptions"] if "id" in item
                    }
                for item in thought:
                    if isinstance(item, Stop):
                        thoughts.stop(state, item)
                    elif isinstance(item, TakeUp):
                        thoughts.take_up(state, item)
                    elif isinstance(item, Develop):
                        thoughts.develop(state, item)
                    else:
                        thoughts.form(state, spec.id, item)
                if weights and phase is not Phase.APPRAISE:
                    raise ValueError("only the appraise phase can weigh thoughts")
                for weight in weights:
                    thoughts.weigh(state, weight)
                if phase is Phase.MAINTAIN:
                    agenda.want(state, spec.id, wants)
                elif wants:
                    raise ValueError("only the maintain phase can ask for time")
                if suggested and phase is not Phase.RECALL:
                    raise ValueError("only the recall phase can bring records to mind")
                for item in suggested:
                    allowed = reach.can_recall(item.record_id)
                    if spec.id == "memory.elastic" and item.route == "elastic-dormant":
                        allowed = reach.can_rehydrate(item.record_id, item.cue)
                    recall.check(item, allowed)
                if accounts_wanted and phase is not Phase.RECALL:
                    raise ValueError("only the recall phase can piece an episode together")
                for item in accounts_wanted:
                    accounts.build(state, spec.id, item)
                state.suggested += suggested
                reach.suggested = tuple(state.suggested)
                if readings or remember or thought or accounts_wanted:
                    reach = Reach(state, self._reach, self._memory)
            except Exception as error:
                raise StepError(self.id, state.steps, spec.id) from error
            ran.append(ModuleRun(phase, spec.id))
        return tuple(ran)

    def _read(
        self, state: State, module_id: str, readings: list[Reading]
    ) -> tuple[IntakeResult, ...]:
        """Turn a module's readings into observations that rest on the original words."""
        inputs = []
        for reading in readings:
            if reading.observation_id not in state.unread:
                raise ValueError(f"{reading.observation_id} is not unread")
            words = state.observations[reading.observation_id].input
            count = len(state.read_by.get(reading.observation_id, ())) + 1
            inputs.append(
                Input(
                    actor=self.id,
                    source=module_id,
                    source_id=f"{reading.observation_id}#{count}",
                    scope=words.scope,
                    captured_at=state.time,
                    claims=reading.claims,
                    interprets=(words.ref,),
                    stays_local=words.stays_local,
                )
            )
        results = self._take_in(state, tuple(inputs), CaughtBy.PROPAGATION)
        for result in results:
            if result.outcome is not IntakeOutcome.ACCEPTED:
                raise ValueError(f"gave an impossible reading: {', '.join(result.reasons)}")
        return results

    def _commit(self, state: State, kind: str, **contents: Any) -> None:
        state.record(
            kind,
            clock={
                "world": state.now,
                "previous": self._state.now,
                "last_arrival": state.last_arrival,
                "steps": state.steps,
            },
            changes=[
                {"record": _RECORD_NAMES[type(change)], **to_data(change)}
                for change in state.changes
            ],
            wakes=state.wakes,
            reminders=state.reminders,
            memory={
                "placed": state.placed,
                "left": state.left,
                "lessons": state.lessons,
                "backlog": len(state.backlog),
            },
            without_receipt=proposals.without_receipt(state),
            **contents,
        )
        self._state = state

    def close(self) -> None:
        """Close every module, dependents first. Closing twice is harmless."""
        if self._closed:
            return
        self._closed = True
        errors = self._close_modules()
        if errors:
            raise ExceptionGroup(f'Instance "{self.id}": modules failed to close', errors)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _start(self, module: ResolvedModule, learning: bool) -> None:
        settings = {name: setting.value for name, setting in module.settings.items()}
        try:
            self._modules[module.spec.id] = module.spec.build(
                ModuleSetup(
                    self.id,
                    MappingProxyType(settings),
                    learning,
                    frozenset(item.spec.id for item in self._resolved.modules),
                )
            )
        except Exception as error:
            start_error = ModuleStartError(self.id, module.spec.id)
            for close_error in self._close_modules():
                start_error.add_note(f"While closing the others: {close_error!r}")
            raise start_error from error

    def _close_modules(self) -> list[Exception]:
        errors: list[Exception] = []
        for module in reversed(self._modules.values()):
            try:
                module.close()
            except Exception as error:
                errors.append(error)
        return errors
