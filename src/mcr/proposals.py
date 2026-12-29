"""Requests to the host, from draft to outcome. Design: docs/core.md, "Proposals".

MCR grants one claim for each proposal. It cannot make a host act only once.
"""

from collections.abc import Collection, Iterable
from dataclasses import replace
from datetime import datetime
from typing import Any

from mcr.beliefs import changed_since, rely_on
from mcr.records import (
    PENDING,
    REVISABLE,
    BeliefStatus,
    CaughtBy,
    ClaimResult,
    Effect,
    Goal,
    GoalStatus,
    Outcome,
    Proposal,
    ProposalStatus,
    Receipt,
    ReceiptOutcome,
    ReceiptResult,
    ThoughtStatus,
    Topic,
)
from mcr.state import State
from mcr.thoughts import why_withheld


def draft(
    state: State,
    goal: Goal,
    effect: Effect,
    topics: Iterable[Topic],
    needs_confirmed: tuple[str, ...],
    reason: str,
    thought_id: str = "",
) -> Proposal:
    """Write down a request together with the beliefs it depends on, as they stand now."""
    number = len(state.proposals) + 1
    proposal = Proposal(
        id=f"{state.instance_id}/p{number}",
        number=number,
        revision=1,
        effect=effect,
        goal_id=goal.id,
        occurrence=goal.occurrence,
        relies_on=rely_on(state, topics),
        needs_confirmed=needs_confirmed,
        status=ProposalStatus.DRAFTED,
        reason=reason,
        step=state.steps,
        proposer=state.instance_id,
        thought_id=thought_id,
    )
    state.add_proposal(proposal)
    return proposal


def recheck(state: State, caught_by: CaughtBy) -> None:
    """Stop or hold every proposal whose grounds have changed, and release those restored."""
    for proposal in list(state.current_proposals()):
        if proposal.status not in REVISABLE:
            continue
        status, reason = _verdict(state, proposal)
        if status is ProposalStatus.OBSOLETE:
            change(state, proposal, status, reason, caught_by=caught_by)
        elif status is ProposalStatus.BLOCKED:
            if (proposal.status, proposal.reason) != (status, reason):
                change(state, proposal, status, reason)
        elif proposal.status is ProposalStatus.BLOCKED:
            change(state, proposal, ProposalStatus.DRAFTED, "no longer blocked")


def offer(state: State) -> tuple[Proposal, ...]:
    """Offer every draft. Called just after recheck, so all drafts are sound."""
    drafts = [p for p in state.current_proposals() if p.status is ProposalStatus.DRAFTED]
    return tuple(change(state, p, ProposalStatus.OFFERED, "checked and offered") for p in drafts)


def claim(
    state: State,
    proposal_id: str,
    executor: str,
    authorized_by: str,
    confirmed: Collection[str],
    expect_by: datetime | None,
) -> ClaimResult:
    """Grant or refuse. Called just after recheck, so an offered proposal is sound."""
    history = state.proposals.get(proposal_id)
    if history is None:
        return ClaimResult(False, f"there is no proposal {proposal_id}", None)
    proposal = history[-1]
    if proposal.status is not ProposalStatus.OFFERED:
        return ClaimResult(False, f"{proposal.status}: {proposal.reason}", proposal)
    missing = [fact for fact in proposal.needs_confirmed if fact not in confirmed]
    problem = None
    if not executor.strip():
        problem = "no executor was named"
    elif not authorized_by.strip():
        problem = "nobody authorized it"
    elif missing:
        problem = f"needs the host to confirm: {', '.join(missing)}"
    if problem:
        return ClaimResult(False, problem, change(state, proposal, ProposalStatus.BLOCKED, problem))
    claimed = change(
        state,
        proposal,
        ProposalStatus.CLAIMED,
        f"claimed by {executor}",
        executor=executor,
        authorized_by=authorized_by,
        expect_by=expect_by,
    )
    return ClaimResult(True, "checked and granted", claimed)


def settle(state: State, receipt: Receipt) -> ReceiptResult:
    """Apply what the host reports. An outcome that is already certain cannot be rewritten."""

    def refuse(reason: str) -> ReceiptResult:
        return ReceiptResult(receipt, ReceiptOutcome.REFUSED, reason)

    history = state.proposals.get(receipt.proposal_id)
    if history is None:
        return refuse("there is no such proposal")
    if not receipt.reported_by.strip():
        return refuse("reported_by is missing")
    proposal = history[-1]
    outcome = ProposalStatus(receipt.outcome.value)
    if proposal.status is outcome:
        return ReceiptResult(receipt, ReceiptOutcome.DUPLICATE)
    if proposal.status in (ProposalStatus.DONE, ProposalStatus.FAILED, ProposalStatus.REJECTED):
        return refuse(f"it already ended as {proposal.status}")
    if not any(revision.status is ProposalStatus.OFFERED for revision in history):
        return refuse("it was never offered")
    if proposal.status is ProposalStatus.UNKNOWN and receipt.outcome is Outcome.REJECTED:
        return refuse("an unknown outcome is settled as done or failed")
    if proposal.status is ProposalStatus.OBSOLETE and receipt.outcome is Outcome.REJECTED:
        return ReceiptResult(receipt, ReceiptOutcome.DUPLICATE, "it was already withdrawn")

    reason = receipt.evidence or f"reported by {receipt.reported_by}"
    if proposal.status in REVISABLE | {ProposalStatus.OBSOLETE} and (
        receipt.outcome is not Outcome.REJECTED
    ):
        # The host acted without a valid claim. The effect is still a fact worth keeping.
        reason += f" (acted on while {proposal.status}, without a claim)"
    change(
        state,
        proposal,
        outcome,
        reason,
        executor=receipt.executor or proposal.executor,
        narrator=receipt.reported_by,
    )
    return ReceiptResult(receipt, ReceiptOutcome.ACCEPTED)


def expire_claims(state: State) -> None:
    """A claim whose receipt is overdue has an unknown outcome."""
    for proposal in list(state.current_proposals()):
        if (
            proposal.status is ProposalStatus.CLAIMED
            and proposal.expect_by
            and proposal.expect_by <= state.time
        ):
            change(state, proposal, ProposalStatus.UNKNOWN, "no receipt arrived in time")


def lose_track_of_claims(state: State) -> None:
    """After a restore nobody can say how claimed work ended."""
    for proposal in list(state.current_proposals()):
        if proposal.status is ProposalStatus.CLAIMED:
            change(state, proposal, ProposalStatus.UNKNOWN, "restored without a receipt")


def without_receipt(state: State) -> list[dict[str, Any]]:
    """Claimed work still missing a certain ending, stated so that silence is visible."""
    return [
        {"proposal": p.id, "executor": p.executor, "status": p.status, "receipt": None}
        for p in state.current_proposals()
        if p.status in PENDING - REVISABLE
    ]


def change(state: State, proposal: Proposal, status: ProposalStatus, reason: str, **more: Any):
    """Add a revision. Only status and circumstances change, never the content."""
    revised = replace(
        proposal,
        revision=proposal.revision + 1,
        status=status,
        reason=reason,
        step=state.steps,
        **more,
    )
    state.add_proposal(revised)
    return revised


def _verdict(state: State, proposal: Proposal) -> tuple[ProposalStatus, str]:
    goal = state.goals[proposal.goal_id][-1]
    if goal.status not in (GoalStatus.OPEN, GoalStatus.WAITING):
        return ProposalStatus.OBSOLETE, f"goal {goal.id} is {goal.status}: {goal.cause}"
    if goal.occurrence != proposal.occurrence:
        return ProposalStatus.OBSOLETE, f"goal {goal.id} has come round again"
    blocked = ""
    if proposal.thought_id:
        thought = state.thoughts[proposal.thought_id][-1]
        if thought.status is not ThoughtStatus.DELIBERATING:
            return ProposalStatus.OBSOLETE, f"{thought.id} is {thought.status}: {thought.why}"
        blocked = why_withheld(state, thought)
    for relied in proposal.relies_on:
        belief = changed_since(state, relied)
        if belief is None:
            continue
        name = f"{relied.topic.subject} {relied.topic.attribute}"
        if belief.status is BeliefStatus.IN_QUESTION:
            blocked = f"{name} is in question"
            continue
        return (
            ProposalStatus.OBSOLETE,
            f"relied on {belief.id} revision {relied.revision}, "
            f"superseded by revision {belief.revision} because of {belief.because}",
        )
    if not blocked:
        blocked = _unread_input(state, goal, proposal)
    return (ProposalStatus.BLOCKED, blocked) if blocked else (ProposalStatus.DRAFTED, "")


def _unread_input(state: State, goal: Goal, proposal: Proposal) -> str:
    """Unread words in the same scope might be the very correction that matters."""
    if not state.unread:
        return ""
    sources = {goal.origin}
    for relied in proposal.relies_on:
        belief = state.belief(relied.topic)
        assert belief is not None
        sources |= {id_ for group in belief.support for id_ in group} | set(belief.against)
    scopes = {state.observations[id_].input.scope for id_ in sources}
    unread = sorted(id_ for id_ in state.unread if state.observations[id_].input.scope in scopes)
    return f"unread input: {', '.join(unread)}" if unread else ""
