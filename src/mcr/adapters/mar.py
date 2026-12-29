"""Host-side MAR handoff. Only the host supplies a runner."""

from dataclasses import asdict

from mcr.records import Outcome, Receipt


def receipt(proposal_id, result, *, atomic=False):
    status = getattr(result, "status", None)
    outcome = Outcome.UNKNOWN
    if status == "succeeded":
        outcome = Outcome.DONE
    elif (
        status in ("failed", "cancelled") and atomic and getattr(result, "committed", None) is False
    ):
        outcome = Outcome.FAILED
    return Receipt(proposal_id, outcome, "mar", "mar", str(getattr(result, "run_id", "")))


def dispatch(instance, now, proposal_id, *, agent_id, authorized_by, submit, **checks):
    """submit accepts RunRequest keyword arguments. Never retry a possibly committed run."""
    if not callable(submit) or not agent_id.strip():
        raise ValueError("MAR needs a runner and an agent")
    claim = instance.claim(now, proposal_id, executor="mar", authorized_by=authorized_by, **checks)
    if not claim.granted:
        return claim, None
    try:
        result = submit(
            agent_id=agent_id,
            input=asdict(claim.proposal.effect),
            metadata={"proposal_id": proposal_id, "instance": instance.id},
        )
    except Exception as error:
        return claim, Receipt(proposal_id, Outcome.UNKNOWN, "mar", "mar", type(error).__name__)
    return claim, receipt(proposal_id, result)
