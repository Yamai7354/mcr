"""What an individual makes of an episode whose detail has faded. Design: docs/memory.md.

An account mixes what the episode came to with what is usual and what is believed now. The
core says which part came from where, so a module cannot pass off a guess as a memory. Nothing
here touches a belief.
"""

from mcr.beliefs import same_value
from mcr.records import Account, Claim, Part, PartFrom, Reconstruct
from mcr.state import State


def build(state: State, module_id: str, request: Reconstruct) -> None:
    """Add an account, or a new revision if the story has changed since the last one."""
    if request.episode not in state.observations:
        raise ValueError(f"there is no episode {request.episode}")
    if state.observations[request.episode].input.retells:
        raise ValueError(f"{request.episode} is a telling, not the episode itself")
    if not request.parts:
        raise ValueError("an account needs at least one part")
    parts = tuple(_part(state, request.episode, *part) for part in request.parts)
    history = state.accounts.get(request.episode, ())
    if history and history[-1].parts == parts:
        return
    number = history[-1].number if history else len(state.accounts) + 1
    state.add_account(
        Account(
            id=f"{state.instance_id}/a{number}",
            number=number,
            revision=len(history) + 1,
            episode=request.episode,
            parts=parts,
            cue=request.cue,
            formed_by=module_id,
            step=state.steps,
            at=state.time,
            stays_local=any(map(state.stays_local, (request.episode, *(p.source for p in parts)))),
        )
    )


def as_told(state: State, telling: str) -> Account | None:
    """The account as it stood when it was told. Later revisions were not part of it."""
    observation = state.observations[telling]
    account = state.account(observation.input.retells)
    if account is None:
        return None
    told = [a for a in state.accounts[account.episode] if a.step < observation.step]
    return told[-1] if told else None


def _part(state: State, episode: str, claim: Claim, source: str) -> Part:
    if source == episode:
        said = state.observations[episode].input.claims or ()
        return Part(claim, PartFrom.GIST, source, _require(claim, said, source, filled_in=False))
    if source in state.observations:
        account = as_told(state, source)
        if account is None or account.episode != episode:
            raise ValueError(f"{source} did not tell about {episode}")
        told = next((p for p in account.parts if _says(p.claim, claim)), None)
        if told is None:
            raise ValueError(f"{source} does not say that")
        return Part(claim, PartFrom.TELLING, source, told.filled_in)
    pattern = state.pattern_by_id(source)
    if pattern:
        usual = [Claim(*pattern.topic, pattern.value)]
        return Part(claim, PartFrom.USUAL, source, _require(claim, usual, source, filled_in=True))
    belief = state.belief(claim.topic)
    if belief is None or belief.id != source or belief.value is None:
        raise ValueError(f"{source} does not say that")
    present = [Claim(*belief.topic, belief.value)]
    return Part(claim, PartFrom.PRESENT, source, _require(claim, present, source, filled_in=True))


def _require(claim: Claim, said: tuple[Claim, ...] | list[Claim], source: str, *, filled_in: bool):
    if not any(_says(other, claim) for other in said):
        raise ValueError(f"{source} does not say that")
    return filled_in


def _says(first: Claim, second: Claim) -> bool:
    return first.topic == second.topic and same_value(first.value, second.value)
