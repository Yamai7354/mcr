"""Sensory intake versus epistemic commitment. Design: docs/phase-4-contracts.md C1.

Legacy perception commits on arrival. Sensory mode keeps ordinary input pending until
attention selects it. Trusted evidence, correction and control use a protected path.
"""

from mcr.records import Input, Observation
from mcr.state import State

PENDING = "pending"
ATTENDED = "attended"
UNATTENDED = "unattended"
DISPLACED = "displaced"
COMMITTED = "committed"


def protected(item: Input) -> bool:
    """Trusted host evidence, correction or control. Not inferred from a high score."""
    if item.channel in {"evidence", "control"}:
        return True
    return bool(
        item.corrects
        or item.never_happened
        or item.interprets
        or item.goals
        or item.withdraws
    )


def sensory_input(item: Input) -> bool:
    return not protected(item)


def mark_arrival(state: State, observation: Observation, sensory_mode: bool) -> bool:
    """Record the arrival. Return True when commitment may happen immediately."""
    if not sensory_mode or protected(observation.input):
        state.sensory[observation.id] = COMMITTED
        return True
    state.sensory[observation.id] = PENDING
    return False


def ready_to_commit(state: State, observation_id: str) -> bool:
    status = state.sensory.get(observation_id, COMMITTED)
    return status in {ATTENDED, COMMITTED} and observation_id not in state.committed


def apply_marks(
    state: State, marks: dict[str, str], reattended: tuple[str, ...] | list[str]
) -> None:
    for observation_id, mark in marks.items():
        if observation_id not in state.sensory:
            continue
        if state.sensory[observation_id] == DISPLACED:
            continue
        if mark == ATTENDED:
            state.sensory[observation_id] = ATTENDED
        elif mark == UNATTENDED and state.sensory[observation_id] == PENDING:
            state.sensory[observation_id] = UNATTENDED
        elif mark == PENDING:
            state.sensory[observation_id] = PENDING
    for observation_id in reattended:
        if state.sensory.get(observation_id) in {UNATTENDED, PENDING, DISPLACED, ATTENDED}:
            state.sensory[observation_id] = ATTENDED


def bound_buffer(state: State, capacity: int) -> list[dict[str, str]]:
    """Displace oldest pending or unattended impressions when the buffer is full."""
    held = [
        observation_id
        for observation_id, status in state.sensory.items()
        if status in {PENDING, UNATTENDED}
    ]
    held.sort(key=lambda observation_id: state.observations[observation_id].number)
    displaced = []
    overflow = max(0, len(held) - max(1, capacity))
    for observation_id in held[:overflow]:
        state.sensory[observation_id] = DISPLACED
        displaced.append(
            {
                "observation": observation_id,
                "what": "displaced",
                "because": "the sensory buffer was full",
            }
        )
    return displaced


def pending_ids(state: State) -> tuple[str, ...]:
    return tuple(
        observation_id
        for observation_id, status in state.sensory.items()
        if status == PENDING
    )
