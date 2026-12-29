"""What an individual can bring to mind, and how things leave it. Design: docs/memory.md.

Three layers forget separately. The audit history never does. Commitments do only where the
profile permits it. This file is about the third: what the individual itself can reach. It
holds references to records, never copies, and with no memory module on it does nothing.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from math import log2
from typing import Literal

from mcr import patterns
from mcr.passive import fade
from mcr.records import (
    ACTIVE_GOAL,
    After,
    Belief,
    Claim,
    Disposition,
    Goal,
    Hold,
    Holding,
    Leaving,
    LetGo,
    MemoryRequest,
    Observation,
    Pattern,
    Space,
)
from mcr.state import State

Layout = Literal["pool", "regions", "spaces"]
Commitments = Literal["kept", "reminded", "forgettable"]

_WORKING_HALF_LIFE = timedelta(minutes=20)
_GONE = 0.05
"""Below this share of its first strength, something can no longer be brought to mind."""
_DETAIL_FADES = 4
"""Exact wording fades this many times faster than the gist."""
_DETAIL_GONE = 0.25


@dataclass(frozen=True)
class MemorySettings:
    layout: Layout = "regions"
    commitments: Commitments = "kept"
    sensory: int = 5
    """How many of the latest observations are always in reach."""
    working: int = 7
    staged: int = 12
    settled: int = 500
    context: int = 12
    """How many recalled records one decision may see. Applies with memory modules off too."""
    half_life_days: int = 30
    """How long settled memory takes to lose half its strength. Staging takes half as long."""


class Memory:
    """The rules for one instance. All of its data is in the state."""

    def __init__(self, settings: MemorySettings, is_on: bool, *, elastic: bool = False) -> None:
        self.settings = settings
        self.is_on = is_on
        self.elastic = elastic
        settled = timedelta(days=settings.half_life_days)
        self._half_lives = {
            Space.WORKING: _WORKING_HALF_LIFE,
            Space.STAGED: settled / 2,
            Space.SETTLED: settled,
        }

    # Looking

    def in_mind(self, state: State, record_id: str) -> bool:
        return not self.is_on or any(self._held(state, record_id))

    def forgets(self, goal: Goal) -> bool:
        """Whether losing this commitment is allowed to have consequences."""
        return self.settings.commitments == "forgettable" and not goal.request.must_keep

    def accessible(self, state: State) -> frozenset[str]:
        recent = list(state.observations)[-self.settings.sensory :] if self.settings.sensory else []
        return frozenset({h.record_id for h in state.holdings.values()} | set(recent))

    def strength(self, state: State, record_id: str) -> float:
        """From 1 when last used, down to nothing. It says how easily, never how true."""
        held = self._held(state, record_id)
        return max((self._strength(holding, state.time) for holding in held), default=0.0)

    def recalls_wording(self, state: State, observation: Observation) -> bool:
        elapsed = state.time - observation.arrived_at
        return fade(1.0, elapsed, self._half_lives[Space.SETTLED] / _DETAIL_FADES) >= _DETAIL_GONE

    def capacity(self, space: Space) -> int:
        return getattr(self.settings, space.value)

    def _held(self, state: State, record_id: str) -> list[Holding]:
        keys = [record_id] if self._shares else [f"{space}:{record_id}" for space in Space]
        return [state.holdings[key] for key in keys if key in state.holdings]

    @property
    def _shares(self) -> bool:
        """Whether a record has one place, or may be in several spaces at once."""
        return self.settings.layout != "spaces"

    def _key(self, space: Space, record_id: str) -> str:
        return record_id if self._shares else f"{space}:{record_id}"

    def _strength(self, holding: Holding, now: datetime) -> float:
        return fade(1.0, now - holding.touched, self._half_lives[holding.space])

    # Time passing

    def pass_time(self, state: State) -> None:
        """Let go of what faded since the last exchange, each at the moment it happened."""
        while self.is_on and state.holdings:
            gone_at, holding = min(
                ((self._gone_at(h), h) for h in state.holdings.values()),
                key=lambda pair: (pair[0], pair[1].record_id),
            )
            if gone_at > state.time:
                return
            self._lose(state, holding, "faded", gone_at)

    def _gone_at(self, holding: Holding) -> datetime:
        return holding.touched + self._half_lives[holding.space] * log2(1 / _GONE)

    # Taking in

    def apply_attention(
        self, state: State, marks: dict[str, str], reattended: tuple[str, ...] | list[str]
    ) -> None:
        """Keep unattended observations out of settled memory. The audit still holds them.

        A later cue can re-attend an earlier impression and admit it then. Staging still
        keeps a contradiction, because an exception must survive even if it was unattended.
        """
        state.attended.update(marks)
        if not self.is_on:
            for observation_id in reattended:
                state.attended[observation_id] = "attended"
            return
        staged = {h.record_id for h in state.holdings.values() if h.space is Space.STAGED}
        for observation_id, mark in marks.items():
            if mark != "unattended" or observation_id in staged:
                continue
            if self._held(state, observation_id):
                for space in Space:
                    state.holdings.pop(self._key(space, observation_id), None)
        for observation_id in reattended:
            state.attended[observation_id] = "attended"
            observation = state.observations.get(observation_id)
            if observation is None:
                continue
            self._put(state, observation_id, Space.SETTLED, "re-attended", observation.arrived_at)
        self._make_room(state)

    def admit(self, state: State, observation_id: str, why: str) -> None:
        """Hold one observation after it has been processed. Not used for pending sensory input."""
        if not self.is_on:
            return
        observation = state.observations.get(observation_id)
        if observation is None:
            return
        self._put(state, observation_id, Space.SETTLED, why, observation.arrived_at)
        self._make_room(state)

    def notice(self, state: State) -> None:
        """Hold whatever is new or was just revised."""
        if not self.is_on:
            return
        for observation in list(state.observations.values())[state.admitted :]:
            status = state.sensory.get(observation.id)
            if status in {"pending", "unattended", "displaced"}:
                continue
            if state.attended.get(observation.id) == "unattended":
                continue
            self._put(state, observation.id, Space.SETTLED, "it happened", observation.arrived_at)
        state.admitted = len(state.observations)
        for change in state.changes:
            if isinstance(change, Belief | Goal | Pattern):
                self.refresh(state, change.id)
        for record_id in [h.record_id for h in state.holdings.values()]:
            if state.never_happened(record_id):
                self._leave(
                    state, record_id, Disposition.RELEASED, "it never happened to this individual"
                )
        self._make_room(state)

    def refresh(self, state: State, record_id: str) -> None:
        """Being used makes something easy to reach again. It is not evidence."""
        if not self.is_on:
            return
        held = self._held(state, record_id)
        for holding in held:
            key = self._key(holding.space, record_id)
            state.holdings[key] = replace(holding, touched=state.time)
        if not held:
            self._put(state, record_id, Space.SETTLED, "came up again", state.time)

    def _put(self, state: State, record_id: str, space: Space, why: str, at: datetime) -> None:
        key = self._key(space, record_id)
        old = state.holdings.get(key)
        if old is None or old.space is not space:
            state.holdings[key] = Holding(record_id, space, at, at, why)
            state.placed.append(state.holdings[key])
        else:
            state.holdings[key] = replace(old, touched=at, why=why)
        state.backlog.pop(record_id, None)

    # Letting go

    def _lose(self, state: State, holding: Holding, reason: str, at: datetime) -> None:
        """Lose one place. Working and staged items fall back to settled memory if they can."""
        crowded_out_of_everything = self.settings.layout == "pool" and reason != "faded"
        del state.holdings[self._key(holding.space, holding.record_id)]
        if self._shares and holding.space is not Space.SETTLED and not crowded_out_of_everything:
            self._put(state, holding.record_id, Space.SETTLED, f"was {holding.space}", at)
        elif not self._held(state, holding.record_id):
            self._leave(state, holding.record_id, *self._unjudged(state, holding, reason), at=at)

    def _unjudged(
        self, state: State, holding: Holding, reason: str
    ) -> tuple[Disposition, str, str]:
        history = state.goals.get(holding.record_id)
        if history is None:
            return Disposition.DEFERRED, reason, ""
        goal = history[-1]
        if not is_commitment(goal):
            return Disposition.RELEASED, f"{reason}, and it is {goal.status}", ""
        if self.forgets(goal):
            return Disposition.RELEASED, f"{reason}, and it may be forgotten", ""
        return Disposition.CARRIED, reason, "commitments"

    def _leave(
        self,
        state: State,
        record_id: str,
        disposition: Disposition,
        reason: str,
        carrier: str = "",
        at: datetime | None = None,
    ) -> None:
        for space in Space:
            state.holdings.pop(self._key(space, record_id), None)
        leaving = Leaving(
            record_id=record_id,
            disposition=disposition,
            reason=reason,
            carrier=carrier,
            loses=_loses(state, record_id, carrier),
            at=at or state.time,
            step=state.steps,
        )
        state.leavings.append(leaving)
        state.left.append(leaving)
        if disposition is Disposition.DEFERRED:
            state.backlog[record_id] = leaving
        else:
            state.backlog.pop(record_id, None)

    def _make_room(self, state: State) -> None:
        """Where there are too many, what a pattern already covers goes first, then the weakest.

        Otherwise a pattern could be pushed out by the very episodes it stands for.
        """
        limits = {(space,): self.capacity(space) for space in Space}
        if self.settings.layout == "pool":
            limits = {tuple(Space): sum(limits.values())}
        for spaces, limit in limits.items():
            inside = [h for h in state.holdings.values() if h.space in spaces and _counts(h, state)]
            if len(inside) <= limit:
                continue
            covered = {
                id_
                for pattern in state.current_patterns()
                if pattern.status == "held" and self.in_mind(state, pattern.id)
                for id_ in pattern.support
            }
            inside.sort(
                key=lambda h: (
                    h.record_id not in covered,
                    self._strength(h, state.time),
                    h.since,
                    h.record_id,
                )
            )
            for holding in inside[: len(inside) - limit]:
                self._lose(state, holding, "no room", state.time)

    # What modules ask for

    def handle(self, state: State, request: MemoryRequest) -> None:
        """Carry out one request, or raise ValueError. A module cannot bypass these checks."""
        match request:
            case Hold():
                self._require_reach(state, request.record_id)
                if request.leaves is not None:
                    state.holdings.pop(self._key(request.leaves, request.record_id), None)
                self._put(state, request.record_id, request.space, request.why, state.time)
            case LetGo():
                self._let_go(state, request)
            case _:
                for id_ in request.episodes:
                    self._require_reach(state, id_)
                pattern = patterns.generalize(state, request)
                self._put(state, pattern.id, Space.SETTLED, "a pattern", state.time)
        self._make_room(state)

    def _require_reach(self, state: State, record_id: str) -> None:
        if record_id not in self.accessible(state) and record_id not in state.backlog:
            raise ValueError(f"{record_id} is not within reach")

    def _let_go(self, state: State, request: LetGo) -> None:
        self._require_reach(state, request.record_id)
        if request.record_id in state.goals:
            raise ValueError(f"{request.record_id} is a goal, and only the core lets those go")
        pattern = exception_to(state, request.record_id)
        if pattern and self.in_mind(state, pattern.id):
            raise ValueError(f"{request.record_id} is an exception to {pattern.id}")
        if not request.carrier:
            self._leave(state, request.record_id, Disposition.RELEASED, request.reason)
            return
        if not carries(state, request.carrier, request.record_id):
            raise ValueError(f"{request.carrier} does not carry {request.record_id}")
        if not self.in_mind(state, request.carrier):
            return  # It lost its own place earlier in this step, so the record waits.
        self._leave(state, request.record_id, Disposition.CARRIED, request.reason, request.carrier)


def is_commitment(goal: Goal) -> bool:
    """Still to be done, now or when it comes round again."""
    repeats = any(isinstance(c, After) and c.every for c in goal.request.return_when)
    return goal.status in ACTIVE_GOAL or (repeats and goal.status == "met")


def exception_to(state: State, record_id: str) -> Pattern | None:
    for pattern in state.current_patterns():
        if any(unlike.observation_id == record_id for unlike in pattern.unlike):
            return pattern
    return None


def carries(state: State, carrier: str, record_id: str) -> bool:
    """Whether the carrier states at least one thing this observation contributed."""
    return record_id in state.observations and bool(_carried(state, carrier, record_id))


def _carried(state: State, carrier: str, record_id: str) -> set[Claim]:
    claims = state.observations[record_id].input.claims or ()
    carried = set()
    for claim in claims:
        belief, pattern = state.belief(claim.topic), state.pattern(claim.topic)
        if (pattern and pattern.id == carrier and record_id in pattern.support) or (
            belief and belief.id == carrier and any(record_id in group for group in belief.support)
        ):
            carried.add(claim)
    return carried


def _loses(state: State, record_id: str, carrier: str) -> tuple[str, ...]:
    """What can no longer be brought to mind. Worked out here, so a module cannot leave it out."""
    if record_id in state.goals:
        return () if carrier else (state.goals[record_id][-1].request.aim,)
    observation = state.observations.get(record_id)
    if observation is None:
        return tuple(
            f"{r.topic.subject} {r.topic.attribute} is {r.value}"
            for r in (*state.current_beliefs(), *state.current_patterns())
            if r.id == record_id
        )
    carried = _carried(state, carrier, record_id)
    lost = [
        f"{c.subject} {c.attribute} was {c.value}"
        for c in observation.input.claims or ()
        if c not in carried
    ]
    return (*lost, "the exact words") if observation.input.content else tuple(lost)


def _counts(holding: Holding, state: State) -> bool:
    """Beliefs and goals take a slot only while they are being worked with."""
    is_shared = not (
        holding.record_id in state.observations or state.pattern_by_id(holding.record_id)
    )
    return holding.space is Space.WORKING or not is_shared


def topics_of(goal: Goal) -> Iterable[Claim]:
    """Every claim a goal turns on."""
    request = goal.request
    yield from (*request.because, *request.done_when, *request.impossible_when)
    for option in request.options:
        yield from option.relies_on
