"""The one contract that every learned quantity follows. Design: docs/identity.md.

A quantity is a number that experience moves, such as how strongly a habit is preferred. It
is never evidence: beliefs and patterns can rest only on observations. The value is worked
out from its contributions each time, so when it is read makes no difference.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Literal

from mcr.passive import fade
from mcr.records import Contribution, Lesson
from mcr.state import State

OnCorrection = Literal["persist", "withdraw"]

_FAMILIAR = 0.5
"""How much one more episode from an already known setting adds to resistance."""


@dataclass(frozen=True)
class Development:
    """How one kind of quantity may change."""

    rate: float = 0.2
    """How far one episode moves a quantity that nothing supports yet, from 0 to 1."""
    resistance: float = 0.1
    """How much harder to move it gets with each distinct episode behind it."""
    most_resistance: float = 0.8
    """Below 1, so nothing becomes unchangeable."""
    half_life: timedelta | None = timedelta(days=90)
    """How fast it returns to its start when unused. None means it does not."""
    start: float = 0.0
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.rate <= 1 or self.resistance < 0 or not 0 <= self.most_resistance < 1:
            raise ValueError("Needs a rate in (0, 1], resistance from 0, and a ceiling below 1.")
        if not self.low <= self.start <= self.high:
            raise ValueError("The starting point must be within the bounds.")


@dataclass(frozen=True)
class Quantity:
    """What a module sees of something it learned."""

    value: float
    contributions: tuple[Contribution, ...]
    """Everything that moved it. Those marked corrected rest on something later corrected."""


def value(rule: Development, contributions: Iterable[Contribution], now: datetime) -> float:
    result, support, known, last = rule.start, 0.0, set[str](), None
    for item in contributions:
        if item.withdrawn:
            continue
        if last and rule.half_life:
            result = fade(result, item.at - last, rule.half_life, rest=rule.start)
        held_back = min(rule.most_resistance, rule.resistance * support)
        result += rule.rate * (1 - held_back) * (item.toward - result)
        support += _FAMILIAR if item.setting in known else 1.0
        known.add(item.setting)
        last = item.at
    if last and rule.half_life:
        result = fade(result, now - last, rule.half_life, rest=rule.start)
    return result


def learned_by(
    state: State, module_id: str, develops: Mapping[str, Development]
) -> dict[str, Quantity]:
    prefix = f"{module_id}/"
    return {
        name: Quantity(
            value(develops[name.partition("/")[0]], items, state.learning_time or state.time), items
        )
        for id_, items in state.learned.items()
        if id_.startswith(prefix)
        for name in [id_.removeprefix(prefix)]
    }


def learn(
    state: State, module_id: str, develops: Mapping[str, Development], lesson: Lesson
) -> None:
    """Add one contribution. Each episode moves a quantity once, however often it is recalled."""
    kind = lesson.quantity.partition("/")[0]
    if kind not in develops:
        raise ValueError(f"did not declare that it develops {kind}")
    if not develops[kind].low <= lesson.toward <= develops[kind].high:
        raise ValueError(f"{lesson.toward} is outside the bounds of {kind}")
    episode = state.observations.get(lesson.episode)
    if episode is None or not state.is_live(episode.id):
        raise ValueError(f"{lesson.episode} is not an episode that still counts")
    id_ = f"{module_id}/{lesson.quantity}"
    earlier = state.learned.get(id_, ())
    if any(item.episode == episode.id for item in earlier):
        return
    beliefs = [state.belief(topic) for topic in lesson.rests_on]
    contribution = Contribution(
        quantity=id_,
        episode=episode.id,
        toward=lesson.toward,
        setting=episode.input.scope,
        at=state.learning_time or state.time,
        rests_on=tuple(sorted({i for b in beliefs if b for group in b.support for i in group})),
    )
    state.learned[id_] = (*earlier, contribution)
    state.lessons.append(contribution)


def review(state: State, on_correction: OnCorrection, is_live: bool) -> None:
    """Mark what rests on something corrected. Take it back only if the profile says so.

    An episode that never happened to this individual taught it nothing, so that is always
    taken back.
    """
    for id_, items in state.learned.items():
        reviewed = tuple(_review(state, item, on_correction, is_live) for item in items)
        state.lessons += [new for new, old in zip(reviewed, items, strict=True) if new != old]
        state.learned[id_] = reviewed


def _review(
    state: State, item: Contribution, on_correction: OnCorrection, is_live: bool
) -> Contribution:
    behind = (item.episode, *item.rests_on)
    corrected = not all(state.is_live(id_) for id_ in behind)
    withdrawn = item.withdrawn
    if state.never_happened(item.episode):
        withdrawn = "it never happened"
    elif withdrawn == "it never happened" or is_live:
        withdrawn = "corrected" if corrected and on_correction == "withdraw" else ""
    return replace(item, corrected=corrected, withdrawn=withdrawn)
