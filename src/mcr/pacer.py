"""A small scheduler that a host can run beside an instance. Design: docs/time.md.

It reads the real clock, answers the instance's requests for time within an allowance, and
stays out of the way of live work. The instance never sees it: every answer is an ordinary
recorded exchange, so a replay needs no pacer.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, time, timedelta

from mcr.data import from_data
from mcr.instance import Instance, StepReport
from mcr.records import Answer, OpportunityReason, OpportunityRequest, OpportunityStatus, Work
from mcr.services import Services

HOUR, DAY = timedelta(hours=1), timedelta(days=1)
_LONGEST_WAIT = 60.0
"""Seconds until it looks at the clock again, in case the clock was changed."""
_ORDER = (
    OpportunityReason.DUE,
    OpportunityReason.READY_TO_OFFER,
    OpportunityReason.WAITING_WORK,
    OpportunityReason.UNFINISHED,
    OpportunityReason.REFLECTION,
    OpportunityReason.CURIOSITY,
    OpportunityReason.MAINTENANCE,
    OpportunityReason.WANDER,
)


@dataclass(frozen=True)
class Cost:
    steps: int = 0
    effort: int = 0
    inference: int = 0

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            self.steps + other.steps,
            self.effort + other.effort,
            self.inference + other.inference,
        )

    def fits(self, limit: "Cost") -> bool:
        return (
            self.steps <= limit.steps
            and self.effort <= limit.effort
            and self.inference <= limit.inference
        )


@dataclass(frozen=True)
class Allowance:
    """What the host lets one instance do on its own. The instance cannot change it."""

    per_hour: Cost = Cost(steps=6, effort=2_000, inference=6)
    per_day: Cost = Cost(steps=40, effort=10_000, inference=30)
    reasons: frozenset[OpportunityReason] = frozenset(OpportunityReason)
    quiet_from: time | None = None
    quiet_until: time | None = None
    """Between these, in the clock's own time zone, only what is due gets time."""
    may_offer: bool = False
    """Permission to think is not permission to speak."""

    def __post_init__(self) -> None:
        if (self.quiet_from is None) != (self.quiet_until is None):
            raise ValueError("Give both ends of the quiet hours, or neither.")


def _now() -> datetime:
    return datetime.now().astimezone()


class Pacer:
    """Grants, defers or refuses. Wrap every other use of the instance in live()."""

    def __init__(
        self,
        instance: Instance,
        services: Services,
        allowance: Allowance | None = None,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        self._instance = instance
        self._services = services
        self._allowance = allowance or Allowance()
        self._clock = clock
        self._using = threading.Lock()
        self._change = threading.Condition()
        self._live = 0
        self._stopped = False
        self._spent = list(_spent_before(instance))

    @contextmanager
    def live(self) -> Iterator[Instance]:
        """Use the instance for something that matters now. Idle work waits until it is over."""
        with self._change:
            self._live += 1
        try:
            with self._using:
                yield self._instance
        finally:
            with self._change:
                self._live -= 1
                self._change.notify_all()

    def tick(self) -> tuple[StepReport, ...]:
        """Answer the requests that are ready, up to the first one that is granted."""
        if self._live:
            return ()
        with self._using:
            now = self._time()
            for request in self._ready(now):
                answer = self._judge(request, now)
                if answer is not None:
                    self._instance.answer_request(now, request.id, *answer)
                    continue
                reports = [self._step(now, grants=request.id)]
                break
            else:
                return ()
        while reports[-1].questions:
            answers = [self._ask(work) for work in reports[-1].questions]
            with self._using:
                reports.append(self._step(self._time(), answers=answers))
        return tuple(reports)

    def next_at(self) -> datetime | None:
        """When the next request will be ready, as far as anyone knows."""
        with self._using:
            return min((_ready_at(r) for r in self._open()), default=None)

    def run(self) -> None:
        """Keep going until stop() is called. The host decides which thread this runs in."""
        while not self._stopped:
            if self.tick():
                continue
            next_at = self.next_at()
            wait = (next_at - self._time()).total_seconds() if next_at else _LONGEST_WAIT
            with self._change:
                if self._live:
                    wait = _LONGEST_WAIT  # the end of the live work wakes it
                if not self._stopped:
                    self._change.wait(min(max(wait, 0.05), _LONGEST_WAIT))

    def stop(self) -> None:
        with self._change:
            self._stopped = True
            self._change.notify_all()

    # Choosing

    def _open(self) -> list[OpportunityRequest]:
        latest = {r.id: r for r in self._instance.audit.requests}
        return [
            r
            for r in latest.values()
            if r.status in (OpportunityStatus.OPEN, OpportunityStatus.DEFERRED)
            and (self._allowance.may_offer or not r.wants_to_offer)  # the host's to grant
        ]

    def _ready(self, now: datetime) -> list[OpportunityRequest]:
        ready = [r for r in self._open() if _ready_at(r) <= now]
        return sorted(ready, key=lambda r: (_rank(r), -r.cost_of_waiting, r.number))

    def _judge(
        self, request: OpportunityRequest, now: datetime
    ) -> tuple[OpportunityStatus, datetime | None] | None:
        """How to turn it down, or None to grant it."""
        cost = Cost(1, request.effort, request.inference)
        allowed = self._allowance
        if request.reason not in allowed.reasons:
            return OpportunityStatus.REFUSED, None
        if not (cost.fits(allowed.per_hour) and cost.fits(allowed.per_day)):
            return OpportunityStatus.REFUSED, None
        until = self._quiet_until(now)
        if until and request.reason is not OpportunityReason.DUE:
            return OpportunityStatus.DEFERRED, until
        if not self._fits(cost, now):
            ends = sorted(at + span for at, _ in self._spent for span in (HOUR, DAY))
            free = next(end for end in ends if end > now and self._fits(cost, end))
            return OpportunityStatus.DEFERRED, free
        return None

    def _quiet_until(self, now: datetime) -> datetime | None:
        start, end = self._allowance.quiet_from, self._allowance.quiet_until
        if start is None or end is None:
            return None
        clock = now.time()
        is_quiet = start <= clock < end if start <= end else clock >= start or clock < end
        if not is_quiet:
            return None
        until = now.replace(hour=end.hour, minute=end.minute, second=0, microsecond=0)
        return until if until > now else until + DAY

    # Spending

    def _used(self, now: datetime, span: timedelta) -> Cost:
        return sum((cost for at, cost in self._spent if now - at < span), Cost())

    def _fits(self, cost: Cost, now: datetime) -> bool:
        allowed = self._allowance
        in_hour, in_day = self._used(now, HOUR) + cost, self._used(now, DAY) + cost
        return in_hour.fits(allowed.per_hour) and in_day.fits(allowed.per_day)

    def _left(self, now: datetime) -> dict[str, int]:
        allowed, hour, day = self._allowance, self._used(now, HOUR), self._used(now, DAY)
        return {
            "effort": max(
                0,
                min(allowed.per_hour.effort - hour.effort, allowed.per_day.effort - day.effort),
            ),
            "inference_calls": max(
                0,
                min(
                    allowed.per_hour.inference - hour.inference,
                    allowed.per_day.inference - day.inference,
                ),
            ),
        }

    def _step(self, now: datetime, **more) -> StepReport:
        limits = {name: min(n, self._instance.budget[name]) for name, n in self._left(now).items()}
        report = self._instance.step(now, may_offer=self._allowance.may_offer, **limits, **more)
        self._spent = [(at, cost) for at, cost in self._spent if now - at < DAY]
        self._spent.append((now, Cost(1, report.effort_used, len(report.questions))))
        return report

    # Taking turns

    def _time(self) -> datetime:
        """The clock, but never earlier than what the instance has already lived through."""
        now, seen = self._clock(), self._instance.clock.world
        return max(now, seen.astimezone(now.tzinfo)) if seen else now

    def _ask(self, work: Work) -> Answer:
        with self._change:
            self._change.wait_for(lambda: self._live == 0)
        return self._services.ask(work)


def _rank(request: OpportunityRequest) -> int:
    return _ORDER.index(request.reason)


def _ready_at(request: OpportunityRequest) -> datetime:
    return max(filter(None, (request.wanted_from, request.deferred_until)))


def _spent_before(instance: Instance) -> Iterator[tuple[datetime, Cost]]:
    """What it was already given, so that a restart does not refill the allowance."""
    is_idle = False
    for entry in instance.trace.entries:
        if entry["kind"] != "step":
            continue
        # The answers it waited for belong to the same opportunity.
        is_idle = bool(entry["grants"]) or (is_idle and bool(entry["answers"]))
        if is_idle:
            budget = entry["budget"]
            used = Cost(1, budget["effort"][0], budget["inference_calls"][0])
            yield from_data(datetime, entry["clock"]["world"]), used
