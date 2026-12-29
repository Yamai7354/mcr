"""An instance's committed state. It holds records and knows nothing about the rules.

A step works on a copy and replaces the original only when it finishes, so a failed step
leaves nothing behind. Only the core uses this. Modules receive a view instead.
"""

from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Self

from mcr.data import to_line
from mcr.records import (
    Account,
    Belief,
    Change,
    Contribution,
    Goal,
    Holding,
    IntakeResult,
    Leaving,
    Observation,
    OpportunityRequest,
    Pattern,
    Proposal,
    Recall,
    Recalled,
    SourceRef,
    Thought,
    Topic,
    Wake,
    Want,
    Weight,
    Work,
)
from mcr.trace import FORMAT

WITHIN_ONE_EXCHANGE = frozenset(
    {
        "changes",
        "wakes",
        "placed",
        "left",
        "lessons",
        "due_reminders",
        "reminders",
        "suggested",
        "recalled",
        "weights",
    }
)


@dataclass
class State:
    instance_id: str
    steps: int = 0
    now: datetime | None = None
    learning_time: datetime | None = None
    """Advances with world time only during live development."""
    last_arrival: datetime | None = None

    trace: list[str] = field(default_factory=list)
    intake: list[IntakeResult] = field(default_factory=list)
    observations: dict[str, Observation] = field(default_factory=dict)
    unread: set[str] = field(default_factory=set)
    attended: dict[str, str] = field(default_factory=dict)
    """attended or unattended, once perception.attention has marked an observation."""
    sensory: dict[str, str] = field(default_factory=dict)
    """pending, attended, unattended, displaced or committed, in sensory perception mode."""
    committed: set[str] = field(default_factory=set)
    """Observations whose claims, goals and patterns have been applied."""
    exceptions: dict[str, dict] = field(default_factory=dict)
    """Scoped exceptions to usual patterns. They are not beliefs."""
    by_ref: dict[SourceRef, str] = field(default_factory=dict)
    corrected_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    repaired_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """For each input that never happened to this individual, what says so."""
    read_by: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """For each observation in plain words, the readings given of it."""
    evidence: dict[Topic, tuple[str, ...]] = field(default_factory=dict)

    # Every revision of each record, oldest first.
    beliefs: dict[Topic, tuple[Belief, ...]] = field(default_factory=dict)
    patterns: dict[Topic, tuple[Pattern, ...]] = field(default_factory=dict)
    goals: dict[str, tuple[Goal, ...]] = field(default_factory=dict)
    proposals: dict[str, tuple[Proposal, ...]] = field(default_factory=dict)

    consumed: set[str] = field(default_factory=set)
    """Triggers that have fired. They never fire again."""

    work: dict[str, tuple[Work, ...]] = field(default_factory=dict)
    requests: dict[str, tuple[OpportunityRequest, ...]] = field(default_factory=dict)
    wants: dict[str, tuple[Want, ...]] = field(default_factory=dict)
    """What each module last asked time for. It stands until that module runs again."""
    thoughts: dict[str, tuple[Thought, ...]] = field(default_factory=dict)

    accounts: dict[str, tuple[Account, ...]] = field(default_factory=dict)
    """Every account of each episode, by the episode's ID, oldest first."""

    module_state: dict[str, str] = field(default_factory=dict)
    """What each module remembers, as a line of JSON. Kept while the module is off."""
    module_state_versions: dict[str, int] = field(default_factory=dict)
    feedback: dict[str, str] = field(default_factory=dict)
    """Previous-step JSON capability values, keyed by provider and capability."""

    holdings: dict[str, Holding] = field(default_factory=dict)
    admitted: int = 0
    """How many observations memory has taken in. More arrive while no memory module is on."""
    leavings: list[Leaving] = field(default_factory=list)
    backlog: dict[str, Leaving] = field(default_factory=dict)
    """What left before anyone judged it."""
    missed: dict[str, str] = field(default_factory=dict)
    """Forgotten goals that came due, with the trigger."""
    learned: dict[str, tuple[Contribution, ...]] = field(default_factory=dict)

    changes: list[Change] = field(default_factory=list)
    """New revisions made during the current exchange."""
    wakes: list[Wake] = field(default_factory=list)
    """Triggers that fired during the current exchange."""
    placed: list[Holding] = field(default_factory=list)
    left: list[Leaving] = field(default_factory=list)
    lessons: list[Contribution] = field(default_factory=list)
    """Contributions added or changed during the current exchange."""
    due_reminders: list[Wake] = field(default_factory=list)
    reminders: list[IntakeResult] = field(default_factory=list)
    suggested: list[Recall] = field(default_factory=list)
    recalled: list[Recalled] = field(default_factory=list)
    """What the current step brought to mind, strongest first, with what was left out."""
    weights: list[Weight] = field(default_factory=list)
    """Reasons for and against attending to each thought in the current step."""

    def copy(self) -> Self:
        """Records are immutable, so copying the containers is enough."""
        other = copy(self)
        for name, value in vars(self).items():
            if isinstance(value, list | dict | set):
                setattr(other, name, value.copy())
        return other

    def begin_exchange(self, now: datetime) -> None:
        if now.tzinfo is None:
            raise ValueError("World time needs a time zone.")
        if self.now is not None and now < self.now:
            raise ValueError(f"World time went backward, from {self.now} to {now}.")
        self.now = now
        for name in WITHIN_ONE_EXCHANGE:
            setattr(self, name, [])

    @property
    def time(self) -> datetime:
        """World time during an exchange, when it is always known."""
        assert self.now is not None
        return self.now

    def record(self, kind: str, **contents: Any) -> None:
        """Add a trace entry. It is committed, or dropped, together with the state."""
        entry = {"format": FORMAT, "instance": self.instance_id, "entry": len(self.trace)}
        self.trace.append(to_line({**entry, "kind": kind, **contents}))

    def has_news(self) -> bool:
        """Whether anything came from outside in this step. Its own words and readings do not
        count, and neither does a reminder it had set."""
        return any(
            o.step == self.steps
            and o.input.source != "reminder"
            and not o.input.interprets
            and not (o.input.retells and o.input.source == self.instance_id)
            for o in reversed(self.observations.values())
        )

    def is_live(self, observation_id: str) -> bool:
        """An observation counts unless something that itself still counts corrected it.

        A reading also needs the words it is a reading of.
        """
        if any(self.is_live(id_) for id_ in self.corrected_by.get(observation_id, ())):
            return False
        return all(
            self.is_live(self.by_ref[ref])
            for ref in self.observations[observation_id].input.interprets
        )

    def never_happened(self, record_id: str) -> bool:
        return any(self.is_live(id_) for id_ in self.repaired_by.get(record_id, ()))

    def belief(self, topic: Topic) -> Belief | None:
        history = self.beliefs.get(topic)
        return history[-1] if history else None

    def pattern(self, topic: Topic) -> Pattern | None:
        """The pattern, if it is still borne out."""
        history = self.patterns.get(topic)
        return history[-1] if history and history[-1].status == "held" else None

    def pattern_by_id(self, record_id: str) -> Pattern | None:
        return next((p for p in self.current_patterns() if p.id == record_id), None)

    def current_beliefs(self) -> Iterator[Belief]:
        return (history[-1] for history in self.beliefs.values())

    def current_patterns(self) -> Iterator[Pattern]:
        return (history[-1] for history in self.patterns.values())

    def current_goals(self) -> Iterator[Goal]:
        return (history[-1] for history in self.goals.values())

    def current_proposals(self) -> Iterator[Proposal]:
        return (history[-1] for history in self.proposals.values())

    def current_work(self) -> Iterator[Work]:
        return (history[-1] for history in self.work.values())

    def current_requests(self) -> Iterator[OpportunityRequest]:
        return (history[-1] for history in self.requests.values())

    def current_thoughts(self) -> Iterator[Thought]:
        return (history[-1] for history in self.thoughts.values())

    def account(self, account_id: str) -> Account | None:
        """The latest revision of an account."""
        return next((h[-1] for h in self.accounts.values() if h[-1].id == account_id), None)

    def episode_of(self, observation_id: str) -> str:
        """For a telling, the episode it is about. Otherwise the observation itself."""
        account = self.account(self.observations[observation_id].input.retells)
        return account.episode if account else observation_id

    def stays_local(self, record_id: str) -> bool:
        """Whether a record, or anything it came from, may not leave this machine."""
        if record_id in self.goals:
            record_id = self.goals[record_id][-1].origin
        if record_id in self.observations:
            item = self.observations[record_id].input
            account = self.account(item.retells)
            return item.stays_local or (account is not None and account.stays_local)
        if record_id in self.thoughts:
            return self.thoughts[record_id][-1].stays_local
        general = (*self.current_beliefs(), *self.current_patterns())
        return any(record.stays_local for record in general if record.id == record_id)

    def add_account(self, account: Account) -> None:
        self.accounts[account.episode] = (*self.accounts.get(account.episode, ()), account)
        self.changes.append(account)

    def add_belief(self, belief: Belief) -> None:
        self.beliefs[belief.topic] = (*self.beliefs.get(belief.topic, ()), belief)
        self.changes.append(belief)

    def add_pattern(self, pattern: Pattern) -> None:
        self.patterns[pattern.topic] = (*self.patterns.get(pattern.topic, ()), pattern)
        self.changes.append(pattern)

    def add_goal(self, goal: Goal) -> None:
        self.goals[goal.id] = (*self.goals.get(goal.id, ()), goal)
        self.changes.append(goal)

    def add_proposal(self, proposal: Proposal) -> None:
        self.proposals[proposal.id] = (*self.proposals.get(proposal.id, ()), proposal)
        self.changes.append(proposal)

    def add_work(self, work: Work) -> None:
        self.work[work.id] = (*self.work.get(work.id, ()), work)
        self.changes.append(work)

    def add_request(self, request: OpportunityRequest) -> None:
        self.requests[request.id] = (*self.requests.get(request.id, ()), request)
        self.changes.append(request)

    def add_thought(self, thought: Thought) -> None:
        self.thoughts[thought.id] = (*self.thoughts.get(thought.id, ()), thought)
        self.changes.append(thought)
