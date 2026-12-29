"""The two ways to look at an instance's records.

Audit is complete and belongs to the host and to research. AccessibleView is what the
instance itself can reach, and is all a module ever receives.
"""

import json
from collections.abc import Collection
from dataclasses import replace
from enum import StrEnum
from typing import Any

from mcr.accounts import as_told
from mcr.elastic_codec import decode_edges, lookup_node
from mcr.memory import Memory, is_commitment
from mcr.records import (
    Account,
    Belief,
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
    Space,
    Thought,
    Topic,
    Work,
)
from mcr.state import State


class RecordType(StrEnum):
    OBSERVATIONS = "observations"
    BELIEFS = "beliefs"
    PATTERNS = "patterns"
    MEMORY = "memory"
    """Where things are held, how strongly, and what left without being judged."""
    RECALL = "recall"
    """What came to mind this step."""
    GOALS = "goals"
    PROPOSALS = "proposals"
    WORK = "work"
    REQUESTS = "requests"
    THOUGHTS = "thoughts"
    ACCOUNTS = "accounts"
    """What it has made of episodes whose detail has faded."""


class Role(StrEnum):
    """The eight functions of memory. Only some need a place of their own."""

    SENSORY = "sensory"
    INTERSTITIAL = "interstitial"
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    PROSPECTIVE = "prospective"
    AUTOBIOGRAPHICAL = "autobiographical"


class UndeclaredReadError(Exception):
    """A module read a record type that its declaration does not list."""


class Audit:
    """Everything that was ever received or concluded, as committed when this was taken."""

    def __init__(self, state: State) -> None:
        self.intake: tuple[IntakeResult, ...] = tuple(state.intake)
        self.observations: tuple[Observation, ...] = tuple(state.observations.values())
        self.unread: frozenset[str] = frozenset(state.unread)
        self.beliefs: tuple[Belief, ...] = tuple(
            belief for history in state.beliefs.values() for belief in history
        )
        self.patterns: tuple[Pattern, ...] = tuple(
            pattern for history in state.patterns.values() for pattern in history
        )
        self.holdings: tuple[Holding, ...] = tuple(state.holdings.values())
        self.leavings: tuple[Leaving, ...] = tuple(state.leavings)
        self.backlog: tuple[Leaving, ...] = tuple(state.backlog.values())
        """What left memory before anyone judged it."""
        self.learned: dict[str, tuple[Contribution, ...]] = dict(state.learned)
        self.module_state: dict[str, Any] = {
            id_: json.loads(line) for id_, line in state.module_state.items()
        }
        """What each module remembers, by module ID."""
        self.goals: tuple[Goal, ...] = tuple(
            goal for history in state.goals.values() for goal in history
        )
        self.proposals: tuple[Proposal, ...] = tuple(
            proposal for history in state.proposals.values() for proposal in history
        )
        self.work: tuple[Work, ...] = tuple(
            work for history in state.work.values() for work in history
        )
        self.requests: tuple[OpportunityRequest, ...] = tuple(
            request for history in state.requests.values() for request in history
        )

        self.thoughts: tuple[Thought, ...] = tuple(
            thought for history in state.thoughts.values() for thought in history
        )

        self.accounts: tuple[Account, ...] = tuple(
            account for history in state.accounts.values() for account in history
        )

    def history(self, topic: Topic) -> tuple[Belief, ...]:
        return tuple(belief for belief in self.beliefs if belief.topic == topic)


class Reach:
    """The records an instance can reach during one step. Holds copies, never the state."""

    def __init__(self, state: State, limit: int, memory: Memory) -> None:
        everything = list(state.observations.values())
        if memory.is_on:
            ids = memory.accessible(state)
            recent = everything[len(everything) - memory.settings.sensory :]
            reachable = [
                o if o in recent or memory.recalls_wording(state, o) else _without_wording(o)
                for o in everything
                if o.id in ids
            ]
        else:
            recent = reachable = everything[-limit:]
        elastic = (
            json.loads(state.module_state.get("memory.elastic", "{}")) if memory.elastic else {}
        )
        edges = decode_edges(elastic)
        visible_ids = {o.id for o in reachable}
        targets = (
            {
                (ref, o.id): id_
                for o in reachable
                if o.step == state.steps
                for ref in o.input.corrects
                if (id_ := state.by_ref.get(ref)) is not None
                and o.id in state.corrected_by.get(id_, ())
                and state.is_live(o.id)
            }
            if memory.elastic
            else {}
        )
        needed_ids = (
            visible_ids
            | set(state.backlog)
            | set(targets.values())
            | {id_ for edge in edges.values() for id_ in edge["endpoints"]}
        )
        retained = (
            {id_: node for id_ in needed_ids if (node := lookup_node(elastic, id_)) is not None}
            if memory.elastic
            else {}
        )
        self.elastic_refs = {
            key: id_ for key, id_ in targets.items() if id_ in retained or id_ in visible_ids
        }
        self.elastic_live = frozenset(
            id_ for id_ in retained if id_ in state.observations and state.is_live(id_)
        )
        self.elastic_dormant = frozenset(
            tuple(edge["endpoints"])
            for edge in edges.values()
            if edge["status"] == "dormant" and edge["attraction"] > 0
        )
        self.dormant_relations = frozenset(
            id_ for id_, edge in edges.items() if edge["status"] in {"dormant", "retracted"}
        )
        if memory.elastic:
            # Do not let an alternate view recover contracted wording from immutable audit.
            reachable = [_retained_wording(o, retained) for o in reachable]
        self.has_news = state.has_news()
        self.worn = frozenset(
            o.id for o in reachable if o.input.content != state.observations[o.id].input.content
        )
        self.accounts = {h[-1].id: h[-1] for h in state.accounts.values()}
        self.told = {o.id: as_told(state, o.id) for o in reachable if o.input.retells}
        self.memory = memory
        self.instance_id = state.instance_id
        self.observations = {observation.id: observation for observation in reachable}
        self.sensory = tuple(o.id for o in recent)
        self.attended = dict(state.attended)
        self.sensory_status = dict(state.sensory)
        self.unread = {
            id_: state.observations[id_]
            for id_ in sorted(state.unread, key=lambda id_: state.observations[id_].number)
        }
        if memory.elastic:
            self.unread = {
                id_: self.observations[id_]
                for id_ in self.unread
                if id_ in self.observations and state.sensory.get(id_) != "displaced"
            }
        self.once_read = frozenset(state.unread & state.read_by.keys())
        self.corrected = frozenset(
            id_ for id_ in (*self.observations, *state.backlog) if _is_corrected(state, id_)
        )
        self.out_of_reach = len(everything) - len(reachable)
        self.goals = tuple(g for g in state.current_goals() if memory.in_mind(state, g.id))
        self.proposals = tuple(state.current_proposals())
        self.work = tuple(state.current_work())
        self.requests = tuple(state.current_requests())
        self.thoughts = tuple(state.current_thoughts())
        self.beliefs = {b.topic: b for b in state.current_beliefs() if memory.in_mind(state, b.id)}
        self.past_beliefs = {
            topic: tuple(b for b in state.beliefs[topic][:-1] if b.because in self.observations)
            for topic in self.beliefs
        }
        self.patterns = {
            p.topic: p
            for p in state.current_patterns()
            if state.pattern(p.topic) and memory.in_mind(state, p.id)
        }
        self.holdings = tuple(state.holdings.values())
        self.strengths = dict.fromkeys(self.sensory, 1.0) | {
            h.record_id: memory.strength(state, h.record_id) for h in self.holdings
        }
        if not memory.is_on:
            self.strengths = dict.fromkeys(self._recallable(), 1.0)
        self.suggested = tuple(state.suggested)
        self.recalled = tuple(state.recalled)
        self.learned = tuple(state.learned)
        self.backlog = tuple(state.backlog)
        self.deferred = {id_: state.observations.get(id_) for id_ in state.backlog}
        if memory.elastic:
            self.deferred = {
                id_: _retained_wording(o, retained) if id_ in retained else _without_wording(o)
                for id_, o in self.deferred.items()
                if o is not None
            }
        self.recallable = frozenset(self._recallable())

    def _recallable(self) -> set[str]:
        general = (*self.beliefs.values(), *self.patterns.values())
        return {*self.observations, *(record.id for record in general)}

    def can_rehydrate(self, record_id: str, cue: str) -> bool:
        """Only a live retained endpoint, reached by a live and accessible cue, may return."""
        return (
            (self.memory.is_on or record_id in self.observations)
            and record_id in self.elastic_live
            and cue in self.elastic_live
            and cue in self.observations
            and (
                (record_id, cue) in self.elastic_dormant or (cue, record_id) in self.elastic_dormant
            )
        )

    def can_recall(self, record_id: str) -> bool:
        """Goals are weighed on their own, so they are not brought up as context."""
        return record_id in self.recallable


def _retained_wording(observation: Observation, nodes: dict) -> Observation:
    node = nodes.get(observation.id)
    if node is not None:
        # Intersection with the existing fading mechanism: a compressed prefix cannot
        # reintroduce wording that ordinary memory has already lost.
        detail = node["detail"] if observation.input.content else ""
        return replace(observation, input=replace(observation.input, content=detail))
    return observation


def _without_wording(observation: Observation) -> Observation:
    """What is left once the detail has faded: who, when, and what it came to."""
    return replace(observation, input=replace(observation.input, content=""))


def _is_corrected(state: State, record_id: str) -> bool:
    return record_id in state.observations and not state.is_live(record_id)


class AccessibleView:
    """One module's window onto what the instance can reach, limited to what it declared."""

    def __init__(self, reach: Reach, module_id: str, reads: Collection[RecordType]) -> None:
        self._reach = reach
        self._module_id = module_id
        self._reads = reads

    @property
    def observations(self) -> tuple[Observation, ...]:
        """Recent observations in arrival order."""
        self._check(RecordType.OBSERVATIONS)
        return tuple(self._reach.observations.values())

    def observation(self, observation_id: str) -> Observation | None:
        """None means the record is out of reach. That makes it unverifiable, not false."""
        self._check(RecordType.OBSERVATIONS)
        return self._reach.observations.get(observation_id)

    @property
    def has_news(self) -> bool:
        """Whether anything came from outside in this step."""
        self._check(RecordType.OBSERVATIONS)
        return self._reach.has_news

    def retained_ref(self, ref: SourceRef, correction: str) -> str | None:
        """Resolve a correction against a retained identity, never its source wording."""
        self._check(RecordType.MEMORY)
        return self._reach.elastic_refs.get((ref, correction))

    def can_rehydrate(self, record_id: str, cue: str) -> bool:
        """A retained dormant relation can return a live endpoint without audit wording."""
        self._check(RecordType.MEMORY)
        return self._reach.can_rehydrate(record_id, cue)

    def relation_is_dormant(self, relation_id: str) -> bool:
        """A retained elastic relationship is inactive in ordinary field spreading."""
        self._check(RecordType.MEMORY)
        return relation_id in self._reach.dormant_relations

    def has_lost_detail(self, observation_id: str) -> bool:
        """Whether the exact words have faded, so that only what it came to is left."""
        self._check(RecordType.OBSERVATIONS)
        return observation_id in self._reach.worn

    def as_told(self, observation_id: str) -> Account | None:
        """For a telling within reach, the account as it was told."""
        self._check(RecordType.ACCOUNTS)
        return self._reach.told.get(observation_id)

    @property
    def unread(self) -> tuple[Observation, ...]:
        """Words nobody has understood yet, oldest first. These never drop out of reach."""
        self._check(RecordType.OBSERVATIONS)
        return tuple(self._reach.unread.values())

    def was_misread(self, observation_id: str) -> bool:
        """Whether an earlier reading of these unread words turned out wrong."""
        self._check(RecordType.OBSERVATIONS)
        return observation_id in self._reach.once_read

    def attention_mark(self, observation_id: str) -> str:
        """attended, unattended, or empty when attention has not marked it."""
        self._check(RecordType.OBSERVATIONS)
        return self._reach.attended.get(observation_id, "")

    def sensory_mark(self, observation_id: str) -> str:
        """pending, attended, unattended, displaced, committed, or empty in legacy mode."""
        self._check(RecordType.OBSERVATIONS)
        return self._reach.sensory_status.get(observation_id, "")

    @property
    def beliefs(self) -> tuple[Belief, ...]:
        """Current beliefs."""
        self._check(RecordType.BELIEFS)
        return tuple(self._reach.beliefs.values())

    def belief(self, topic: Topic) -> Belief | None:
        self._check(RecordType.BELIEFS)
        return self._reach.beliefs.get(topic)

    def past_beliefs(self, topic: Topic) -> tuple[Belief, ...]:
        """Earlier revisions whose cause is still within reach, oldest first."""
        self._check(RecordType.BELIEFS)
        return self._reach.past_beliefs.get(topic, ())

    @property
    def patterns(self) -> tuple[Pattern, ...]:
        """What is usually so, with every known exception."""
        self._check(RecordType.PATTERNS)
        return tuple(self._reach.patterns.values())

    def pattern(self, topic: Topic) -> Pattern | None:
        self._check(RecordType.PATTERNS)
        return self._reach.patterns.get(topic)

    def was_corrected(self, observation_id: str) -> bool:
        self._check(RecordType.OBSERVATIONS)
        return observation_id in self._reach.corrected

    @property
    def holdings(self) -> tuple[Holding, ...]:
        self._check(RecordType.MEMORY)
        return self._reach.holdings

    def strength(self, record_id: str) -> float:
        """How easily it comes to mind, from 0 to 1. This says nothing about whether it is so."""
        self._check(RecordType.MEMORY)
        return self._reach.strengths.get(record_id, 0.0)

    @property
    def suggested(self) -> tuple[Recall, ...]:
        """What modules have suggested so far this step."""
        self._check(RecordType.RECALL)
        return self._reach.suggested

    @property
    def recalled(self) -> tuple[Recalled, ...]:
        """What the decision gets to see, strongest first. Known only after the recall phase."""
        self._check(RecordType.RECALL)
        return tuple(r for r in self._reach.recalled if r.included)

    def can_recall(self, record_id: str) -> bool:
        self._check(RecordType.RECALL)
        return self._reach.can_recall(record_id)

    def capacity(self, space: Space) -> int:
        self._check(RecordType.MEMORY)
        return self._reach.memory.capacity(space)

    @property
    def backlog(self) -> tuple[str, ...]:
        """Records that left memory before anyone judged them. Only their IDs can be used."""
        self._check(RecordType.MEMORY)
        return self._reach.backlog

    def deferred(self, record_id: str) -> Observation | None:
        """An observation in the backlog, so that it can be judged."""
        self._check(RecordType.MEMORY)
        return self._reach.deferred.get(record_id)

    def role(self, role: Role) -> tuple[str, ...]:
        """The IDs of the records that serve one function of memory right now."""
        self._check(RecordType.MEMORY)
        reach = self._reach
        spaces = {Role.WORKING: Space.WORKING, Role.INTERSTITIAL: Space.STAGED}
        if role in spaces:
            return tuple(h.record_id for h in reach.holdings if h.space is spaces[role])
        found: dict[Role, tuple[str, ...]] = {
            Role.SENSORY: reach.sensory,
            Role.EPISODIC: tuple(reach.observations),
            Role.SEMANTIC: tuple(r.id for r in (*reach.beliefs.values(), *reach.patterns.values())),
            Role.PROCEDURAL: reach.learned,
            Role.PROSPECTIVE: tuple(g.id for g in reach.goals if is_commitment(g)),
            Role.AUTOBIOGRAPHICAL: tuple(
                o.id for o in reach.observations.values() if o.input.source == reach.instance_id
            ),
        }
        return found[role]

    @property
    def goals(self) -> tuple[Goal, ...]:
        """Current goals, including closed ones."""
        self._check(RecordType.GOALS)
        return self._reach.goals

    @property
    def proposals(self) -> tuple[Proposal, ...]:
        """Current proposals, including finished ones."""
        self._check(RecordType.PROPOSALS)
        return self._reach.proposals

    @property
    def work(self) -> tuple[Work, ...]:
        """Questions for inference services, including those already sent or dropped."""
        self._check(RecordType.WORK)
        return self._reach.work

    @property
    def requests(self) -> tuple[OpportunityRequest, ...]:
        """Requests to think again, and how the host answered."""
        self._check(RecordType.REQUESTS)
        return self._reach.requests

    @property
    def thoughts(self) -> tuple[Thought, ...]:
        """Current thoughts, including settled and dropped ones."""
        self._check(RecordType.THOUGHTS)
        return self._reach.thoughts

    def _check(self, record_type: RecordType) -> None:
        if record_type not in self._reads:
            raise UndeclaredReadError(
                f"{self._module_id} did not declare that it reads {record_type}"
            )
