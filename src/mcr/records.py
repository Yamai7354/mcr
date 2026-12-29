"""What an instance is told and what it concludes. Records are never edited.

Design: docs/core.md.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import NamedTuple

ClaimValue = str | int | float | bool


class Topic(NamedTuple):
    """What a claim is about. A topic has one value at a time."""

    subject: str
    attribute: str


@dataclass(frozen=True)
class Claim:
    """A structured statement, such as part-7, status, found."""

    subject: str
    attribute: str
    value: ClaimValue
    tentative: bool = False
    """It may be about this subject, or about something like it. Raises doubt, settles nothing."""

    @property
    def topic(self) -> Topic:
        return Topic(self.subject, self.attribute)


class SourceRef(NamedTuple):
    """How the host names one input: who it came from, and that source's own ID for it."""

    source: str
    id: str


@dataclass(frozen=True)
class After:
    """A time has come. With `every`, it comes again and the goal reopens each time."""

    at: datetime
    every: timedelta | None = None
    type: str = field(default="after", init=False)


@dataclass(frozen=True)
class Holds:
    """A claim is currently believed."""

    claim: Claim
    type: str = field(default="holds", init=False)


@dataclass(frozen=True)
class Changes:
    """The belief about a topic was just revised."""

    topic: Topic
    type: str = field(default="changes", init=False)


@dataclass(frozen=True)
class Mentions:
    """New input names this, in its text or as the subject of a claim."""

    text: str
    type: str = field(default="mentions", init=False)


@dataclass(frozen=True)
class AllOf:
    """Every condition is true in the same step."""

    conditions: tuple["Condition", ...]
    type: str = field(default="all of", init=False)


Condition = After | Holds | Changes | Mentions | AllOf


@dataclass(frozen=True)
class Effect:
    """Something only the host can do. Speaking counts."""

    kind: str
    content: str = ""
    affects: str = ""
    """Who it is done to or said to."""


@dataclass(frozen=True)
class Option:
    """One way to serve a goal, usable while everything it relies on is believed."""

    effect: Effect
    relies_on: tuple[Claim, ...] = ()
    needs_confirmed: tuple[str, ...] = ()
    """Outside facts the host must confirm when it claims."""
    contributes: tuple[Claim, ...] = ()
    """For an idea: what it would tell the listener. Once somebody has said any of it, offering
    it adds nothing."""


@dataclass(frozen=True)
class GoalRequest:
    aim: str
    done_when: tuple[Claim, ...] = ()
    """All must be believed. If empty, the goal is met when one of its options is done."""
    because: tuple[Claim, ...] = ()
    """The goal lapses if any of these turns out false."""
    impossible_when: tuple[Claim, ...] = ()
    options: tuple[Option, ...] = ()
    """In order of preference."""
    return_when: tuple[Condition, ...] = ()
    """The goal waits until any of these is true."""
    expires_at: datetime | None = None
    importance: int = 0
    must_keep: bool = False
    """Never let this be forgotten, even where the profile lets commitments be."""


class ThoughtForm(StrEnum):
    ASSOCIATION = "association"
    """Records and how they might relate. It needs no words."""
    QUESTION = "question"
    STATEMENT = "statement"


@dataclass(frozen=True)
class Analogy:
    """How something from one memory is meant to carry over to something else."""

    memory: str
    """The observation it was taken from."""
    mapping: tuple[tuple[str, str], ...]
    """What in the memory stands for what in the new case."""
    needs: tuple[str, ...]
    """What must hold in the new case for it to work."""
    fails_because: str = ""
    """Why it does not carry over. It is kept so that nobody tries it again as if it were new."""


@dataclass(frozen=True)
class ThoughtRequest:
    """Ask to form a thought. The same thought is never formed twice."""

    form: ThoughtForm
    about: tuple[str, ...] = ()
    """The records it concerns. The first one is where it came from. For a thought that comes
    with an input, that is the input itself."""
    says: str = ""
    goal_id: str = ""
    """The goal it might serve."""
    asks: Topic | None = None
    """For a question that a belief about this topic would answer."""
    suggests: Option | None = None
    """Something that could be done or said. It relies on beliefs like any other option."""
    return_when: tuple[Condition, ...] = ()
    """When to come back to it, any of these. If empty, whatever it is about."""
    imagined: bool = False
    """Nobody observed or said this. It is a guess worth examining."""
    doubts: tuple[Topic, ...] = ()
    """Beliefs that would fall if it were right. They are in question until something new is
    known about each, or until the thought is given up."""
    analogy: Analogy | None = None
    """Where the idea was borrowed from, if it was."""


@dataclass(frozen=True)
class Input:
    """What a host hands over. Incomplete inputs are rejected with reasons, never raised."""

    actor: str = ""
    """The instance this is for."""
    source: str = ""
    """Who said it or what sensed it. The actor's own name means its own perception."""
    source_id: str = ""
    scope: str = ""
    """Where the information belongs, such as a conversation. It travels with the record."""
    captured_at: datetime | None = None
    happened_at: datetime | None = None
    """When the source says it was true, if different from when it was captured."""
    content: str = ""
    claims: tuple[Claim, ...] | None = None
    """None means nobody has interpreted the content yet, so it stays unread."""
    corrects: tuple[SourceRef, ...] = ()
    """Earlier inputs that were wrong when given. A change in the world is not a correction."""
    never_happened: tuple[SourceRef, ...] = ()
    """Earlier inputs that should not have reached this instance, such as one meant for another.
    A correction as well, and anything they taught is taken back."""
    interprets: tuple[SourceRef, ...] = ()
    """Earlier unread inputs that these claims are a reading of."""
    goals: tuple[GoalRequest, ...] = ()
    thoughts: tuple[ThoughtRequest, ...] = ()
    """Ideas and questions that came with it, for this individual to consider."""
    retells: str = ""
    """The ID of an account that was told, by this individual or passed on by someone else.
    Telling is an event and proves nothing, so it cannot bring claims."""
    withdraws: tuple[str, ...] = ()
    """IDs of goals to give up."""
    stays_local: bool = False
    """Never send this, or anything derived from it, to a cloud service."""
    channel: str = ""
    """Host contract: empty or sensory, evidence, or control. Not inferred from claims."""

    @property
    def ref(self) -> SourceRef:
        return SourceRef(self.source, self.source_id)

    @property
    def undoes(self) -> tuple[SourceRef, ...]:
        """Every earlier input that stops counting because of this one."""
        return (*self.corrects, *self.never_happened)


@dataclass(frozen=True)
class Observation:
    """One accepted input, as this instance received it."""

    id: str
    number: int
    """Arrival order within the instance."""
    step: int
    arrived_at: datetime
    about: datetime
    """The time its claims refer to."""
    input: Input


class IntakeOutcome(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    REJECTED = "rejected"


@dataclass(frozen=True)
class IntakeResult:
    """What became of one input. Rejected inputs are kept here in full."""

    step: int
    input: Input
    outcome: IntakeOutcome
    observation_id: str | None = None
    """The new observation, or for a duplicate the one already held."""
    reasons: tuple[str, ...] = ()


class BeliefKind(StrEnum):
    OBSERVED = "observed"
    TOLD = "told"


class BeliefStatus(StrEnum):
    HELD = "held"
    IN_QUESTION = "in question"
    """Sources disagree about the same moment, or a thought of its own casts doubt on it. The
    value already held stays until resolved."""
    UNSUPPORTED = "unsupported"
    """Everything behind it was corrected and nothing replaced it."""


class BeliefChange(StrEnum):
    FORMED = "formed"
    SUPPORT = "support changed"
    UPDATED = "updated"
    """Newer evidence. The earlier value may have been true in its time."""
    CORRECTED = "corrected"
    """The earlier evidence was wrong."""


@dataclass(frozen=True)
class Belief:
    """One revision of a belief. Later revisions are added beside it."""

    id: str
    revision: int
    topic: Topic
    value: ClaimValue | None
    status: BeliefStatus
    kind: BeliefKind | None
    support: tuple[frozenset[str], ...]
    """Sets of observation IDs. Any one set is enough to hold the belief."""
    against: tuple[str, ...]
    """Observations that disagree about the same moment."""
    change: BeliefChange
    because: str
    """The observation that caused this revision, or the thought that cast doubt on it."""
    step: int
    stays_local: bool = False
    """Inherited from any evidence it ever rested on, and never lost again."""


@dataclass(frozen=True)
class Unlike:
    """One time a pattern did not hold."""

    observation_id: str
    value: ClaimValue
    when: tuple[Claim, ...]
    """What was also so that time, and in none of the ordinary episodes."""


@dataclass(frozen=True)
class Pattern:
    """One revision of a general belief: what is usually so, resting on several episodes."""

    id: str
    revision: int
    topic: Topic
    value: ClaimValue
    status: BeliefStatus
    support: tuple[str, ...]
    unlike: tuple[Unlike, ...]
    set_aside: tuple[str, ...]
    """Episodes that were corrected. They count again if the correction is undone."""
    because: str
    step: int
    stays_local: bool = False


class GoalStatus(StrEnum):
    OPEN = "open"
    WAITING = "waiting"
    MET = "met"
    LAPSED = "lapsed"
    UNATTAINABLE = "unattainable"
    WITHDRAWN = "withdrawn"


ACTIVE_GOAL = frozenset({GoalStatus.OPEN, GoalStatus.WAITING})


@dataclass(frozen=True)
class Goal:
    """One revision of a goal."""

    id: str
    number: int
    revision: int
    request: GoalRequest
    origin: str
    """The observation that asked for it."""
    status: GoalStatus
    cause: str
    evidence: tuple[tuple[str, ...], ...]
    """For a closed goal, the records that closed it, one group for each condition."""
    occurrence: int
    """How many times it has come round again. Always 0 unless it repeats."""
    opened_at: datetime
    """When this occurrence began."""
    step: int


class DecisionKind(StrEnum):
    WAIT = "wait"
    ASK = "ask"
    REVISE = "revise"
    PROPOSE = "propose"


@dataclass(frozen=True)
class Candidate:
    goal_id: str
    kind: DecisionKind
    reason: str


@dataclass(frozen=True)
class Decision:
    """What the policy chose in one step, and everything it considered, in order."""

    kind: DecisionKind
    reason: str
    goal_id: str | None = None
    proposal_id: str | None = None
    candidates: tuple[Candidate, ...] = ()


class ProposalStatus(StrEnum):
    DRAFTED = "drafted"
    BLOCKED = "blocked"
    OFFERED = "offered"
    CLAIMED = "claimed"
    UNKNOWN = "unknown"
    DONE = "done"
    FAILED = "failed"
    REJECTED = "rejected"
    OBSOLETE = "obsolete"


REVISABLE = frozenset({ProposalStatus.DRAFTED, ProposalStatus.BLOCKED, ProposalStatus.OFFERED})
"""The host has not started, so the instance may still change its mind."""
PENDING = REVISABLE | {ProposalStatus.CLAIMED, ProposalStatus.UNKNOWN}


class CaughtBy(StrEnum):
    """What stopped a proposal that had gone stale. A safety net is not awareness."""

    COGNITION = "cognition"
    PROPAGATION = "propagation"
    FINAL_CHECK = "final check"


@dataclass(frozen=True)
class Reliance:
    """A belief exactly as it stood when a proposal was drafted."""

    belief_id: str
    revision: int
    topic: Topic
    value: ClaimValue | None
    status: BeliefStatus


@dataclass(frozen=True)
class Proposal:
    """One revision of a request to the host. Different content is a different proposal."""

    id: str
    number: int
    revision: int
    effect: Effect
    goal_id: str
    occurrence: int
    relies_on: tuple[Reliance, ...]
    needs_confirmed: tuple[str, ...]
    status: ProposalStatus
    reason: str
    step: int
    proposer: str
    thought_id: str = ""
    """The thought it came from, if it was the individual's own idea."""
    caught_by: CaughtBy | None = None
    authorized_by: str | None = None
    executor: str | None = None
    narrator: str | None = None
    """Who told the instance how it ended."""
    expect_by: datetime | None = None
    """Without a receipt by then, the outcome is unknown."""


class WorkStatus(StrEnum):
    WAITING = "waiting"
    BLOCKED = "blocked"
    """Not allowed to be sent as things are. It is checked again in every step."""
    SENT = "sent"
    ANSWERED = "answered"
    FAILED = "failed"
    STALE = "stale"
    """Answered after something it relied on had changed. Kept, and not used."""
    DROPPED = "dropped"


@dataclass(frozen=True)
class Choice:
    id: str
    means: str
    claim: Claim | None = None
    """What choosing this would claim. Services never see it."""


@dataclass(frozen=True)
class Question:
    """A question with a closed list of answers."""

    id: str
    ask: str
    choices: tuple[Choice, ...]


@dataclass(frozen=True)
class WorkRequest:
    """A question a module would like an inference service to answer."""

    role: str
    """The kind of service: "decide" picks from choices, "generate" writes text, "embed" turns
    text into numbers that can be compared."""
    prompt: str
    questions: tuple[Question, ...] = ()
    """For "decide" only. Each must be answered with one of its choices."""
    about: str = ""
    """The record it concerns. If that is a thought, the question ends with it."""
    includes: tuple[str, ...] = ()
    """Every other observation or goal whose contents are in the request. Beliefs belong in
    `relies_on`. Together with `about`, these decide whether it may leave the machine."""
    relies_on: tuple[Topic, ...] = ()
    deadline: datetime | None = None
    """Decides who goes first. Overdue work is still worth doing."""
    goes_first: bool = False
    """For reading new input, which comes before any other thinking."""


class AnswerOutcome(StrEnum):
    OK = "ok"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    MALFORMED = "malformed"
    FAILED = "failed"


@dataclass(frozen=True)
class Chosen:
    question: str
    choice: str
    confidence: float | None = None
    """From 0 to 1, if the service gives one."""


@dataclass(frozen=True)
class Answer:
    """What came back from a service, including when nothing usable did."""

    work_id: str
    outcome: AnswerOutcome
    text: str = ""
    chosen: tuple[Chosen, ...] = ()
    detail: str = ""
    """What went wrong."""
    numbers: tuple[float, ...] = ()
    """For "embed" only: where the text lies among others from the same model."""
    model: str = ""
    """The model the service says it used."""
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class AnswerResult:
    answer: Answer
    used: bool
    """Whether it was accepted as the answer to its question."""
    reason: str


@dataclass(frozen=True)
class Reading:
    """A module's understanding of one unread observation. No claims means nothing relevant."""

    observation_id: str
    claims: tuple[Claim, ...]


@dataclass(frozen=True)
class Unread:
    observation_id: str
    reason: str


@dataclass(frozen=True)
class Work:
    """One revision of a queued question."""

    id: str
    number: int
    revision: int
    request: WorkRequest
    requested_by: str
    relies_on: tuple[Reliance, ...]
    includes: tuple[str, ...]
    """Everything whose contents would be sent."""
    status: WorkStatus
    reason: str
    step: int
    at: datetime
    answer: Answer | None = None


class OpportunityReason(StrEnum):
    DUE = "due condition"
    WAITING_WORK = "waiting work"
    READY_TO_OFFER = "ready to offer"
    UNFINISHED = "unfinished thought"
    CURIOSITY = "curiosity"
    REFLECTION = "reflection"
    MAINTENANCE = "maintenance"
    WANDER = "wander"


SELF_CHOSEN = frozenset(
    {
        OpportunityReason.UNFINISHED,
        OpportunityReason.CURIOSITY,
        OpportunityReason.REFLECTION,
        OpportunityReason.MAINTENANCE,
        OpportunityReason.WANDER,
    }
)
"""Reasons that come from the individual itself. The others follow from what it has promised."""


@dataclass(frozen=True)
class Want:
    """Ask for time to think about something of one's own choosing."""

    reason: OpportunityReason
    about: str
    """The record it concerns, or nothing for a wander."""
    hopes_to: str
    wanted_from: datetime
    wanted_before: datetime | None = None
    effort: int = 1
    inference: int = 0
    cost_of_waiting: float = 0.0
    """From 0, any time will do, to 1."""


class OpportunityStatus(StrEnum):
    OPEN = "open"
    GRANTED = "granted"
    DEFERRED = "deferred"
    REFUSED = "refused"
    WITHDRAWN = "withdrawn"


@dataclass(frozen=True)
class OpportunityRequest:
    """One revision of "I would like to think again", which the host is free to refuse."""

    id: str
    number: int
    revision: int
    reason: OpportunityReason
    about: str
    """The record it concerns."""
    hopes_to: str
    wanted_from: datetime
    wanted_before: datetime | None
    effort: int
    inference: int
    wants_to_offer: bool
    status: OpportunityStatus
    step: int
    deferred_until: datetime | None = None
    could_offer: bool | None = None
    """Once granted, whether that opportunity allowed offers."""
    cost_of_waiting: float = 0.0
    asked_by: str = ""
    """The module that chose it, if the individual asked of its own accord."""

    @property
    def subject(self) -> tuple[str, str, datetime | None]:
        """At most one request is open for each subject."""
        is_timed = self.reason is OpportunityReason.DUE or self.reason in SELF_CHOSEN
        timed = self.wanted_from if is_timed else None
        return self.reason, self.about, timed


class ThoughtStatus(StrEnum):
    CANDIDATE = "candidate"
    ATTENDED = "attended"
    DELIBERATING = "deliberating"
    DORMANT = "dormant"
    SETTLED = "settled"
    DROPPED = "dropped"


LIVE_THOUGHT = frozenset(
    {
        ThoughtStatus.CANDIDATE,
        ThoughtStatus.ATTENDED,
        ThoughtStatus.DELIBERATING,
        ThoughtStatus.DORMANT,
    }
)


class StopCause(StrEnum):
    """Why a thought went quiet. Only `answered` says anything about truth."""

    ANSWERED = "answered"
    SCHEDULED = "scheduled"
    UNDEVELOPED = "not worked out"
    """It could help now, and nobody has said how."""
    NO_EVIDENCE = "blocked: evidence"
    NO_BUDGET = "blocked: budget"
    NO_PERMISSION = "blocked: permission"
    INTERRUPTED = "interrupted"
    DISPLACED = "displaced"
    AVOIDED = "avoided"
    ACCEPTED = "accepted"
    """At peace with it, without an answer."""
    OBSOLETE = "obsolete"
    UNFIT = "does not carry over"
    """An analogy that was examined and failed."""


@dataclass(frozen=True)
class Stop:
    """Ask to stop thinking about something for now. It can still come back."""

    thought_id: str
    cause: StopCause
    why: str


@dataclass(frozen=True)
class Develop:
    """Give a thought something that could be said or done about it."""

    thought_id: str
    suggests: Option
    why: str


@dataclass(frozen=True)
class TakeUp:
    """Ask to think about a dormant thought again, although nothing new has come."""

    thought_id: str
    why: str


@dataclass(frozen=True)
class Weight:
    """One reason to attend to a thought, or not to. Weights are never added up."""

    thought_id: str
    source: str
    """What kind of reason, such as "mood" or "need/finish"."""
    amount: float
    """From -1, turning away, to 1."""
    why: str


@dataclass(frozen=True)
class Attention:
    """How one thought did against the others in one step."""

    thought_id: str
    attended: bool
    why: str
    beat: tuple[str, ...]
    weights: tuple[Weight, ...]
    in_conflict: bool
    """Strong reasons both for and against. That is not the same as no reason."""


@dataclass(frozen=True)
class Thought:
    """One revision of an unfinished consideration. It is separate from any goal it serves."""

    id: str
    number: int
    revision: int
    request: ThoughtRequest
    formed_by: str
    formed_at: datetime
    status: ThoughtStatus
    why: str
    step: int
    at: datetime
    return_when: tuple[Condition, ...]
    stopped: StopCause | None = None
    because: str = ""
    """The record that ended or answered it, if one did."""
    cue: str = ""
    """What brought it back last."""
    came_back_by: str = ""
    """"condition" or "recall", or "itself" if it was taken up with nothing new."""
    returns: int = 0
    false_matches: int = 0
    """Returns in a row that had nothing to do with what it is for."""
    rests_until: datetime | None = None
    """Until then a loose match does not bring it back. A relevant one still does."""
    effort: int = 0
    stays_local: bool = False

    @property
    def origin(self) -> str:
        return self.request.about[0]


class PartFrom(StrEnum):
    """Where one part of a reconstructed account came from."""

    GIST = "gist"
    """What the episode itself came to."""
    USUAL = "what is usual"
    PRESENT = "present belief"
    TELLING = "an earlier telling"


@dataclass(frozen=True)
class Part:
    claim: Claim
    origin: PartFrom
    source: str
    """The record it was taken from."""
    filled_in: bool
    """The episode never said this."""


@dataclass(frozen=True)
class Account:
    """One revision of what an individual makes of an episode whose detail has faded.

    It is reconstructed, never evidence. What it is about stays the original episode.
    """

    id: str
    number: int
    revision: int
    episode: str
    parts: tuple[Part, ...]
    cue: str
    """What asked for it."""
    formed_by: str
    step: int
    at: datetime
    stays_local: bool = False


@dataclass(frozen=True)
class Reconstruct:
    """Ask for an account of an episode. The core labels each part by its source."""

    episode: str
    parts: tuple[tuple[Claim, str], ...]
    """Each claim with the ID of the record that says it."""
    cue: str


Change = Belief | Pattern | Goal | Proposal | Work | OpportunityRequest | Thought | Account


class Space(StrEnum):
    """Where in memory a record is held."""

    WORKING = "working"
    STAGED = "staged"
    """It matters and does not fit anywhere yet."""
    SETTLED = "settled"


@dataclass(frozen=True)
class Holding:
    """A place in memory. It points to a record and never copies it."""

    record_id: str
    space: Space
    since: datetime
    touched: datetime
    """When it was last used. Its strength fades from here."""
    why: str


class Disposition(StrEnum):
    CARRIED = "carried"
    """A named record states what this one contributed."""
    RELEASED = "released"
    """Judged not worth keeping."""
    DEFERRED = "deferred"
    """Nobody has judged it yet. It counts as backlog."""


@dataclass(frozen=True)
class Leaving:
    """Something the individual can no longer bring to mind. The audit still has it."""

    record_id: str
    disposition: Disposition
    reason: str
    carrier: str
    loses: tuple[str, ...]
    """What the carrier does not say."""
    at: datetime
    """When it faded, which may lie between two steps."""
    step: int


@dataclass(frozen=True)
class Hold:
    """Ask to hold a record in a space, or to use it again where it is."""

    record_id: str
    space: Space
    why: str
    leaves: Space | None = None
    """The space it moves out of. Only matters where a record can be in several."""


@dataclass(frozen=True)
class LetGo:
    """Ask to let a record leave memory. Without a carrier, it is released."""

    record_id: str
    reason: str
    carrier: str = ""


@dataclass(frozen=True)
class Generalize:
    """Ask to form or extend a pattern. Name every episode, also those that disagree."""

    topic: Topic
    value: ClaimValue
    episodes: tuple[str, ...]
    reason: str


MemoryRequest = Hold | LetGo | Generalize


@dataclass(frozen=True)
class Recall:
    """A module's suggestion that a record matters now."""

    record_id: str
    activation: float
    """How strongly it comes to mind, from 0 to 1. This says nothing about whether it is so.
    Down to -0.5 it weakens the record instead, because something that conflicts is in mind."""
    route: str
    """How it was found."""
    cue: str
    """The record that brought it up."""
    problem: str = ""
    """Why it could not be weighed properly, if so."""


@dataclass(frozen=True)
class Recalled:
    """One candidate for the decision context, and what became of it."""

    record_id: str
    activation: float
    routes: tuple[str, ...]
    cues: tuple[str, ...]
    evidence: int
    """How many different speakers stand behind it. Being recalled never changes this."""
    standing: str
    """"current", or how it stopped saying how things are."""
    included: bool
    left_out: str = ""
    """Why it is not in the decision context."""
    problem: str = ""
    """What could not be weighed about it."""


@dataclass(frozen=True)
class Lesson:
    """Ask to move a learned quantity."""

    quantity: str
    """A name the module declared, with any detail after a slash, such as habit/ask first."""
    toward: float
    episode: str
    """The observation that taught it."""
    rests_on: tuple[Topic, ...] = ()
    """Beliefs that made the episode mean what it did."""


@dataclass(frozen=True)
class Contribution:
    """What one episode did to one learned quantity."""

    quantity: str
    episode: str
    toward: float
    setting: str
    at: datetime
    rests_on: tuple[str, ...]
    corrected: bool = False
    """Something behind it was later corrected. It still counts unless withdrawn."""
    withdrawn: str = ""
    """Why it no longer counts, or nothing."""


@dataclass(frozen=True)
class Clock:
    """The three clocks. None of them is the machine's."""

    world: datetime | None
    last_observation: datetime | None
    steps: int
    """How much processing has actually happened."""


class Outcome(StrEnum):
    DONE = "done"
    FAILED = "failed"
    """Nothing took effect. Anything partial or uncertain is unknown."""
    REJECTED = "rejected"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Receipt:
    """What the host reports about a proposal."""

    proposal_id: str
    outcome: Outcome
    reported_by: str
    executor: str = ""
    evidence: str = ""


class ReceiptOutcome(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    REFUSED = "refused"


@dataclass(frozen=True)
class ReceiptResult:
    receipt: Receipt
    outcome: ReceiptOutcome
    reason: str = ""


@dataclass(frozen=True)
class ClaimResult:
    """The host may act only if granted is true."""

    granted: bool
    reason: str
    proposal: Proposal | None


@dataclass(frozen=True)
class Wake:
    """A timer or condition that came true, and what became of it. Each fires once."""

    trigger: str
    goal_id: str
    result: str
    unaided: bool | None = None
    """Whether the individual still had the goal in mind. None if no memory module is on."""
