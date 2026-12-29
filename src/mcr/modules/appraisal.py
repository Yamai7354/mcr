"""thinking.appraisal: what a thought is worth right now, by rule. Design: docs/cognition.md.

It keeps significance, direction, control and the cost of waiting apart. It also carries a
short-lived mood, and the pull that an unfinished thought exerts. Losing that pull lets a
thought settle as accepted. It says nothing about whether the matter is solved.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.passive import fade
from mcr.records import (
    ACTIVE_GOAL,
    BeliefStatus,
    Goal,
    ProposalStatus,
    Stop,
    StopCause,
    Thought,
    ThoughtForm,
    ThoughtRequest,
    Weight,
)
from mcr.thoughts import is_waiting
from mcr.view import AccessibleView, RecordType

_SOON = timedelta(days=1)
_WENT_WRONG = (ProposalStatus.FAILED, ProposalStatus.REJECTED)


@dataclass(frozen=True)
class Appraisal:
    significance: float
    """How much is at stake, from 0 to 1."""
    direction: float
    """From -1, bad news, to 1, good news."""
    control: float
    """How much the individual could do about it, from 0 to 1."""
    cost_of_waiting: float


class Appraiser:
    def __init__(self, setup: ModuleSetup) -> None:
        settings = setup.settings
        self._mood_lasts = timedelta(hours=float(settings["mood_half_life_hours"]))
        self._mood_counts = float(settings["mood_counts"])
        self._pull_lasts = timedelta(days=float(settings["pull_half_life_days"]))
        self._relief = float(settings["relief"])
        self._accepts_below = float(settings["accepts_below"])
        self._turns_away_from = float(settings["turns_away_from"])

    def run(self, context: StepContext) -> None:
        self._examine_tensions(context)
        state = context.state
        elapsed = context.now - datetime.fromisoformat(state.get("at", context.now.isoformat()))
        mood = fade(state.get("mood", 0.0), elapsed, self._mood_lasts)
        waiting = [t for t in context.view.thoughts if is_waiting(t)]
        appraised: dict[str, Appraisal] = {}
        for thought in waiting:
            if not context.effort.spend(1):
                break
            appraisal = _appraise(context.view, thought, context.now)
            appraised[thought.id] = appraisal
            pull = self._pull(context, thought, appraisal)
            context.notes.append(
                {
                    "what": "appraised",
                    "thought": thought.id,
                    **asdict(appraisal),
                    "pull": round(pull, 3),
                    "mood": round(mood, 3),
                    "by": "rules",
                }
            )
            if self._stops(context, thought, appraisal, pull):
                continue
            self._weigh(context, thought, appraisal, mood)
        for appraisal in appraised.values():
            mood += (appraisal.direction - mood) * appraisal.significance * 0.3
        state["mood"], state["at"] = mood, context.now.isoformat()

    def _examine_tensions(self, context: StepContext) -> None:
        """T7: field tensions are for thinking to examine. They are not evidence."""
        field = context.given.get("field")
        tensions = tuple(getattr(field, "tensions", ()) or ())
        if not tensions:
            return
        seen = context.state.setdefault("tensions", [])
        for pair in tensions:
            if not context.effort.spend(1):
                return
            key = "|".join(sorted(pair))
            if key in seen:
                continue
            first, second = pair[0], pair[1]
            if context.view.observation(first) is None or context.view.observation(second) is None:
                continue
            seen.append(key)
            context.thoughts.append(
                ThoughtRequest(
                    ThoughtForm.ASSOCIATION,
                    about=(first, second),
                    says="these two records conflict",
                    imagined=True,
                )
            )
            context.notes.append(
                {
                    "what": "tension",
                    "records": [first, second],
                    "because": "the field reported a conflict",
                }
            )
        del seen[:-40]

    def close(self) -> None:
        pass

    def _pull(self, context: StepContext, thought: Thought, appraisal: Appraisal) -> float:
        """How strongly it asks to be thought about.

        An explanation eases it, true or not. Anything else that brings it back renews it.
        """
        pulls: dict[str, list] = context.state.setdefault("pulls", {})
        now = context.now.isoformat()
        start = [appraisal.significance, now, [], thought.returns]
        value, since, eased_by, returns = pulls.get(thought.id, start)
        value = fade(value, context.now - datetime.fromisoformat(since), self._pull_lasts)
        explanations = _explanations(context.view, thought)
        if thought.returns > returns and thought.cue not in explanations:
            value = max(value, appraisal.significance)
        for id_ in explanations:
            if id_ not in eased_by:
                eased_by = [*eased_by, id_]
                value *= 1 - self._relief
        pulls[thought.id] = [value, now, eased_by, thought.returns]
        return value

    def _stops(
        self, context: StepContext, thought: Thought, appraisal: Appraisal, pull: float
    ) -> bool:
        unpleasant = -appraisal.direction * appraisal.significance * (1 - appraisal.control)
        if pull < self._accepts_below and appraisal.control < 1:
            stop = Stop(thought.id, StopCause.ACCEPTED, "the pull to keep thinking is gone")
        elif unpleasant >= self._turns_away_from and appraisal.cost_of_waiting < 1:
            stop = Stop(thought.id, StopCause.AVOIDED, "unpleasant, and out of its hands")
        else:
            return False
        context.thoughts.append(stop)
        return True

    def _weigh(
        self, context: StepContext, thought: Thought, appraisal: Appraisal, mood: float
    ) -> None:
        reasons = [("appraisal", appraisal.significance, "what is at stake")]
        if appraisal.cost_of_waiting:
            reasons.append(("urgency", appraisal.cost_of_waiting, "waiting has a cost"))
        if appraisal.direction < 0:
            amount = appraisal.direction * (1 - appraisal.control)
            reasons.append(("unpleasantness", amount, "bad news it can do little about"))
        shift = mood * appraisal.direction * self._mood_counts
        if shift:
            fits = "fits" if shift > 0 else "does not fit"
            reasons.append(("mood", shift, f"it {fits} the present mood"))
        context.weights.extend(Weight(thought.id, *reason) for reason in reasons if reason[1])


def _appraise(view: AccessibleView, thought: Thought, now: datetime) -> Appraisal:
    goal = _goal(view, thought)
    importance = max(0, goal.request.importance) if goal else 0
    expires_at = goal.request.expires_at if goal else None
    waiting = 1 - max(timedelta(), expires_at - now) / _SOON if expires_at else 0.0
    asks, suggests = thought.request.asks, thought.request.suggests
    belief = view.belief(asks) if asks else None
    doubtful = belief is not None and belief.status is BeliefStatus.IN_QUESTION
    went_wrong = goal is not None and any(
        p.goal_id == goal.id and p.status in _WENT_WRONG for p in view.proposals
    )
    if doubtful or went_wrong:
        direction = -0.5 if goal is None else -1.0
    else:
        direction = 0.5 if suggests else 0.0
    if suggests:
        control = 1.0
    else:
        control = 0.5 if goal and goal.request.options else 0.0
    return Appraisal(
        significance=(1 + importance) / (2 + importance) if goal else 0.3,
        direction=direction,
        control=control,
        cost_of_waiting=round(max(0.0, waiting), 3),
    )


def _explanations(view: AccessibleView, thought: Thought) -> list[str]:
    """What somebody said might be the answer. A guess settles no question, but it soothes."""
    asks = thought.request.asks
    return [
        o.id
        for o in view.observations
        if asks and any(c.topic == asks and c.tentative for c in o.input.claims or ())
    ]


def _goal(view: AccessibleView, thought: Thought) -> Goal | None:
    return next(
        (g for g in view.goals if g.id == thought.request.goal_id and g.status in ACTIVE_GOAL),
        None,
    )


APPRAISAL = ModuleSpec(
    id="thinking.appraisal",
    version="1.1",
    phases=(Phase.APPRAISE,),
    build=Appraiser,
    uses=frozenset({"field"}),
    reads=frozenset(
        {
            RecordType.THOUGHTS,
            RecordType.GOALS,
            RecordType.BELIEFS,
            RecordType.OBSERVATIONS,
            RecordType.PROPOSALS,
        }
    ),
    settings={
        "mood_half_life_hours": Setting(2.0, "How fast mood returns to its resting level"),
        "mood_counts": Setting(0.3, "The most that mood can shift what gets attention"),
        "pull_half_life_days": Setting(14.0, "How fast an unfinished thought loses its pull"),
        "relief": Setting(0.6, "How much of the pull one offered explanation takes away"),
        "accepts_below": Setting(0.25, "Pull below which a thought is accepted unanswered"),
        "turns_away_from": Setting(0.9, "How unpleasant a thought must be to be avoided"),
    },
)
