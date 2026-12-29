"""perception.attention: which new observations are worth keeping in mind.

T1: an unattended detail can leave an impression without becoming a belief, and a later
cue can bring that detail back. Observations are never dropped from the audit.
Design: docs/modules.md Perception, docs/core.md Impressions, docs/memory.md Sensory.
"""

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.memory import topics_of
from mcr.modules.impulses import bias, focus
from mcr.records import ACTIVE_GOAL, Observation, Topic
from mcr.view import AccessibleView, RecordType

_STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "to",
        "for",
        "of",
        "in",
        "on",
        "is",
        "are",
        "was",
        "that",
        "this",
        "it",
        "be",
        "we",
        "you",
        "and",
        "or",
    }
)


class Attention:
    def __init__(self, setup: ModuleSetup) -> None:
        self._places = max(1, int(setup.settings["places"]))
        self._fade = float(setup.settings["impression_fade"])
        self._compete = bool(setup.settings["compete"])
        self._reserve = max(0, int(setup.settings["reserve"]))

    def run(self, context: StepContext) -> None:
        impressions: dict[str, dict] = context.state.setdefault("impressions", {})
        familiarity: dict[str, dict] = context.state.setdefault("familiarity", {})
        self._fade_impressions(impressions)
        marks: dict[str, str] = {}
        reattended: list[str] = []
        fresh = [o for o in context.view.observations if o.step == context.step]
        pending = [
            o
            for o in context.view.observations
            if context.view.sensory_mark(o.id) == "pending" and o.step != context.step
        ]
        given_pressure = context.given.get("pressure")
        pressure = given_pressure if isinstance(given_pressure, dict) else {}
        ranked = sorted(
            [*pending, *fresh],
            key=lambda o: (-self._score(context, o, familiarity, pressure), o.number),
        )
        sleep = context.given.get("sleep", {})
        places = int(self._places * sleep.get("working_fraction", 1))
        if sleep.get("rebound"):
            places += self._reserve  # A one-step waking rebound, not new authority.
        taken = 0
        deferred: list[str] = []
        for observation in ranked:
            protected = bool(
                observation.input.corrects
                or observation.input.never_happened
                or observation.input.interprets
                or observation.input.channel in {"evidence", "control"}
            )
            if not context.effort.spend(1):
                if context.view.sensory_mark(observation.id) in {"pending", ""} and (
                    context.view.sensory_mark(observation.id) == "pending"
                    or observation.step != context.step
                ):
                    marks[observation.id] = "pending"
                    context.notes.append(
                        {
                            "what": "pending",
                            "observation": observation.id,
                            "because": "effort ran out before attention",
                        }
                    )
                    continue
                if context.view.sensory_mark(observation.id) == "pending" or (
                    not context.view.attention_mark(observation.id)
                    and observation.id in {o.id for o in pending}
                ):
                    marks[observation.id] = "pending"
                    continue
                marks[observation.id] = "unattended"
                self._impress(impressions, observation)
                continue
            why = self._why(context, observation, impressions)
            score = self._score(context, observation, familiarity, pressure)
            changed = self._changed(observation, familiarity)
            slots = places + (self._reserve if protected else 0)
            wins = taken < slots and (
                protected
                or (self._compete and (score > 0 or changed or bool(why)))
                or (not self._compete and bool(why))
            )
            if wins:
                marks[observation.id] = "attended"
                taken += 1
                recovered = self._recover(context.view, observation, impressions)
                reattended.extend(recovered)
                self._learn(familiarity, observation)
                context.notes.append(
                    {
                        "what": "attended",
                        "observation": observation.id,
                        "because": why or "it won the competition for attention",
                        "score": score,
                    }
                )
            else:
                marks[observation.id] = "unattended"
                self._impress(impressions, observation)
                self._learn(familiarity, observation)
                deferred.append(observation.id)
                context.notes.append(
                    {
                        "what": "unattended",
                        "observation": observation.id,
                        "because": why or "nothing current needed it",
                        "score": score,
                    }
                )
        if deferred:
            context.notes.append(
                {"what": "deferred", "observations": deferred, "because": "places were taken"}
            )
        context.provided["attention"] = {
            "marks": marks,
            "reattended": tuple(dict.fromkeys(reattended)),
        }

    def close(self) -> None:
        pass

    def _score(
        self,
        context: StepContext,
        observation: Observation,
        familiarity: dict[str, dict] | None = None,
        pressure: dict | None = None,
    ) -> float:
        familiarity = familiarity or {}
        pressure = pressure or {}
        score = 2 if self._why(context, observation, {}) else 0
        tokens = _tokens(observation.input.content)
        known = familiarity.get(_signature(observation), {})
        repeats = int(known.get("count", 0))
        if repeats >= 2 and not self._changed(observation, familiarity):
            score -= min(2, repeats - 1)
        if self._changed(observation, familiarity):
            score += 2
        env = float((pressure.get("environmental") or {}).get("value", 0) or 0)
        cog = float((pressure.get("cognitive") or {}).get("value", 0) or 0)
        if env or cog:
            score += 1 if tokens else 0
        impulses = [
            i
            for i in context.given.get("impulses", [])
            if context.view.observation(i["cue"]) is not None
            and not context.view.was_corrected(i["cue"])
        ]
        score += 4 * bias(
            impulses,
            "perceptual",
            observation.id,
            focus(observation.input.content)
            | {c.subject.casefold() for c in observation.input.claims or ()},
        )
        return score

    def _changed(self, observation: Observation, familiarity: dict[str, dict]) -> bool:
        known = familiarity.get(_signature(observation))
        if not known:
            return True
        return set(known.get("tokens", ())) != _tokens(observation.input.content)

    def _learn(self, familiarity: dict[str, dict], observation: Observation) -> None:
        key = _signature(observation)
        known = familiarity.get(key, {"count": 0, "tokens": []})
        familiarity[key] = {
            "count": int(known.get("count", 0)) + 1,
            "tokens": sorted(_tokens(observation.input.content)),
            "step": observation.step,
        }

    def _why(
        self, context: StepContext, observation: Observation, impressions: dict[str, dict]
    ) -> str:
        view = context.view
        item = observation.input
        if item.corrects or item.never_happened or item.interprets:
            return "it corrects or reads earlier words"
        if item.source == context.instance_id:
            return "the individual observed it"
        topics = _topics(observation)
        goals = [goal for goal in view.goals if goal.status in ACTIVE_GOAL]
        goal_topics = {claim.topic for goal in goals for claim in topics_of(goal)}
        if topics & goal_topics:
            return "it bears on an open goal"
        subjects = {topic.subject.casefold() for topic in goal_topics}
        text = item.content.casefold()
        if any(subject and subject in text for subject in subjects):
            return "it names something an open goal is about"
        believed = {belief.topic for belief in view.beliefs if belief.because != observation.id}
        if topics & believed:
            return "it bears on a current belief"
        if self._recover(view, observation, impressions):
            return "a later cue matched an earlier impression"
        return ""

    def _recover(
        self, view: AccessibleView, observation: Observation, impressions: dict[str, dict]
    ) -> list[str]:
        tokens = _tokens(observation.input.content)
        topics = {f"{t.subject}|{t.attribute}" for t in _topics(observation)}
        found = []
        for observation_id, impression in impressions.items():
            if observation_id == observation.id:
                continue
            if impression.get("strength", 0) < 0.2:
                continue
            shared_tokens = tokens & set(impression.get("tokens", ()))
            shared_topics = topics & set(impression.get("topics", ()))
            if shared_tokens or shared_topics:
                found.append(observation_id)
        return found

    def _impress(self, impressions: dict[str, dict], observation: Observation) -> None:
        impressions[observation.id] = {
            "topics": [f"{t.subject}|{t.attribute}" for t in _topics(observation)],
            "tokens": sorted(_tokens(observation.input.content)),
            "strength": 1.0,
            "step": observation.step,
        }

    def _fade_impressions(self, impressions: dict[str, dict]) -> None:
        gone = []
        for observation_id, impression in impressions.items():
            impression["strength"] = float(impression.get("strength", 1.0)) * self._fade
            if impression["strength"] < 0.05:
                gone.append(observation_id)
        for observation_id in gone:
            del impressions[observation_id]


def _topics(observation: Observation) -> set[Topic]:
    return {claim.topic for claim in observation.input.claims or ()}


def _tokens(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return {word for word in cleaned.split() if word not in _STOP}


def _signature(observation: Observation) -> str:
    return f"{observation.input.source}|{observation.input.content.casefold().strip()}"


ATTENTION = ModuleSpec(
    id="perception.attention",
    version="1.0",
    phases=(Phase.PERCEIVE,),
    build=Attention,
    provides=frozenset({"attention"}),
    uses=frozenset({"pressure", "sleep"}),
    uses_previous=frozenset({"impulses"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.BELIEFS, RecordType.GOALS}),
    settings={
        "places": Setting(5, "How many new observations can be attended in one step"),
        "impression_fade": Setting(0.85, "How much of an unattended impression remains each step"),
        "compete": Setting(False, "Compete by score instead of a fixed admission rule"),
        "reserve": Setting(1, "Protected places kept for correction and control"),
    },
)
