"""perception.segments: episode boundaries in the incoming stream.

T1: experience is segmented at more than one scale. A chat turn is not automatically
an episode. Boundaries follow scope, speaker, a time gap, or a change in attended topics.
Design: docs/modules.md Perception, .research/brain-memory.md event boundaries.
"""

from datetime import datetime, timedelta

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import Observation
from mcr.view import RecordType


class Segments:
    def __init__(self, setup: ModuleSetup) -> None:
        self._gap = timedelta(minutes=float(setup.settings["gap_minutes"]))
        self._keep = max(1, int(setup.settings["keep"]))

    def run(self, context: StepContext) -> None:
        episodes: list[dict] = context.state.setdefault("episodes", [])
        marks = {}
        attention = context.given.get("attention")
        if isinstance(attention, dict):
            marks = dict(attention.get("marks") or {})
        prior = dict(context.state.get("prior_attention") or {})
        last_arrival = context.state.get("last_arrival")
        fresh = [o for o in context.view.observations if o.step == context.step]
        for observation in fresh:
            if not context.effort.spend(1):
                return
            current = episodes[-1] if episodes else None
            reason = self._boundary(current, observation, marks, prior, last_arrival)
            if current is None or reason:
                number = int(context.state.get("next_id", 1))
                context.state["next_id"] = number + 1
                episode = {
                    "id": f"e{number}",
                    "members": [observation.id],
                    "scope": observation.input.scope,
                    "source": observation.input.source,
                    "started": observation.arrived_at.isoformat(),
                    "last_arrival": observation.arrived_at.isoformat(),
                    "topics": sorted(_topic_keys(observation)),
                    "reason": reason or "the first observation",
                    "attention": marks.get(observation.id, prior.get(observation.id, "")),
                }
                episodes.append(episode)
                context.notes.append(
                    {
                        "what": "episode",
                        "id": episode["id"],
                        "observation": observation.id,
                        "because": episode["reason"],
                    }
                )
            else:
                current["members"].append(observation.id)
                current["last_arrival"] = observation.arrived_at.isoformat()
                current["topics"] = sorted(
                    set(current.get("topics", ())) | _topic_keys(observation)
                )
                current["attention"] = marks.get(
                    observation.id, current.get("attention", "attended")
                )
            last_arrival = observation.arrived_at.isoformat()
            prior[observation.id] = marks.get(
                observation.id, context.view.attention_mark(observation.id) or "attended"
            )
        context.state["last_arrival"] = last_arrival
        context.state["prior_attention"] = prior
        if len(episodes) > self._keep:
            dropped = episodes[: len(episodes) - self._keep]
            kept = list(context.state.get("dropped") or [])
            kept.extend(
                {"id": episode["id"], "members": list(episode["members"])} for episode in dropped
            )
            context.state["dropped"] = kept
            del episodes[: len(episodes) - self._keep]
        context.provided["segments"] = tuple(
            {"id": episode["id"], "members": tuple(episode["members"]), "reason": episode["reason"]}
            for episode in episodes
        )

    def close(self) -> None:
        pass

    def _boundary(
        self,
        current: dict | None,
        observation: Observation,
        marks: dict[str, str],
        prior: dict[str, str],
        last_arrival: str | None,
    ) -> str:
        if current is None:
            return ""
        item = observation.input
        if item.scope != current.get("scope"):
            return "the scope changed"
        if item.source != current.get("source"):
            return "the speaker changed"
        previous_time = current.get("last_arrival") or last_arrival or current.get("started")
        started = datetime.fromisoformat(previous_time)
        if observation.arrived_at - started >= self._gap:
            return "enough time passed"
        attended_now = marks.get(observation.id, "attended") == "attended"
        previous = current["members"][-1]
        previous_mark = marks.get(previous) or prior.get(previous) or current.get("attention")
        attended_before = (previous_mark or "attended") == "attended"
        if attended_now != attended_before:
            return "attention shifted"
        now_topics = _topic_keys(observation)
        old_topics = set(current.get("topics", ()))
        if now_topics and old_topics and now_topics.isdisjoint(old_topics):
            return "the topic changed"
        return ""


def _topic_keys(observation: Observation) -> set[str]:
    return {f"{claim.subject}|{claim.attribute}" for claim in observation.input.claims or ()}


SEGMENTS = ModuleSpec(
    id="perception.segments",
    version="1.1",
    phases=(Phase.PERCEIVE,),
    build=Segments,
    provides=frozenset({"segments"}),
    uses=frozenset({"attention"}),
    reads=frozenset({RecordType.OBSERVATIONS}),
    settings={
        "gap_minutes": Setting(30.0, "A pause at least this long starts a new episode"),
        "keep": Setting(40, "How many recent episodes stay in the rolling index"),
    },
)
