"""recall.reconstruct: piecing together an episode whose detail has faded. Theory T8.

It starts from what the episode came to, keeps what it filled in when it last told the story,
and fills gaps with what is usual and what it believes now. So an account can drift and grow
sure of itself, while the episode stays as it was. Design: docs/memory.md, "Reconstruction".
"""

from collections.abc import Iterator

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import BeliefStatus, Claim, Observation, Reconstruct
from mcr.view import AccessibleView, RecordType


class Reconstruction:
    def __init__(self, setup: ModuleSetup) -> None:
        self._fills = int(setup.settings["fills"])

    def run(self, context: StepContext) -> None:
        view = context.view
        found = _asked_about(context)
        if found is None or not context.effort.spend(1):
            return
        episode, cue = found
        parts: dict = {}
        original = view.observation(episode)
        for claim in (original.input.claims or ()) if original else ():
            parts[claim.topic] = (claim, episode)
        known = len(parts)
        fillers = _fillers(view, parts) if original else ()
        for claim, source in (*_told(context, episode), *fillers):
            if original and len(parts) - known >= self._fills:
                break
            parts.setdefault(claim.topic, (claim, source))
        if parts:
            context.accounts.append(Reconstruct(episode, tuple(parts.values()), cue))
            observed = [claim.topic for claim, source in parts.values() if source == episode]
            inferred = [claim.topic for claim, source in parts.values() if source != episode]
            context.notes.append(
                {
                    "what": "reconstruction",
                    "episode": episode,
                    "observed": [f"{topic.subject}|{topic.attribute}" for topic in observed],
                    "inferred": [f"{topic.subject}|{topic.attribute}" for topic in inferred],
                    "gaps": [] if original else ["the original episode is out of reach"],
                }
            )

    def close(self) -> None:
        pass


def _asked_about(context: StepContext) -> tuple[str, str] | None:
    """The faded episode that something new brought up most strongly."""
    view = context.view
    new = {o.id for o in view.observations if o.step == context.step and view.as_told(o.id) is None}
    ranked = sorted(view.suggested, key=lambda r: (-r.activation, r.record_id))
    for recall in ranked:
        if recall.cue not in new or recall.record_id in new or recall.problem:
            continue
        told = view.as_told(recall.record_id)
        episode = told.episode if told else recall.record_id
        if view.has_lost_detail(episode) or (told and view.observation(episode) is None):
            return episode, recall.cue
    return None


def _told(context: StepContext, episode: str) -> Iterator[tuple[Claim, str]]:
    """What it said itself last time, however it came to say it."""
    view = context.view
    tellings: list[Observation] = [
        o
        for o in view.observations
        if o.input.source == context.instance_id
        and (account := view.as_told(o.id))
        and account.episode == episode
    ]
    for telling in reversed(tellings):
        account = view.as_told(telling.id)
        if account and not view.was_corrected(telling.id):
            yield from ((part.claim, telling.id) for part in account.parts)
            return


def _fillers(view: AccessibleView, parts: dict) -> list[tuple[Claim, str]]:
    """What else is usually or presently so of the same things."""
    subjects = {topic.subject for topic in parts}
    usual = [(Claim(*p.topic, p.value), p.id) for p in view.patterns]
    present = [
        (Claim(*b.topic, b.value), b.id)
        for b in view.beliefs
        if b.status is BeliefStatus.HELD and b.value is not None
    ]
    return [(c, id_) for c, id_ in (*usual, *present) if c.subject in subjects]


RECONSTRUCT = ModuleSpec(
    id="recall.reconstruct",
    version="1.0",
    phases=(Phase.RECALL,),
    build=Reconstruction,
    requires=frozenset({"recall"}),
    reads=frozenset(
        {
            RecordType.OBSERVATIONS,
            RecordType.BELIEFS,
            RecordType.PATTERNS,
            RecordType.RECALL,
            RecordType.ACCOUNTS,
        }
    ),
    settings={"fills": Setting(2, "How many gaps one account may fill with other knowledge")},
)
