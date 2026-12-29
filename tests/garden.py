"""A story about one idea: Rae and an instance work out how to water a garden."""

from collections.abc import Iterable
from datetime import datetime, timedelta

from host import at, profile

from mcr import (
    BUILT_IN,
    Claim,
    Effect,
    Goal,
    GoalRequest,
    Input,
    Instance,
    Mentions,
    Option,
    Thought,
    ThoughtForm,
    ThoughtRequest,
    parse_profile,
    resolve,
)

UNSOLVED = Claim("watering", "method", "undecided")
SOLVED = Claim("watering", "method", "drip hose")
ASKED = Claim("watering", "asked about", True)
GROWING = Claim("garden", "is watered", True)
IDEA = Effect("say", "What if we copied the leaking barrel?", affects="rae")
DESIGN = GoalRequest("help design the watering system", done_when=(GROWING,))
SLOW_DRIP = ThoughtRequest(
    ThoughtForm.ASSOCIATION,
    says="The leaking barrel drips slowly all day",
    goal_id="ana/g1",
    suggests=Option(IDEA, relies_on=(UNSOLVED,)),
    return_when=(Mentions("water"), Mentions("rain")),
)

START = at("09:00")


def said(source: str, number: str, now: datetime, content: str, *claims: Claim, **more) -> Input:
    return Input(
        actor="ana",
        source=source,
        source_id=number,
        scope="garden",
        captured_at=now,
        content=content,
        claims=claims,
        **more,
    )


def start(*modules: str, extra: str = "", instance: Iterable[str] = ()) -> Instance:
    text = profile(*modules, extra=extra, instance=instance)
    return Instance(resolve(parse_profile(text), BUILT_IN))


def brainstorm(ana: Instance, idea: ThoughtRequest = SLOW_DRIP, goal: GoalRequest = DESIGN):
    """Rae sets the goal, and the idea comes up a little later. It is parked at once."""
    ana.step(START, [said("rae", "r1", START, "Help me design this", UNSOLVED, goals=(goal,))])
    later = START + timedelta(minutes=5)
    words = "This barrel leaks a drop at a time"
    return ana.step(later, [said("rae", "r2", later, words, thoughts=(idea,))])


def ask(ana: Instance, now: datetime, number: str = "r3", **step):
    """The cue that matters."""
    return ana.step(now, [said("rae", number, now, "How do we water it slowly?", ASKED)], **step)


def wedding(ana: Instance, now: datetime, number: str = "w1", **step):
    """A cue that only shares a word."""
    words = "It's meant to rain on my sister's wedding"
    return ana.step(now, [said("rae", number, now, words)], **step)


def thought(ana: Instance, id_: str = "ana/t1") -> Thought:
    return [t for t in ana.audit.thoughts if t.id == id_][-1]


def path(ana: Instance, id_: str = "ana/t1") -> list[str]:
    return [t.status.value for t in ana.audit.thoughts if t.id == id_]


def goal(ana: Instance, id_: str = "ana/g1") -> Goal:
    return [g for g in ana.audit.goals if g.id == id_][-1]
