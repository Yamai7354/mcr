"""The shared workshop: a side door that is open every day, except once."""

from datetime import timedelta

from host import at, profile, told

from mcr import BUILT_IN, Claim, Instance, RecordType, Topic, parse_profile, resolve

DOOR = Topic("side door", "state")
OPEN, LOCKED = Claim(*DOOR, "open"), Claim(*DOOR, "locked")
DELIVERIES = Claim("friday", "deliveries", True)
MODULES = ("memory.interstitial", "memory.consolidation", "memory.working")
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")
EVERYTHING = list(RecordType)


def morning(day: int, *claims: Claim, **more):
    """What Ana sees at the workshop on one morning. Day 0 is a Monday."""
    weekday = Claim("today", "weekday", DAYS[day % 7])
    time = at("09:00", 1) + timedelta(days=day)
    return told(
        "ana",
        f"day {day}",
        "09:00",
        weekday,
        *claims,
        captured_at=time,
        content="I tried the side door.",
        **more,
    )


def workdays(count: int) -> list:
    """The side door is open every day, except on the first Friday. The light is on twice."""
    days = [day for day in range(count) if day % 7 < 5 and (day % 7 != 4 or day == 4)]
    light = Claim("light", "state", "on")
    extra = {1: (light,), 4: (light, DELIVERIES)}
    return [morning(d, LOCKED if d == 4 else OPEN, *extra.get(d, ())) for d in days]


def live_through(instance: Instance, inputs) -> None:
    for item in inputs:
        instance.step(item.captured_at, [item])


def memory(**settings: object) -> str:
    return "\n".join(["[memory]", *(f"{k} = {v!r}".replace("'", '"') for k, v in settings.items())])


def start(*modules: str, **settings: object) -> Instance:
    text = profile(*(modules or MODULES), extra=memory(**settings))
    return Instance(resolve(parse_profile(text), BUILT_IN))
