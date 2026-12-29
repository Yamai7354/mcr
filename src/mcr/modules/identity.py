"""Private, structured practice episodes. The host reports attempts, never inferred successes."""

from datetime import timedelta

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.learning import Development
from mcr.records import Lesson
from mcr.view import RecordType

MOVES = ("ask", "test")
READ = frozenset({RecordType.OBSERVATIONS})


def incidents(c: StepContext):
    for o in c.view.observations:
        if o.step != c.step or c.view.was_corrected(o.id):
            continue
        by_subject = {}
        for claim in o.input.claims or ():
            if not claim.tentative:
                by_subject.setdefault(claim.subject, {})[claim.attribute] = claim.value
        for key, data in by_subject.items():
            yield o, key, data


def score(c: StepContext, key: str, default: float = 0.0) -> float:
    q = c.learned.get(key)
    return q.value if q else default


def support(c: StepContext, key: str) -> list[str]:
    q = c.learned.get(key)
    return [i.episode for i in q.contributions if not i.withdrawn] if q else []


class Identity:
    def __init__(self, setup: ModuleSetup) -> None:
        self.settings = dict(setup.settings)
        self.learning = setup.learning
        if not -1 <= self.settings.get("ask_bias", 0) <= 1:
            raise ValueError("ask_bias must lie between -1 and 1")

    def close(self) -> None:
        pass


class Others(Identity):
    def run(self, c: StepContext) -> None:
        for o, key, data in incidents(c):
            if "keeps promises" in data and type(data["keeps promises"]) is bool:
                c.lessons.append(Lesson("caution/" + key, float(not data["keeps promises"]), o.id))
            if o.input.source == c.instance_id and isinstance(data.get("told"), str):
                c.state.setdefault("access", {})[key] = [data["told"], o.id]
        c.provided["audience"] = {k.removeprefix("caution/"): v.value for k, v in c.learned.items()}
        c.provided["informed"] = {
            k: v[0]
            for k, v in c.state.get("access", {}).items()
            if c.view.observation(v[1]) and not c.view.was_corrected(v[1])
        }


class Dispositions(Identity):
    def run(self, c: StepContext) -> None:
        c.state["seed"] = self.settings
        if c.phase == Phase.APPRAISE:
            c.provided["inclination"] = self.settings["ask_bias"] + score(c, "offset")
            return
        if not self.learning:
            return
        for o, _key, d in incidents(c):
            if (
                o.input.source != c.instance_id
                or d.get("move") not in MOVES
                or d.get("success") is not True
            ):
                continue
            person = d.get("audience")
            if not isinstance(person, str) or not person:
                continue
            history = c.state.setdefault("contexts", {})
            for dimension, value in (("people", person), ("settings", o.input.scope)):
                witnesses = history.setdefault(dimension, {})
                if len(witnesses) < 2:
                    witnesses.setdefault(value, o.id)
            if len(history["people"]) >= 2 and len(history["settings"]) >= 2:
                c.lessons.append(Lesson("offset", 0.25 if d["move"] == "ask" else -0.25, o.id))


class SelfView(Identity):
    def run(self, c: StepContext) -> None:
        c.state["ideal"] = self.settings["ideal"]
        for o, key, d in incidents(c):
            if o.input.source != c.instance_id:
                if key == c.instance_id and type(d.get("rating")) is bool:
                    c.state.setdefault("reflected", {})[o.input.source] = [key, d["rating"], o.id]
                continue
            if type(d.get("success")) is bool and isinstance(d.get("task"), str):
                c.state.setdefault("record", []).append([key, d.get("move"), d["success"], o.id])
                task = d.get("task")
                if isinstance(task, str):
                    target = float(d["success"])
                    if d.get("self_selected") is True:
                        target = (target + score(c, "ability/" + task, 0.5)) / 2
                    c.lessons.append(Lesson("ability/" + task, target, o.id))
        c.provided["self_estimate"] = {
            k.removeprefix("ability/"): v.value for k, v in c.learned.items()
        }


class Attempts(Identity):
    def run(self, c: StepContext) -> None:
        pending = c.state.setdefault("pending", {})
        for key, plan in list(pending.items()):
            if c.view.was_corrected(plan["origin"]):
                del pending[key]
        if c.phase == Phase.SELECT:
            c.provided[self.capability] = {p["origin"]: self.hint(p) for p in pending.values()}
        for o, key, d in incidents(c):
            if o.input.source != c.instance_id:
                continue
            task = d.get("task")
            if c.phase == Phase.SELECT:
                if isinstance(task, str) and task and "success" not in d and key not in pending:
                    choice = self.choose(c, key, task, d)
                    if choice:
                        pending[key] = dict(choice, task=task, step=c.step, origin=o.id)
                        c.provided[self.capability][o.id] = self.hint(choice)
                        c.notes.append(dict(pending[key], attempt=key))
            elif key in pending and type(d.get("success")) is bool:
                plan = pending[key]
                if plan["step"] < c.step and task == plan["task"]:
                    self.finish(c, key, plan, o, d)
                    del pending[key]


class Style(Attempts):
    capability = "first_move"

    def hint(self, plan):
        return plan["move"], plan["tone"]

    def choose(self, c, key, task, d):
        audience = d.get("audience")
        if not isinstance(audience, str):
            audience = ""
        habit = "habit/" + task
        value = score(c, habit)
        cost = 1 if abs(value) >= 0.5 else 2
        if not c.effort.spend(cost):
            return None
        cautious = c.given.get("audience", {}).get(audience, 0) >= 0.5
        informed = c.given.get("informed", {}).get(key) == audience and bool(audience)
        move = (
            "test"
            if informed or cautious
            else ("ask" if value + c.given.get("inclination", 0) >= 0 else "test")
        )
        # A practiced first response bypasses comparison unless a cue brings the other
        # candidate to mind. Keep the exclusion reason distinct from omission.
        candidates = (
            list(MOVES) if cost == 2 or d.get("nudge") in MOVES or informed or cautious else [move]
        )
        reason = "already informed" if informed else "caution" if cautious else "habit and seed"
        return dict(
            move=move,
            candidates=candidates,
            rejected={other: reason for other in candidates if other != move},
            episodes=support(c, habit),
            cost=cost,
            tone="formal" if audience else "neutral",
            cautious=cautious,
            informed=informed,
        )

    def finish(self, c, key, plan, o, d):
        actual = d.get("move")
        c.notes.append(dict(attempt=key, chosen=plan["move"], actual=actual, success=d["success"]))
        if actual in MOVES:
            toward = 1.0 if (actual == "ask") == d["success"] else -1.0
            c.lessons.append(Lesson("habit/" + plan["task"], toward, o.id))


class Metacognition(Attempts):
    capability = "compensation"

    def hint(self, plan):
        return bool(plan["aid"])

    def choose(self, c, key, task, d):
        predicted = c.given.get("self_estimate", {}).get(task, 0.5)
        return dict(
            prediction=predicted,
            aid=d.get("aid") if predicted < 0.5 and isinstance(d.get("aid"), str) else "",
        )

    def finish(self, c, key, plan, o, d):
        compensated = bool(plan["aid"]) and d.get("used") == plan["aid"]
        c.notes.append(
            dict(
                attempt=key,
                prediction=plan["prediction"],
                actual=d["success"],
                error=float(d["success"]) - plan["prediction"],
                compensated=compensated,
            )
        )


def module(name, build, phases, **kw):
    return ModuleSpec("identity." + name, "1.0", phases, build, reads=READ, **kw)


IDENTITY = [
    module(
        "others",
        Others,
        (Phase.APPRAISE,),
        provides=frozenset({"audience", "informed"}),
        develops={"caution": Development(rate=0.35)},
    ),
    module(
        "dispositions",
        Dispositions,
        (Phase.APPRAISE, Phase.MAINTAIN),
        provides=frozenset({"inclination"}),
        settings={
            "ask_bias": Setting(0.0, "Starting preference for asking before testing"),
            "hexaco": Setting("", "Fixed author supplied seed"),
        },
        develops={
            "offset": Development(rate=0.04, low=-0.25, high=0.25, half_life=timedelta(days=365))
        },
    ),
    module(
        "self",
        SelfView,
        (Phase.SELECT,),
        provides=frozenset({"self_estimate"}),
        settings={"ideal": Setting("", "Optional aspiration")},
        develops={"ability": Development(start=0.5, rate=0.12)},
    ),
    module(
        "style",
        Style,
        (Phase.SELECT, Phase.MAINTAIN),
        provides=frozenset({"first_move"}),
        uses=frozenset({"inclination", "audience", "informed"}),
        develops={"habit": Development(low=-1, rate=0.35)},
    ),
    module(
        "metacognition",
        Metacognition,
        (Phase.SELECT, Phase.MAINTAIN),
        requires=frozenset({"self_estimate"}),
        provides=frozenset({"compensation"}),
    ),
]
