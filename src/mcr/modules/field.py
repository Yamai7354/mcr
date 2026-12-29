"""How experiences relate before anyone has put it into words. Design: docs/memory.md.

Points are observations. Shared words give no coordinates, so where a point lies is how close
it is to the others, or a place laid out from that. Being alike only nominates a pair for
comparison.
Nothing here can create a belief or count as evidence.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from itertools import combinations
from typing import Any

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.field_weighted import (
    decay_waves,
    inhibit,
    layer_params,
    nucleate,
    reify,
    traverse,
)
from mcr.field_weighted import key as weighted_key
from mcr.field_weighted import record as weighted_record
from mcr.learning import Development
from mcr.modules.impulses import bias, focus
from mcr.modules.layout import Layout
from mcr.modules.similarity import Similarity
from mcr.records import Claim, ClaimValue, Hold, Lesson, Observation, Recall, Space, Topic
from mcr.view import RecordType


class Relation(StrEnum):
    NOT_EVALUATED = "not evaluated"
    """Nobody has managed to compare them. This is ignorance, not a weak relation."""
    NULL = "null"
    """Compared, and nothing connects them."""
    EXCLUSIVE_NULL = "exclusive null"
    """Easily confused, and deliberately kept apart."""
    ATTRACT = "attract"
    REPEL = "repel"
    """They cannot both be right."""


@dataclass(frozen=True)
class Region:
    id: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class Field:
    """What the field provides to other modules. Suggestions only."""

    regions: tuple[Region, ...]
    unplaced: tuple[str, ...]
    tensions: tuple[tuple[str, str], ...]
    """Pairs in conflict, for thinking to look at."""
    relations: dict[str, list]
    weighted: dict[str, dict] = field(default_factory=dict)

    def relation(self, first: str, second: str) -> Relation:
        found = self.relations.get(_key(first, second))
        return Relation(found[0]) if found else Relation.NOT_EVALUATED


_NOT_COMPARED = "not compared yet"
_NO_EFFORT = "no effort left"
_WORDS_ONLY = "alike in words, and nothing else to judge by"
_STRETCH = 0.2
"""How far closeness is briefly raised to find the gist, or lowered to tell neighbors apart."""
_EXEMPLARS = 3
"""How many members of a region a new point is compared with."""
_PASSES_ON = 0.5
_TIE = "tie"
_LANDMARKS = 40
"""How many other points a new one is laid out against."""


class Latent:
    def __init__(self, setup: ModuleSetup) -> None:
        settings = setup.settings
        self._enough = int(settings["region_from"])
        self._holds_at = float(settings["holds_at"])
        self._dissolves_at = float(settings["dissolves_at"])
        self._draw = float(settings["draw"])
        self._origins = int(settings["origins"])
        self._per_region = int(settings["per_region"])
        self._at_once = timedelta(minutes=int(settings["at_once_minutes"]))
        if settings["formation"] not in ("staged", "resonance"):
            raise ValueError('formation must be "staged" or "resonance"')
        self._is_baseline = settings["formation"] == "resonance"
        if settings["relations"] not in ("categorical", "weighted"):
            raise ValueError('relations must be "categorical" or "weighted"')
        self._weighted = settings["relations"] == "weighted"
        self._inhibit_reach = int(settings["inhibit_reach"])
        self._link_strength = float(settings["link_strength"])
        self._link_limit = int(settings["link_limit"])
        if self._inhibit_reach < 0 or self._link_limit < 0 or not 0 <= self._link_strength <= 1:
            raise ValueError("invalid weighted field neighborhood settings")
        if settings["geometry"] not in ("closeness", "positions"):
            raise ValueError('geometry must be "closeness" or "positions"')
        self._has_positions = settings["geometry"] == "positions"
        self._dimensions = int(settings["dimensions"])
        if self._dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        self._push = float(settings["push"])
        if not self._dissolves_at < self._holds_at:
            raise ValueError("dissolves_at must be below holds_at, or regions would flicker")

    def run(self, context: StepContext) -> None:
        run = _Run(self, context)
        if context.phase is Phase.RECALL:
            run.suggest()
        else:
            run.maintain()
        context.provided["field"] = run.field()

    def close(self) -> None:
        pass


class _Run:
    """One phase of one step. Everything that lasts is in the module's saved state."""

    def __init__(self, rules: Latent, context: StepContext) -> None:
        self.rules = rules
        self.context = context
        self.view = context.view
        self.similarity: Similarity = context.given["similarity"]
        state = context.state
        self.relations: dict[str, list] = state.setdefault("relations", {})
        self.weighted: dict[str, dict] = state.setdefault("weighted", {})
        self.retry: list[str] = state.setdefault("retry", [])
        self.regions: list[dict[str, Any]] = state.setdefault("regions", [])
        self.unplaced: list[str] = state.setdefault("unplaced", [])
        self.set_aside: list[str] = state.setdefault("set_aside", [])
        self.points = {o.id: o for o in self.view.observations if not self._was_corrected(o)}
        self.pull = self._pull()
        self.layout: Layout | None = None
        if rules._has_positions:
            homes, places = state.setdefault("homes", {}), state.setdefault("places", {})
            self.layout = Layout(rules._dimensions, homes, places)

    def field(self) -> Field:
        return Field(
            regions=tuple(Region(r["id"], tuple(r["members"])) for r in self.regions),
            unplaced=tuple(self.unplaced),
            tensions=tuple(
                tuple(key.split("|")) for key, r in self.relations.items() if r[0] == Relation.REPEL
            ),
            relations=dict(self.relations),
            weighted={key: dict(edge) for key, edge in self.weighted.items()}
            if self.rules._weighted
            else {},
        )

    # Recall: activation passes between neighbors, and nothing is changed

    def suggest(self) -> None:
        active: dict[str, float] = {}
        for recall in self.view.suggested:
            if recall.record_id in self.points and not recall.problem:
                known = active.get(recall.record_id, 0.0)
                active[recall.record_id] = max(known, recall.activation)
        if self.rules._weighted:
            impulses = [
                i for i in self.context.given.get("impulses", []) if i["cue"] in self.points
            ]
            for id_, strength in active.items():
                point = self.points[id_]
                amount = bias(
                    impulses,
                    "associative",
                    id_,
                    focus(point.input.content)
                    | {c.subject.casefold() for c in point.input.claims or ()},
                )
                if amount:
                    active[id_] = max(0.0, min(1.0, strength * (1 + amount)))
            self._suggest_weighted(active)
            return
        related: dict[tuple[str, str], list[str]] = {}
        for key, (relation, *_) in self.relations.items():
            first, second = key.split("|")
            related.setdefault((first, relation), []).append(second)
            related.setdefault((second, relation), []).append(first)
        given: Counter[str] = Counter()
        strongest = sorted(active.items(), key=lambda item: (-item[1], item[0]))
        for id_, activation in strongest[: self.rules._origins]:
            if not self.context.effort.spend(1):
                return
            region = self._region_of(id_)
            several = region is not None and len(active.keys() & set(region["members"])) > 1
            stretch = 1 + _STRETCH if several else 1 - _STRETCH
            neighbors = [
                (other, self._closeness(id_, other, stretch))
                for other in related.get((id_, Relation.ATTRACT), ())
                if other in self.points
            ]
            neighbors.sort(key=lambda pair: (-pair[1], pair[0]))
            for other, closeness in neighbors:
                place = self._region_of(other)
                name = place["id"] if place else other
                if place and given[name] >= self.rules._per_region:
                    continue
                given[name] += 1
                share = activation * closeness * _PASSES_ON / len(neighbors)
                self.context.recalled.append(Recall(other, share, "field", id_))
            for other in related.get((id_, Relation.REPEL), ()):
                if other in active:
                    self.context.recalled.append(
                        Recall(other, -activation * _PASSES_ON, "conflict", id_)
                    )

    def _suggest_weighted(self, active: dict[str, float]) -> None:
        """Use the signed weights, not a parallel categorical recall route."""
        state = self.context.state
        for origin, activation in sorted(active.items(), key=lambda pair: (-pair[1], pair[0]))[
            : self.rules._origins
        ]:
            if not self.context.effort.spend(1):
                return
            edges = []
            for edge in self.weighted.values():
                if not self.context.effort.spend(1):
                    return
                first, second = edge["endpoints"]
                if (
                    origin not in (first, second)
                    or edge["status"] != "active"
                    or self.view.relation_is_dormant(edge["id"])
                ):
                    continue
                other = second if first == origin else first
                if other not in self.points:
                    continue
                params = layer_params(edge["layer"])
                inhibition = sum(
                    float(wave["amplitude"]) * params["inhibition"]
                    for wave in state.get("waves", [])
                    if other in wave["neighbors"] and origin in wave.get("members", [])
                )
                attraction = edge["attraction"] * edge["closeness"] * max(0.0, 1 - inhibition)
                repulsion = edge["repulsion"] if other in active else 0.0
                edges.append((other, attraction, repulsion, params["saturation"]))
            total = max(1.0, sum(item[1] for item in edges))
            for other, attraction, repulsion, saturation in sorted(
                edges, key=lambda item: (-max(item[1], item[2]), item[0])
            ):
                if not self.context.effort.spend(1):
                    return
                share = activation * min(saturation, attraction / total) * _PASSES_ON
                if share > 0:
                    self.context.recalled.append(Recall(other, share, "field-weighted", origin))
                if repulsion > 0:
                    self.context.recalled.append(
                        Recall(
                            other, -activation * repulsion * _PASSES_ON, "conflict-weighted", origin
                        )
                    )

    # Maintenance: comparing, strengthening, grouping

    def maintain(self) -> None:
        self._forget()
        self._strengthen()
        for key in list(self.retry):
            self.retry.remove(key)
            self._compare(*key.split("|"))
        for point in self._arrivals():
            self._compare_with_field(point)
            self.unplaced.append(point)
        if self.layout:
            self._lay_out(self.layout)
        self._dissolve()
        for point in list(self.unplaced):
            self._place(point)
        if not self.rules._is_baseline:
            self._form()
        if self.rules._weighted:
            self._weighted_pass()
        self._keep_staged()

    def _was_corrected(self, observation: Observation) -> bool:
        return self.view.was_corrected(observation.id)

    def _forget(self) -> None:
        """Drop what is out of reach, corrected, or no longer has a place in staging."""
        corrected = [o.id for o in self.view.observations if self._was_corrected(o)]
        known = {id_ for key in self.relations for id_ in key.split("|")} | set(self.unplaced)
        self.set_aside += [id_ for id_ in corrected if id_ in known and id_ not in self.set_aside]
        for key in [k for k in self.relations if not self.points.keys() >= set(k.split("|"))]:
            del self.relations[key]
        self.retry[:] = [key for key in self.retry if key in self.relations]
        for region in self.regions:
            region["members"] = [id_ for id_ in region["members"] if id_ not in corrected]
        staged = {h.record_id for h in self.view.holdings if h.space is Space.STAGED}
        for id_ in list(self.unplaced):
            if id_ not in staged or id_ not in self.points:
                self.unplaced.remove(id_)
                self._note("left before it was placed", point=id_)

    def _arrivals(self) -> list[str]:
        """What is new, or counts again because its correction was taken back."""
        back = [id_ for id_ in self.set_aside if id_ in self.points]
        self.set_aside[:] = [id_ for id_ in self.set_aside if id_ not in back]
        up_to = self.context.state.get("up_to", 0)
        self.context.state["up_to"] = max([up_to, *(o.number for o in self.points.values())])
        were_read = {ref for o in self.points.values() for ref in o.input.interprets}
        new = [
            o.id
            for o in self.points.values()
            if o.number > up_to
            and o.input.ref not in were_read
            and (o.input.claims or o.input.content.strip())
            and self.view.sensory_mark(o.id) not in {"pending", "unattended", "displaced"}
        ]
        return back + new

    def _compare_with_field(self, point: str) -> None:
        others = [*self.unplaced, *(id_ for r in self.regions for id_ in self._exemplars(r))]
        for other in dict.fromkeys(others):
            if other != point:
                self._compare(point, other)

    def _compare(self, first: str, second: str) -> None:
        key = _key(first, second)
        alike = self.similarity.between(first, second)
        if not self.context.effort.spend(1):
            relation, why = Relation.NOT_EVALUATED, _NO_EFFORT
        elif alike is None:
            relation, why = Relation.NOT_EVALUATED, _NOT_COMPARED
        else:
            is_alike = alike >= self.similarity.alike_from
            earlier, later = sorted((self.points[first], self.points[second]), key=_by_number)
            relation, why = self._judge(earlier, later, is_alike)
        if why in (_NO_EFFORT, _NOT_COMPARED):
            self.retry.append(key)
        self.relations[key] = [relation.value, why, self.context.step]
        if self.rules._weighted:
            status = {
                Relation.NOT_EVALUATED: "unevaluated",
                Relation.NULL: "absent",
                Relation.EXCLUSIVE_NULL: "exclusive",
                Relation.ATTRACT: "active",
                Relation.REPEL: "active",
            }[relation]
            attraction = repulsion = 0.0
            if relation is not Relation.NOT_EVALUATED:
                a, b = (_said(self.points[id_]) for id_ in (first, second))
                common = a.keys() & b.keys()
                if common:
                    # Agreement and disagreement are independent dimensions of the same edge.
                    agreement = sum(_same(a[t], b[t]) for t in common)
                    attraction = 0.6 * agreement / len(common)
                    repulsion = 0.6 * (len(common) - agreement) / len(common)
                    if attraction or repulsion:
                        status = "active" if status != "exclusive" or attraction else status
                elif relation is Relation.EXCLUSIVE_NULL:
                    repulsion = 0.6
            edge = self.weighted.get(key) or weighted_record(
                first,
                second,
                closeness=(
                    self._likeness(first, second)
                    if first in self.points and second in self.points
                    else 0.0
                ),
                attraction=attraction,
                repulsion=repulsion,
                status=status,
                source=why,
                step=self.context.step,
                relation_id=f"rel:{key}",
            )
            if key in self.weighted:
                # Repeating a comparison is not new experience. An unevaluated retry can
                # acquire weights; a restored edge keeps its identity and learned weights.
                if edge["status"] == "unevaluated" and status != "unevaluated":
                    edge["attraction"], edge["repulsion"] = attraction, repulsion
                edge["status"] = status
                edge["source"] = why
            edge.setdefault("base_attraction", attraction)
            edge.setdefault("base_repulsion", repulsion)
            if edge["status"] == "unevaluated":
                edge["base_attraction"], edge["base_repulsion"] = 0.0, 0.0
            elif edge["base_attraction"] == edge["base_repulsion"] == 0:
                edge["base_attraction"], edge["base_repulsion"] = attraction, repulsion
            self.weighted[key] = edge

    def _judge(self, a: Observation, b: Observation, is_alike: bool) -> tuple[Relation, str]:
        """What connects two experiences, by what they say and not by how alike they sound."""
        said_a, said_b = _said(a), _said(b)
        shared = said_a.keys() & said_b.keys()
        agree = sorted(t for t in shared if _same(said_a[t], said_b[t]))
        differ = sorted(shared - set(agree))
        serious = [topic for topic in differ if self._is_steady(topic)]
        if serious or (differ and not agree):
            topic = (serious or differ)[0]
            what = f"{_name(topic)} was {said_a[topic]} and {said_b[topic]}"
            others = sorted((said_a.keys() | said_b.keys()) - set(agree) - {topic})
            if others:
                return Relation.EXCLUSIVE_NULL, f"{what}, apart in {_name(others[0])}"
            if abs(a.about - b.about) >= self.rules._at_once:
                return Relation.EXCLUSIVE_NULL, f"{what}, at different times"
            return Relation.REPEL, what
        if agree:
            return Relation.ATTRACT, f"both say {_name(agree[0])} was {said_a[agree[0]]}"
        if not is_alike:
            return Relation.NULL, "nothing in common"
        for x in sorted(said_a):
            for y in sorted(said_b):
                if x.attribute == y.attribute:
                    why = f"{x.attribute} of {x.subject} and of {y.subject}"
                    return Relation.EXCLUSIVE_NULL, why
        if said_a and said_b:
            return Relation.NULL, "alike in words, but about different things"
        return Relation.NOT_EVALUATED, _WORDS_ONLY

    def _is_steady(self, topic: Topic) -> bool:
        """Whether it is usually the same. The weekday differs every day, and that means nothing."""
        values = Counter(
            (type(said[topic]), said[topic])
            for said in map(_said, self.points.values())
            if topic in said
        )
        return values.total() > 2 and max(values.values()) * 3 >= values.total() * 2

    def _strengthen(self) -> None:
        """Coming to mind together in a new episode ties two points more closely."""
        recalled = sorted(r.record_id for r in self.view.recalled if r.record_id in self.points)
        new = [o.id for o in self.points.values() if o.step == self.context.step]
        for first, second in combinations(recalled, 2):
            found = self.relations.get(_key(first, second))
            if found and found[0] == Relation.ATTRACT:
                for episode in new:
                    if episode not in (first, second):
                        name = f"{_TIE}/{_key(first, second)}"
                        self.context.lessons.append(Lesson(name, 1.0, episode))

    def _pull(self) -> dict[str, float]:
        """How strongly each tie draws. A point's ties share one limit, so it saturates."""
        ties = {
            name.partition("/")[2]: quantity.value
            for name, quantity in self.context.learned.items()
        }
        total: Counter[str] = Counter()
        for key, value in ties.items():
            for id_ in key.split("|"):
                total[id_] += value
        return {
            key: value / max(1.0, *(total[id_] for id_ in key.split("|")))
            for key, value in ties.items()
        }

    def _lay_out(self, layout: Layout) -> None:
        """Give new points a home, then let ties and conflicts move what they concern."""
        members = [id_ for region in self.regions for id_ in region["members"]]
        layout.keep([*self.points, *members])
        placed = [id_ for id_ in self.points if id_ in layout]
        for point in [*self.unplaced, *(id_ for id_ in members if id_ in self.points)]:
            if point in layout or not self.similarity.knows(point):
                continue
            first = [*self.unplaced, *(id_ for r in self.regions for id_ in self._exemplars(r))]
            others = [o for o in dict.fromkeys([*first, *reversed(placed)]) if o in layout]
            others = others[:_LANDMARKS]
            if not self.context.effort.spend(max(1, len(others))):
                break  # tried again next step, and until then it is close to nothing
            off = layout.settle(point, {other: self._likeness(point, other) for other in others})
            placed.append(point)
            self._note("laid out", point=point, against=len(others), off_by=round(off, 3))
        drawn = {tuple(key.split("|")): self.rules._draw * pull for key, pull in self.pull.items()}
        pushed = {
            tuple(key.split("|")): self.rules._push
            for key, relation in self.relations.items()
            if relation[0] == Relation.REPEL
        }
        layout.move(drawn, pushed)

    def _closeness(self, first: str, second: str, stretch: float = 1.0) -> float:
        if self.layout:
            return min(1.0, self.layout.closeness(first, second) * stretch)
        base = self._likeness(first, second)
        drawn = base + (1 - base) * self.rules._draw * self.pull.get(_key(first, second), 0.0)
        return min(1.0, drawn * stretch)

    def _likeness(self, first: str, second: str) -> float:
        """How close two points are by what they say and how they say it."""
        said_a, said_b = _said(self.points[first]), _said(self.points[second])
        agree = [t for t in said_a.keys() & said_b.keys() if _same(said_a[t], said_b[t])]
        shared = len(agree) / max(1, min(len(said_a), len(said_b)))
        start = self.similarity.alike_from
        alike = ((self.similarity.between(first, second) or 0.0) - start) / (1 - start)
        return max(shared, alike, 0.0)

    def _mean(self, point: str, others: Iterable[str]) -> float:
        found = [self._closeness(point, other) for other in others if other != point]
        return sum(found) / len(found) if found else 0.0

    def _place(self, point: str) -> None:
        """Join the region it fits best, if it fits one closely enough."""
        best, match = None, 0.0
        for region in self.regions:
            exemplars = self._exemplars(region)
            fits = self.rules._is_baseline or all(
                self._relation(point, id_) == Relation.ATTRACT for id_ in exemplars
            )
            closeness = self._mean(point, exemplars)
            if exemplars and fits and closeness >= self.rules._holds_at and closeness > match:
                best, match = region, closeness
        if best is None and self.rules._is_baseline:
            self._add_region([point], "nothing matched closely enough")
        elif best is not None:
            self.unplaced.remove(point)
            best["members"].append(point)
            self._settle([point], best["id"])
            self._note("joined", point=point, region=best["id"], closeness=round(match, 3))

    def _form(self) -> None:
        """Form a region only if four things hold. The points already fit no existing region."""
        tried: set[frozenset[str]] = set()
        for seed in list(self.unplaced):
            if seed not in self.unplaced:
                continue
            group = [seed]
            near = sorted(self.unplaced, key=lambda o: (-self._mean(o, [seed]), o))
            for other in near:
                if other != seed and all(
                    self._relation(other, id_) == Relation.ATTRACT for id_ in group
                ):
                    group.append(other)
            if len(group) < 2 or frozenset(group) in tried:
                continue
            tried.add(frozenset(group))
            obstacle = self._obstacle(group)
            if not obstacle:
                self._add_region(group, "dense, attracting, and stable when stretched")
            elif self.context.state.get("refused", {}).get("|".join(sorted(group))) != obstacle:
                self.context.state["refused"] = {"|".join(sorted(group)): obstacle}
                self._note("not ready", points=sorted(group), reason=obstacle)

    def _obstacle(self, group: list[str]) -> str:
        if len(group) < self.rules._enough:
            return f"only {len(group)} of {self.rules._enough} points"
        loosest = min(self._mean(id_, group) for id_ in group)
        if loosest * (1 - _STRETCH) < self.rules._holds_at:
            return "it comes apart when expanded"
        for other in self.unplaced:
            relations = {self._relation(other, id_) for id_ in group}
            is_told_apart = relations & {Relation.EXCLUSIVE_NULL, Relation.REPEL}
            if other in group or is_told_apart:
                continue
            if self._mean(other, group) * (1 + _STRETCH) >= loosest:
                return f"{other} would be drawn in when compressed"
        return ""

    def _add_region(self, group: list[str], why: str) -> None:
        number = self.context.state.get("regions_formed", 0) + 1
        self.context.state["regions_formed"] = number
        id_ = f"r{number}"
        self.regions.append(
            {"id": id_, "members": sorted(group, key=self._number), "since": self.context.step}
        )
        for point in group:
            self.unplaced.remove(point)
        self._settle(group, id_)
        self._note("region formed", region=id_, points=sorted(group, key=self._number), reason=why)

    def _dissolve(self) -> None:
        """Let a region go when too little of it is left, or its members have drifted apart.

        Members that faded still belong. Members that were corrected do not.
        """
        for region in list(self.regions):
            members = region["members"]
            here = [id_ for id_ in members if id_ in self.points]
            least = 1 if self.rules._is_baseline else 2
            if not here:
                reason = "nothing of it can be brought to mind"
            elif len(members) < least:
                reason = "too little of it still counts"
            elif len(here) > 1 and not self.rules._is_baseline and self._is_loose(here):
                reason = "its members drifted apart"
            else:
                continue
            self.regions.remove(region)
            self.unplaced += here
            self._note("region dissolved", region=region["id"], points=here, reason=reason)

    def _is_loose(self, members: list[str]) -> bool:
        latest = members[-_EXEMPLARS:]
        return sum(self._mean(id_, latest) for id_ in latest) / len(latest) < (
            self.rules._dissolves_at
        )

    def _keep_staged(self) -> None:
        staged = {h.record_id for h in self.view.holdings if h.space is Space.STAGED}
        self.context.memory.extend(
            Hold(id_, Space.STAGED, "fits no region yet")
            for id_ in self.unplaced
            if id_ not in staged
        )

    def _settle(self, points: list[str], region: str) -> None:
        self.context.memory.extend(
            Hold(id_, Space.SETTLED, f"in region {region}", leaves=Space.STAGED) for id_ in points
        )

    # Looking things up

    def _exemplars(self, region: dict[str, Any]) -> list[str]:
        return [id_ for id_ in region["members"] if id_ in self.points][-_EXEMPLARS:]

    def _region_of(self, point: str) -> dict[str, Any] | None:
        return next((r for r in self.regions if point in r["members"]), None)

    def _relation(self, first: str, second: str) -> Relation:
        found = self.relations.get(_key(first, second))
        return Relation(found[0]) if found else Relation.NOT_EVALUATED

    def _number(self, point: str) -> int:
        return self.points[point].number

    def _weighted_pass(self) -> None:
        state = self.context.state
        decay_waves(state)
        available = set(self.points)
        settled = {h.record_id for h in self.view.holdings if h.space is Space.SETTLED}
        for edge in sorted(self.weighted.values(), key=lambda edge: edge["id"]):
            first, second = edge["endpoints"]
            if not {first, second} <= available:
                if edge["status"] not in {"dormant", "retracted"}:
                    edge["previous_status"] = edge["status"]
                corrected = any(self.view.was_corrected(id_) for id_ in (first, second))
                edge["status"] = "retracted" if corrected else "dormant"
                continue
            if edge["status"] in {"dormant", "retracted"}:
                edge["status"] = edge.get("previous_status", "unevaluated")
            edge["layer"] = "settled" if {first, second} <= settled else "interstitial"
            if self.layout:
                edge["closeness"] = self.layout.closeness(first, second)
            if edge["status"] != "active" or edge["attraction"] <= 0:
                continue
            if not self.context.effort.spend(1):
                continue
            nucleus = nucleate(state, first, second, self.context.step)
            wave = None
            if not nucleus.get("wave_emitted"):
                neighbors = [
                    other
                    for other in self.points
                    if other not in {first, second}
                    and (
                        weighted_key(first, other) in self.weighted
                        or weighted_key(second, other) in self.weighted
                    )
                ]
                wave = inhibit(
                    state,
                    nucleus["id"],
                    sorted(neighbors),
                    self.context.step,
                    self.rules._inhibit_reach,
                )
                wave["members"] = [first, second]
                nucleus["wave_emitted"] = True
            # Growth requires a later source episode with the common assertion. Neither a
            # repeated maintenance pass nor a rereading of the seed may stabilize the pair.
            initial = [self.points[first], self.points[second]]
            common = {
                t: v
                for t, v in _said(initial[0]).items()
                if t in _said(initial[1]) and _same(v, _said(initial[1])[t])
            }
            sources = {ref for o in initial for ref in (o.input.interprets or (o.input.ref,))}
            for other in sorted(self.points.values(), key=_by_number):
                if other.step <= nucleus["step"] or other.id in nucleus["members"]:
                    continue
                if not self.context.effort.spend(1):
                    break
                refs = set(other.input.interprets or (other.input.ref,))
                if (
                    refs & sources
                    or other.input.scope != initial[0].input.scope
                    or other.input.scope != initial[1].input.scope
                ):
                    continue
                values = _said(other)
                if common and all(t in values and _same(v, values[t]) for t, v in common.items()):
                    if other.id not in nucleus.setdefault("confirmed_by", []):
                        nucleus["confirmed_by"].append(other.id)
                    sources.update(refs)
                elif any(t in values and not _same(v, values[t]) for t, v in common.items()):
                    if abs(other.about - max(o.about for o in initial)) < self.rules._at_once:
                        conflicts = nucleus.setdefault("conflicts", [])
                        if other.id not in conflicts:
                            conflicts.append(other.id)
                            sources.update(refs)
            confirmed = [id_ for id_ in nucleus.get("confirmed_by", []) if id_ in available]
            conflicts = [id_ for id_ in nucleus.get("conflicts", []) if id_ in available]
            # Recalculate from retained live supporting episodes, so correction can undo
            # the learned contribution instead of permanently reinforcing a false association.
            edge["attraction"] = min(
                1.0,
                edge.get("base_attraction", edge["attraction"])
                + len(confirmed) * layer_params(edge["layer"])["attraction"] * 0.2,
            )
            edge["repulsion"] = min(
                1.0, edge.get("base_repulsion", edge["repulsion"]) + len(conflicts) * 0.1
            )
            edge["stability"] = min(
                1.0, max(0.0, 0.2 + 0.1 * len(confirmed) - 0.1 * len(conflicts))
            )
            edge["activation"] = min(1.0, 0.1 * (len(confirmed) + len(conflicts)))
            nucleus["support"] = 1 + len(confirmed)
            nucleus["status"] = (
                "contested" if conflicts else ("stable" if confirmed else "provisional")
            )
            reify(state, edge)
            self._note(
                "nucleus",
                id=nucleus["id"],
                status=nucleus["status"],
                members=nucleus["members"],
                confirmed_by=confirmed,
                conflicts=conflicts,
                wave=wave["id"] if wave else None,
                layer=edge["layer"],
            )
        for nucleus in state.get("nuclei", []):
            if not set(nucleus["members"]) <= available:
                nucleus["status"] = (
                    "dissolved"
                    if any(self.view.was_corrected(id_) for id_ in nucleus["members"])
                    else "dormant"
                )
        reified = state.get("reified", {})
        by_id = {edge["id"]: edge for edge in self.weighted.values()}
        ids = sorted(reified)
        # Only sufficiently strong associations with a shared endpoint can link. Bounded
        # degree, deterministic ordering, no relation-ID adjacency or fictitious support.
        for relation_id in ids:
            item = reified[relation_id]
            edge = by_id[relation_id]
            item["qualifiers"] = {"status": edge["status"], "layer": edge["layer"]}
            item["links"] = []
            if edge["status"] != "active":
                continue
            ranked = []
            for other in ids:
                if other == relation_id:
                    continue
                if not self.context.effort.spend(1):
                    break
                neighbor = by_id[other]
                if neighbor["status"] != "active" or not set(item["endpoints"]) & set(
                    neighbor["endpoints"]
                ):
                    continue
                strength = min(edge["attraction"], neighbor["attraction"]) * min(
                    edge["stability"], neighbor["stability"]
                )
                if strength >= self.rules._link_strength:
                    ranked.append((strength, other))
            item["links"] = [
                other
                for _, other in sorted(ranked, key=lambda x: (-x[0], x[1]))[
                    : self.rules._link_limit
                ]
            ]
        if ids:
            path = traverse(state, ids[0], budget=8)
            self._note("reified traversal", path=path, start=ids[0])
        distortion = 0.0
        if self.layout:
            for edge in self.weighted.values():
                first, second = edge["endpoints"]
                if first in self.points and second in self.points:
                    geometric = self.layout.closeness(first, second)
                    distortion += abs(geometric - float(edge.get("closeness", 0)))
            self._note("geometry", mode="positions", distortion=round(distortion, 3))
        else:
            self._note("geometry", mode="closeness", distortion=0.0)

    def _note(self, what: str, **details: Any) -> None:
        self.context.notes.append({"what": what, **details})


def _by_number(observation: Observation) -> int:
    return observation.number


def _key(first: str, second: str) -> str:
    return "|".join(sorted((first, second)))


def _said(observation: Observation) -> dict[Topic, ClaimValue]:
    claims: tuple[Claim, ...] = observation.input.claims or ()
    return {claim.topic: claim.value for claim in claims if not claim.tentative}


def _same(a: ClaimValue, b: ClaimValue) -> bool:
    return type(a) is type(b) and a == b


def _name(topic: Topic) -> str:
    return f"{topic.subject} {topic.attribute}"


LATENT = ModuleSpec(
    id="field.latent",
    version="1.2",
    state_version=2,
    phases=(Phase.RECALL, Phase.MAINTAIN),
    build=Latent,
    provides=frozenset({"field"}),
    requires=frozenset({"similarity", "staging"}),
    uses=frozenset({"recall", "wander"}),
    uses_previous=frozenset({"impulses"}),
    reads=frozenset({RecordType.OBSERVATIONS, RecordType.MEMORY, RecordType.RECALL}),
    remembers=True,
    develops={_TIE: Development(rate=0.3, resistance=0.1)},
    settings={
        "formation": Setting(
            "staged", 'How regions form: "staged", or "resonance" for the simple baseline'
        ),
        "region_from": Setting(3, "Points needed to form a region"),
        "holds_at": Setting(0.35, "Closeness, from 0 to 1, at which points belong together"),
        "dissolves_at": Setting(0.25, "Closeness below which a region falls apart"),
        "draw": Setting(0.3, "The most that use can draw two points together, from 0 to 1"),
        "geometry": Setting(
            "closeness",
            'Where a point lies: its "closeness" to the others, or "positions" with coordinates',
        ),
        "dimensions": Setting(8, "Coordinates of each point. More fit the closeness better"),
        "push": Setting(0.3, "How far a conflict moves two points apart. Only with positions"),
        "origins": Setting(12, "How many of the strongest points activation passes from"),
        "per_region": Setting(3, "The most one region may add to what comes to mind"),
        "at_once_minutes": Setting(60, "Conflicting claims this close in time cannot both hold"),
        "relations": Setting(
            "categorical",
            'Relation arm: "categorical" keeps the Phase 3 labels, "weighted" adds signed weights',
        ),
        "inhibit_reach": Setting(3, "How many neighbors a local inhibition wave may touch"),
        "link_strength": Setting(0.2, "Minimum shared higher-order relation strength"),
        "link_limit": Setting(4, "Maximum higher-order links per relation"),
    },
)
