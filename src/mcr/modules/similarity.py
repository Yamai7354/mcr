"""How alike two records are. One of these may be on at a time. Design: docs/memory.md.

Being alike is only a reason to compare or recall. It never makes two things the same.
"""

import math
import re
from collections import Counter
from datetime import timedelta
from operator import mul
from typing import Protocol

from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.records import (
    AnswerOutcome,
    Belief,
    Goal,
    Observation,
    Pattern,
    Work,
    WorkRequest,
    WorkStatus,
)
from mcr.view import AccessibleView, RecordType

Record = Observation | Belief | Pattern | Goal

_RETRY = timedelta(minutes=5)


class Similarity(Protocol):
    """What a similarity module provides to the others in the same step."""

    alike_from: float
    """Where likeness starts to mean something. Each kind has its own scale."""

    def between(self, first: str, second: str) -> float | None:
        """From 0 to 1. None means nobody knows yet, which is not the same as 0."""

    def knows(self, record_id: str) -> bool:
        """Whether this record can be compared at all yet."""


def text_of(record: Record) -> str:
    if isinstance(record, Goal):
        claims = (*record.request.because, *record.request.done_when)
        return " ".join([record.request.aim, *map(_say, claims)])
    if isinstance(record, Observation):
        return " ".join([record.input.content, *map(_say, record.input.claims or ())])
    return f"{record.topic.subject} {record.topic.attribute} {record.value}"


def _say(claim) -> str:
    return f"{claim.subject} {claim.attribute} {claim.value}"


def _records(view: AccessibleView) -> dict[str, Record]:
    records = (*view.observations, *view.beliefs, *view.patterns, *view.goals)
    return {record.id: record for record in records}


class _Words:
    """Shared words, where a rare word counts for more than a common one."""

    def __init__(self, records: dict[str, Record], alike_from: float) -> None:
        self.alike_from = alike_from
        self._words = {
            id_: Counter(re.findall(r"\w+", text_of(record).casefold()))
            for id_, record in records.items()
        }
        in_how_many = Counter(word for words in self._words.values() for word in words)
        self._weight = {w: math.log((1 + len(records)) / n) for w, n in in_how_many.items()}
        self._length = {id_: math.sqrt(self._overlap(w, w)) for id_, w in self._words.items()}

    def between(self, first: str, second: str) -> float | None:
        if first not in self._words or second not in self._words:
            return None
        lengths = self._length[first] * self._length[second]
        shared = self._overlap(self._words[first], self._words[second])
        return min(1.0, shared / lengths) if lengths else 0.0

    def knows(self, record_id: str) -> bool:
        return record_id in self._words

    def _overlap(self, first: Counter, second: Counter) -> float:
        shared = sorted(first.keys() & second.keys())
        return math.fsum(first[w] * second[w] * self._weight[w] ** 2 for w in shared)


class _Vectors:
    def __init__(self, vectors: dict[str, tuple[float, ...]], alike_from: float) -> None:
        self.alike_from = alike_from
        self._vectors = vectors

    def between(self, first: str, second: str) -> float | None:
        a, b = self._vectors.get(first), self._vectors.get(second)
        if a is None or b is None:
            return None
        return max(0.0, min(1.0, math.fsum(map(mul, a, b))))

    def knows(self, record_id: str) -> bool:
        return record_id in self._vectors


class Lexical:
    def __init__(self, setup: ModuleSetup) -> None:
        self._alike_from = float(setup.settings["alike_from"])

    def run(self, context: StepContext) -> None:
        context.provided["similarity"] = _Words(_records(context.view), self._alike_from)

    def close(self) -> None:
        pass


class Embedding:
    """Asks for the vector of each new observation and goal. Until it comes, nobody knows."""

    def __init__(self, setup: ModuleSetup) -> None:
        self._alike_from = float(setup.settings["alike_from"])

    def run(self, context: StepContext) -> None:
        answered = [w for w in context.work if w.status is WorkStatus.ANSWERED and w.answer]
        # Vectors from different models cannot be compared, so the newest model counts.
        model = max(answered, key=lambda w: (w.at, w.number)).answer.model if answered else ""
        vectors = {w.request.about: w.answer.numbers for w in answered if _by(w, model)}
        context.provided["similarity"] = _Vectors(vectors, self._alike_from)
        busy = {w.request.about for w in context.work if _is_under_way(w, context)}
        for record in (*context.view.goals, *context.view.observations):
            text = text_of(record).strip()
            if record.id in vectors or record.id in busy or not text:
                continue
            context.questions.append(WorkRequest("embed", text, about=record.id))

    def close(self) -> None:
        pass


def _by(work: Work, model: str) -> bool:
    return work.answer is not None and work.answer.model == model


def _is_under_way(work: Work, context: StepContext) -> bool:
    """Waiting, or failed so recently that asking again would be pointless."""
    if work.status in (WorkStatus.WAITING, WorkStatus.BLOCKED, WorkStatus.SENT):
        return True
    failed = work.answer is not None and work.answer.outcome is not AnswerOutcome.OK
    return failed and context.now - work.at < _RETRY


_READS = frozenset(
    {RecordType.OBSERVATIONS, RecordType.BELIEFS, RecordType.PATTERNS, RecordType.GOALS}
)

_ALIKE = "How alike, from 0 to 1, before it means anything"

LEXICAL = ModuleSpec(
    id="similarity.lexical",
    version="1.0",
    phases=(Phase.RECALL,),
    build=Lexical,
    provides=frozenset({"similarity"}),
    reads=_READS,
    settings={"alike_from": Setting(0.2, _ALIKE)},
)

EMBEDDING = ModuleSpec(
    id="similarity.embedding",
    version="1.0",
    phases=(Phase.RECALL,),
    build=Embedding,
    provides=frozenset({"similarity"}),
    services=frozenset({"embed"}),
    reads=_READS,
    settings={"alike_from": Setting(0.75, _ALIKE + ". Depends on the model")},
)
