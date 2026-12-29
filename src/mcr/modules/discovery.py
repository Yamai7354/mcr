"""perception.discovery: propose new topics and values from attended plain words.

Candidates stay tentative until validated. They are not host evidence.
Closed-choice interpretation remains a separate switch. Design: docs/phase-4-contracts.md C1.
"""

import json
from datetime import timedelta

from mcr.candidates import as_claim, validate
from mcr.contracts import ModuleSetup, ModuleSpec, Phase, Setting, StepContext
from mcr.modules.asking import may_ask_again
from mcr.records import Reading, Work, WorkRequest, WorkStatus
from mcr.view import RecordType

_ASKS = """\
Propose what the message says. Do not invent a source. Use only the words given.
Answer with one JSON object: {"candidates": [ ... ]}
Each candidate has subject, attribute, value, value_type (str, int, float or bool),
confidence from 0 to 1, modality (asserted, question, hypothetical or uncertain),
polarity (affirmed or negated), and a source span [start, end] using zero-based
Unicode code-point offsets in the decoded message text. Optional scope, time and uncertainty.
Never set provenance to host or evidence.
A question or hypothetical is not a fact. If nothing is stated, use {"candidates": []}.
The message:
"""


class Discovery:
    def __init__(self, setup: ModuleSetup) -> None:
        self._first_retry = timedelta(minutes=float(setup.settings["retry_minutes"]))
        self._handoff = "perception.interpretation" in setup.enabled_modules
        self._maximum = int(setup.settings["maximum_candidates"])
        if self._maximum < 1:
            raise ValueError("maximum_candidates must be positive")

    def run(self, context: StepContext) -> None:
        stored: list[dict] = context.state.setdefault("candidates", [])
        completed = context.state.setdefault("completed", {})
        # Always publish the handoff, including if the effort budget is exhausted.
        context.provided["discovery"] = {"completed": completed, "candidates": stored}
        asked: dict[str, list[Work]] = {}
        for work in context.work:
            asked.setdefault(work.request.about, []).append(work)
        for words in context.view.unread:
            if words.id in completed or context.view.was_misread(words.id):
                continue
            status = context.view.sensory_mark(words.id)
            if status in {"pending", "unattended", "displaced"}:
                continue
            if context.view.attention_mark(words.id) == "unattended":
                continue
            if not context.effort.spend(1):
                context.notes.append(
                    {
                        "what": "deferred",
                        "observation": words.id,
                        "because": "effort ran out before discovery",
                    }
                )
                return
            earlier = asked.get(words.id, [])
            if earlier and earlier[-1].status is WorkStatus.ANSWERED:
                found = self._take(earlier[-1], words, stored, context)
                completed[words.id] = earlier[-1].id
                if self._handoff:
                    continue
                claims = tuple(claim for claim in (as_claim(item) for item in found) if claim)
                if claims:
                    # An open-ended model may suggest, but cannot settle, a topic.
                    # Keep conflicting candidate values in the IR rather than inventing a reading.
                    grouped = {}
                    for claim in claims:
                        grouped.setdefault(claim.topic, []).append(claim)
                    unique = tuple(items[0] for items in grouped.values() if len(items) == 1)
                    context.readings.append(Reading(words.id, unique))
                else:
                    context.readings.append(Reading(words.id, ()))
            elif may_ask_again(earlier, context.now, self._first_retry):
                context.questions.append(
                    WorkRequest(
                        role="generate",
                        prompt=_ASKS + json.dumps(words.input.content, ensure_ascii=False),
                        about=words.id,
                        includes=(words.id,),
                        goes_first=True,
                    )
                )
                context.notes.append(
                    {
                        "what": "discovery",
                        "observation": words.id,
                        "because": "selected for reading",
                    }
                )

    def close(self) -> None:
        pass

    def _take(self, work: Work, words, stored: list[dict], context: StepContext) -> list[dict]:
        source = words.id
        text = work.answer.text if work.answer else ""
        try:
            payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
        except ValueError:
            context.notes.append(
                {"what": "rejected", "observation": source, "because": "answer was not JSON"}
            )
            return []
        raw = payload.get("candidates") if isinstance(payload, dict) else None
        if not isinstance(raw, list):
            context.notes.append(
                {"what": "rejected", "observation": source, "because": "candidates were missing"}
            )
            return []
        found = []
        if len(raw) > self._maximum:
            context.notes.append(
                {
                    "what": "candidate overflow",
                    "observation": source,
                    "omitted": len(raw) - self._maximum,
                }
            )
        for item in raw[: self._maximum]:
            candidate, problem = validate(
                item, source, text=words.input.content, scope=words.input.scope
            )
            if candidate is None:
                context.notes.append(
                    {"what": "rejected", "observation": source, "because": problem}
                )
                continue
            candidate["id"] = f"c{len(stored) + 1}"
            candidate["work"] = work.id
            stored.append(candidate)
            found.append(candidate)
            context.notes.append(
                {
                    "what": "candidate",
                    "id": candidate["id"],
                    "observation": source,
                    "status": candidate["status"],
                    "subject": candidate["subject"],
                    "attribute": candidate["attribute"],
                }
            )
        return found


DISCOVERY = ModuleSpec(
    id="perception.discovery",
    version="1.2",
    state_version=2,
    phases=(Phase.PERCEIVE,),
    build=Discovery,
    provides=frozenset({"discovery"}),
    uses=frozenset({"attention"}),
    services=frozenset({"generate"}),
    reads=frozenset({RecordType.OBSERVATIONS}),
    settings={
        "maximum_candidates": Setting(16, "Maximum proposals accepted per response"),
        "retry_minutes": Setting(
            5.0, "Wait after a service failure, doubled after each further failure"
        ),
    },
)
