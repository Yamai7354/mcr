"""Versioned candidate IR for open-ended discovery. Candidates are not beliefs.

Design: docs/phase-4-contracts.md C1.
"""

import math
from typing import Any

from mcr.records import Claim, ClaimValue

IR_VERSION = 1
MODALITIES = frozenset({"asserted", "question", "hypothetical", "uncertain"})
POLARITIES = frozenset({"affirmed", "negated"})
VALUE_TYPES = {"str": str, "int": int, "float": float, "bool": bool}


def validate(
    raw: Any, source: str, *, text: str | None = None, scope: str = ""
) -> tuple[dict[str, Any] | None, str]:
    """Return a normalized candidate, or None and the reason it was rejected."""
    if not isinstance(raw, dict):
        return None, "candidate is not an object"
    subject = raw.get("subject")
    attribute = raw.get("attribute")
    if not isinstance(subject, str) or not subject.strip():
        return None, "subject is missing"
    if not isinstance(attribute, str) or not attribute.strip():
        return None, "attribute is missing"
    modality = raw.get("modality", "asserted")
    polarity = raw.get("polarity", "affirmed")
    if not isinstance(modality, str) or modality not in MODALITIES:
        return None, f"unsupported modality {modality}"
    if not isinstance(polarity, str) or polarity not in POLARITIES:
        return None, f"unsupported polarity {polarity}"
    value, value_type, problem = _value(raw.get("value"), raw.get("value_type"))
    if problem:
        return None, problem
    confidence = raw.get("confidence", 0.0)
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        return None, "confidence must be from 0 to 1"
    span = raw.get("span")
    if span is not None and (
        not isinstance(span, list | tuple)
        or len(span) != 2
        or not all(type(n) is int and n >= 0 for n in span)
        or span[0] >= span[1]
        or (text is not None and span[1] > len(text))
    ):
        return None, "span must be two ordered offsets within the source"
    if raw.get("provenance", "generated") != "generated":
        return None, "generated candidate cannot designate its own evidence authority"
    if text is not None and span is None and modality not in {"question", "hypothetical"}:
        return None, "an assertion requires a source span"
    if text is not None and span is not None and not text[span[0] : span[1]].strip():
        return None, "source span is empty"
    candidate = {
        "version": IR_VERSION,
        "source": source,
        "span": list(span) if span else None,
        "subject": subject.strip(),
        "attribute": attribute.strip(),
        "value": value,
        "value_type": value_type,
        "confidence": float(confidence),
        "uncertainty": str(raw.get("uncertainty") or ""),
        "scope": str(raw.get("scope") or ""),
        "time": str(raw.get("time") or ""),
        "polarity": polarity,
        "modality": modality,
        "provenance": "generated",
        "source_scope": scope,
        "excerpt": text[span[0] : span[1]] if text is not None and span else None,
        "status": "tentative",
    }
    if modality in {"question", "hypothetical"}:
        candidate["status"] = "discarded"
        candidate["because"] = "a question or hypothetical is not a fact"
    # Structural validation and source binding cannot establish semantic entailment.
    # Only independently supplied evidence can settle an open-ended candidate.
    return candidate, ""


def as_claim(candidate: dict[str, Any]) -> Claim | None:
    """A validated or tentative candidate may become a claim. It is never host evidence."""
    if candidate.get("status") == "discarded":
        return None
    if candidate.get("scope") not in ("", candidate.get("source_scope")) or candidate.get("time"):
        return None  # Claim cannot represent these qualifiers without losing meaning.
    if candidate.get("excerpt") is None:
        return None  # An unbound IR is not a reading.
    if candidate.get("polarity") == "negated" and not isinstance(candidate["value"], bool):
        return None  # A non-boolean negation is not a positive assertion.
    value = candidate["value"]
    if candidate.get("polarity") == "negated" and isinstance(value, bool):
        value = not value
    return Claim(candidate["subject"], candidate["attribute"], value, tentative=True)


def _value(value: Any, declared: Any) -> tuple[ClaimValue | None, str, str]:
    if declared is None:
        declared = type(value).__name__ if value is not None else ""
    if not isinstance(declared, str) or declared not in VALUE_TYPES:
        return None, "", f"unsupported value type {declared}"
    expected = VALUE_TYPES[declared]
    if type(value) is not expected:
        if declared == "float" and type(value) is int:
            try:
                converted = float(value)
            except OverflowError:
                return None, "", "value must be finite"
            return converted, "float", ""
        return None, "", "value does not match its declared type"
    if type(value) is float and not math.isfinite(value):
        return None, "", "value must be finite"
    return value, declared, ""
