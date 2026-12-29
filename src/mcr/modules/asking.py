"""What modules that ask an inference service have in common."""

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from mcr.records import ClaimValue, Topic, Work, WorkStatus


def may_ask_again(earlier: Sequence[Work], now: datetime, first_retry: timedelta) -> bool:
    """Whether a question may be put, given what became of it before.

    After a failure it waits, and twice as long after each further one.
    """
    if not earlier or earlier[-1].status in (WorkStatus.STALE, WorkStatus.DROPPED):
        return True
    if earlier[-1].status is not WorkStatus.FAILED:
        return False
    failures = [work for work in earlier if work.status is WorkStatus.FAILED and work.answer]
    if not earlier[-1].answer or not failures:
        return True  # The service was never at fault, for example after a restore.
    return now - earlier[-1].at >= first_retry * 2 ** (len(failures) - 1)


def written_object(work: Work) -> dict[str, Any] | None:
    """The JSON object in a written answer, or None if there is none.

    Models like to wrap it in a code fence or a sentence, which does no harm.
    """
    text = work.answer.text if work.answer else ""
    try:
        found = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def name(topic: Topic) -> str:
    return f"the {topic.attribute} of {topic.subject}"


def show(value: ClaimValue | None) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def quote(text: str) -> str:
    """Quoted, so that words from a message cannot pass for part of the question."""
    return json.dumps(text, ensure_ascii=False)
