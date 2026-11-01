"""What a long-term memory is.

Long-term memories are searched through RAG (`rag_source.py`); the always-present core memory is a separate, small text
(`core.py`). A memory records when it was written, what it says, how sure we are of it and how often it is used:

- `type`: long_term (who the user is), short_term (something that happens on a date), experience (how to do a task
  without repeating a mistake).
- `importance` 1-10 is set when it is written; `confidence` 1-5 is how sure we are that it is true. A memory can be
  out of date and still be confident, so the two are separate.
- `status`: active, expired (out of date), superseded (replaced by `superseded_by`), needs_review (to be re-checked).
- `event_time`: when the event happens or happened, not when it was written down.
- `source`: who wrote it: user (asked for it or stated it), llm (the agent decided), tool (derived from tool output).
- Memories form a directed acyclic graph (the design's `parents` and `childs`) through edges (`edges.link`, kept only as
  edges so the two sides cannot disagree): derived_from (a reflection and what it was derived from), supersedes,
  contradicts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

TYPES = ("long_term", "short_term", "experience")
STATUSES = ("active", "expired", "superseded", "needs_review")
SOURCES = ("user", "llm", "tool")
RELATIONS = ("derived_from", "supersedes", "contradicts")
MAX_CONTENT_CHARS = 2000
HALF_LIFE_DAYS = 30.0


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_time(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


@dataclass
class Memory:
    id: str
    content: str  # the memory itself
    description: str = ""  # anything that may be important to this memory
    type: str = "long_term"  # long_term, short_term, experience
    importance: int = 5  # 1-10
    confidence: int = 3  # 1-5, how confident this memory is true and valid (out-of-date could still be confident)
    status: str = "active"  # active, expired (out of date), superseded, needs_review (the design's need_update)
    source: str = "llm"  # llm generated / user ...
    source_conversation_id: str = ""
    evidence: str = ""  # evidence_refs: a short excerpt of where it came from (the conversation may be deleted later)
    event_time: str = ""  # when the event will happen or happened (not when it was added to memory)
    created_at: str = field(default_factory=utc_now)  # date_time, UTC
    updated_at: str = field(default_factory=utc_now)  # last_updated_time
    last_used_at: str = ""  # last_used_time
    use_count: int = 0  # with last_used_at gives use_rate (lazy exponential decay, see `strength`)
    superseded_by: str = ""

    def to_value(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("id")
        return value

    @classmethod
    def from_value(cls, memory_id: str, value: dict[str, Any]) -> Memory:
        known = {name for name in cls.__dataclass_fields__ if name != "id"}
        return cls(id=memory_id, **{key: item for key, item in value.items() if key in known})

    def public(self, now: datetime | None = None) -> dict[str, Any]:
        return {**asdict(self), "strength": round(strength(self, now), 3)}


def strength(memory: Memory, now: datetime | None = None) -> float:
    """Importance that fades with disuse (lazy exponential decay, computed when read) and grows a little with use."""

    current = now or datetime.now(UTC)
    touched = parse_time(memory.last_used_at) or parse_time(memory.created_at) or current
    days = max(0.0, (current - touched).total_seconds() / 86400)
    return memory.importance * 0.5 ** (days / HALF_LIFE_DAYS) * (1 + 0.1 * math.log1p(memory.use_count))
