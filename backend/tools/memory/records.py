"""Reading and writing long-term memories (the ("memory",) namespace)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from tools.memory import edges
from tools.memory.backend import get_store
from tools.memory.models import MAX_CONTENT_CHARS, SOURCES, STATUSES, TYPES, Memory, parse_time, strength, utc_now  # noqa: F401

NAMESPACE = ("memory",)
EXPIRY_GRACE = timedelta(days=1)  # a short-term memory expires this long after its event
LIMIT = 100_000
EDITABLE = {"content", "description", "type", "importance", "confidence", "status", "event_time"}


def clean_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Validate the fields a caller may set; raises ValueError naming the problem."""

    clean: dict[str, Any] = {}
    if "content" in fields:
        content = str(fields["content"] or "").strip()
        if not content:
            raise ValueError("memory content must not be empty.")
        if len(content) > MAX_CONTENT_CHARS:
            raise ValueError(f"memory content is limited to {MAX_CONTENT_CHARS} characters.")
        clean["content"] = content
    if "description" in fields:
        clean["description"] = str(fields["description"] or "").strip()[:500]
    if "type" in fields:
        if fields["type"] not in TYPES:
            raise ValueError(f"memory type must be one of: {', '.join(TYPES)}.")
        clean["type"] = fields["type"]
    if "status" in fields:
        if fields["status"] not in STATUSES:
            raise ValueError(f"memory status must be one of: {', '.join(STATUSES)}.")
        clean["status"] = fields["status"]
    if "importance" in fields:
        clean["importance"] = bounded(fields["importance"], 1, 10, "importance")
    if "confidence" in fields:
        clean["confidence"] = bounded(fields["confidence"], 1, 5, "confidence")
    if "event_time" in fields:
        value = str(fields["event_time"] or "").strip()
        if value and parse_time(value) is None:
            raise ValueError("event_time must be an ISO date or time such as 2026-11-06 or 2026-11-06T15:00:00Z.")
        clean["event_time"] = value
    return clean


def bounded(value: Any, low: int, high: int, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number between {low} and {high}.") from exc
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return number


def get(memory_id: str) -> Memory | None:
    item = get_store().get(NAMESPACE, memory_id)
    return Memory.from_value(memory_id, item.value) if item else None


def save(memory: Memory) -> None:
    get_store().put(NAMESPACE, memory.id, memory.to_value())


def add(content: str, *, source: str = "llm", conversation_id: str = "", evidence: str = "", **fields: Any) -> tuple[Memory, bool]:
    """Create a memory. Returns (memory, created); the same text already stored as an active memory is returned instead."""

    if source not in SOURCES:
        raise ValueError(f"memory source must be one of: {', '.join(SOURCES)}.")
    clean = clean_fields({"content": content, **fields})
    duplicate = find_active(clean["content"])
    if duplicate is not None:
        return duplicate, False
    memory = Memory(
        id=uuid.uuid4().hex[:12],
        source=source,
        source_conversation_id=conversation_id,
        evidence=evidence[:500],
        **clean,
    )
    save(memory)
    bump_counter(1)
    return memory, True


def find_active(content: str) -> Memory | None:
    wanted = " ".join(content.lower().split())
    for memory in all_memories(status="active"):
        if " ".join(memory.content.lower().split()) == wanted:
            return memory
    return None


def update(memory_id: str, **fields: Any) -> Memory:
    memory = get(memory_id)
    if memory is None:
        raise ValueError(f"memory not found: {memory_id}")
    unknown = set(fields) - EDITABLE
    if unknown:
        raise ValueError(f"memory fields that cannot be changed: {', '.join(sorted(unknown))}.")
    for key, value in clean_fields(fields).items():
        setattr(memory, key, value)
    memory.updated_at = utc_now()
    save(memory)
    return memory


def supersede(old_id: str, new_id: str) -> None:
    """`new_id` replaces `old_id`: the old one stays (for history) but is no longer searched."""

    old = get(old_id)
    if old is None or get(new_id) is None:
        raise ValueError("both memories must exist.")
    edges.link(new_id, old_id, "supersedes")
    old.status = "superseded"
    old.superseded_by = new_id
    old.updated_at = utc_now()
    save(old)


def forget(memory_id: str) -> bool:
    if get(memory_id) is None:
        return False
    get_store().delete(NAMESPACE, memory_id)
    edges.remove_for(memory_id)
    return True


def all_memories(*, status: str | None = None, type: str | None = None) -> list[Memory]:
    filters = {key: value for key, value in (("status", status), ("type", type)) if value}
    items = get_store().search(NAMESPACE, filter=filters or None, limit=LIMIT)
    return [Memory.from_value(item.key, item.value) for item in items]


def expire_due(now: datetime | None = None) -> int:
    """Mark short-term memories whose event is over as expired. Cheap; called before listing and indexing."""

    current = now or datetime.now(UTC)
    changed = 0
    for memory in all_memories(status="active", type="short_term"):
        event = parse_time(memory.event_time)
        if event is not None and event + EXPIRY_GRACE < current:
            memory.status = "expired"
            memory.updated_at = utc_now()
            save(memory)
            changed += 1
    return changed


def listing(*, status: str = "active", type: str | None = None, limit: int = 30) -> list[Memory]:
    expire_due()
    found = all_memories(status=status or None, type=type)
    found.sort(key=strength, reverse=True)
    return found[: max(1, limit)]


def touch(memory_ids: list[str]) -> None:
    """Record that these memories were used (they came back from a search)."""

    now = utc_now()
    for memory_id in dict.fromkeys(memory_ids):
        memory = get(memory_id)
        if memory is not None:
            memory.use_count += 1
            memory.last_used_at = now
            save(memory)


# Memories written since the last maintenance, so that it can run every N additions.
COUNTER_NAMESPACE = ("memory_meta",)


def bump_counter(amount: int) -> int:
    item = get_store().get(COUNTER_NAMESPACE, "since_maintenance")
    total = int((item.value if item else {}).get("count", 0)) + amount
    get_store().put(COUNTER_NAMESPACE, "since_maintenance", {"count": total})
    return total


def reset_counter() -> None:
    get_store().put(COUNTER_NAMESPACE, "since_maintenance", {"count": 0})


def counter() -> int:
    item = get_store().get(COUNTER_NAMESPACE, "since_maintenance")
    return int((item.value if item else {}).get("count", 0))
