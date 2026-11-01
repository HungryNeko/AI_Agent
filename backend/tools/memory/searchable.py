"""The structured memories as documents for the RAG index, and the bookkeeping when a search uses them."""

from __future__ import annotations

from dataclasses import dataclass

from tools.memory import records

PATH_PREFIX = "backend/runtime/memory/structured/"


@dataclass(frozen=True)
class SearchableMemory:
    id: str
    path: str  # a virtual project-relative path: the cite tag and the index key
    text: str
    mtime_ns: int
    size: int


def items() -> list[SearchableMemory]:
    """Active memories only; superseded and expired ones stay stored but are not found by a search."""

    records.expire_due()
    found = []
    for memory in records.all_memories(status="active"):
        header = f"[{memory.type.replace('_', ' ')} memory, importance {memory.importance}/10, confidence {memory.confidence}/5"
        header += f", event {memory.event_time}]" if memory.event_time else "]"
        text = f"{header}\n{memory.content}" + (f"\n{memory.description}" if memory.description else "")
        stamp = records.parse_time(memory.updated_at)
        found.append(
            SearchableMemory(
                memory.id,
                f"{PATH_PREFIX}{memory.id}.md",
                text,
                int(stamp.timestamp() * 1_000_000_000) if stamp else 0,
                len(text),
            )
        )
    return found


def touch_paths(paths: list[str]) -> None:
    """Search results came back from these paths: count a use for each memory among them."""

    ids = [path[len(PATH_PREFIX) : -3] for path in paths if path.replace("\\", "/").startswith(PATH_PREFIX) and path.endswith(".md")]
    if ids:
        records.touch(ids)
