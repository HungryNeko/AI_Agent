"""The `memory` tool: how the agent keeps its core memory and its long-term memories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from tools.memory import core, edges, records
from tools.memory.models import RELATIONS, STATUSES, TYPES

ACTIONS = ("add", "update", "forget", "list", "link", "supersede", "coreRead", "coreWrite")
WRITES = {"add", "update", "forget", "link", "supersede", "coreWrite"}


@dataclass(frozen=True)
class MemoryRequest:
    action: str
    id: str = ""
    content: str = ""
    fields: tuple[tuple[str, Any], ...] = ()  # description, type, importance, confidence, status, event_time
    parent: str = ""
    child: str = ""
    relation: str = ""
    filter_status: str = "active"
    filter_type: str = ""
    limit: int = 30

    @property
    def writes(self) -> bool:
        return self.action in WRITES


def parse(arguments: dict[str, Any]) -> MemoryRequest:
    action = str(arguments.get("action") or "").strip()
    if action not in ACTIONS:
        raise ValueError(f"memory action must be one of: {', '.join(ACTIONS)}.")
    fields = tuple(
        (name, arguments[name])
        for name in ("description", "type", "importance", "confidence", "status", "event_time")
        if arguments.get(name) not in (None, "")
    )
    try:
        limit = max(1, min(100, int(arguments.get("limit") or 30)))
    except (TypeError, ValueError) as exc:
        raise ValueError("memory limit must be a number.") from exc
    return MemoryRequest(
        action=action,
        id=str(arguments.get("id") or "").strip(),
        content=str(arguments.get("content") or ""),
        fields=fields,
        parent=str(arguments.get("parent") or "").strip(),
        child=str(arguments.get("child") or "").strip(),
        relation=str(arguments.get("relation") or "derived_from").strip(),
        filter_status=str(arguments.get("filterStatus") or "active").strip(),
        filter_type=str(arguments.get("filterType") or "").strip(),
        limit=limit,
    )


def execute(request: MemoryRequest, *, writable: bool, conversation_id: str = "") -> str:
    if request.writes and not writable:
        raise ValueError("memory can only be changed in a turn the user started, not by sub-agents, automations or wake-ups.")
    if request.action == "coreRead":
        return result({"core": core.read()})
    if request.action == "coreWrite":
        saved = core.write(request.content, by="agent")
        return result({"status": "saved", "version": saved["version"], "note": "Takes effect in the next conversation.", "event": "core"})
    if request.action == "list":
        found = records.listing(status=request.filter_status, type=request.filter_type or None, limit=request.limit)
        return result({"memories": [memory.public() for memory in found]})
    if request.action == "add":
        memory, created = records.add(
            request.content, source="llm", conversation_id=conversation_id, **dict(request.fields)
        )
        return result({"status": "saved" if created else "already stored", "memory": memory.public(), "event": "add"})
    if request.action == "update":
        require_id(request)
        fields = dict(request.fields)
        if request.content:
            fields["content"] = request.content
        return result({"status": "updated", "memory": records.update(request.id, **fields).public(), "event": "update"})
    if request.action == "forget":
        require_id(request)
        return result({"status": "forgotten" if records.forget(request.id) else "not found", "id": request.id, "event": "forget"})
    if request.action == "supersede":
        if not request.parent or not request.child:
            raise ValueError("memory supersede requires parent (the new memory) and child (the one it replaces).")
        records.supersede(request.child, request.parent)
        return result({"status": "superseded", "replaced": request.child, "by": request.parent, "event": "supersede"})
    if not request.parent or not request.child:
        raise ValueError("memory link requires parent and child memory ids.")
    edges.link(request.parent, request.child, request.relation)
    return result({"status": "linked", "parent": request.parent, "child": request.child, "relation": request.relation, "event": "link"})


def notice(request: MemoryRequest, result_text: str) -> tuple[str, str] | None:
    """What the user is told about a memory call: ("memory_changed" | "memory_used", text), or None when nothing happened."""

    try:
        payload = json.loads(result_text.split("\n", 1)[1])
    except (IndexError, ValueError):
        return None
    action = request.action
    memory = payload.get("memory") or {}
    status = str(payload.get("status") or "")
    if action == "coreRead":
        return "memory_used", "Read core memory"
    if action == "list":
        return "memory_used", f"Read memory ({len(payload.get('memories') or [])} items)"
    if action == "coreWrite":
        return "memory_changed", f"Core memory updated: {str(request.content).strip()[:300]}"
    if action == "add":
        return ("memory_changed", f"Saved to memory: {memory.get('content', '')}") if status == "saved" else None
    if action == "update":
        return "memory_changed", f"Memory updated: {memory.get('content', '')}"
    if action == "forget":
        return ("memory_changed", "Forgot a memory") if status == "forgotten" else None
    return "memory_changed", f"Memory {status or action}"


def require_id(request: MemoryRequest) -> None:
    if not request.id:
        raise ValueError(f"memory {request.action} requires id.")


def result(payload: dict[str, Any]) -> str:
    return "memoryResult:\n" + json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def schema_properties() -> dict[str, Any]:
    return {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "id": {"type": "string", "description": "Memory id (update, forget): the file name in the path of a rag result, backend/runtime/memory/structured/<id>.md, or from list."},
        "content": {"type": "string", "description": "The memory text (add, update) or the complete new core memory (coreWrite)."},
        "description": {"type": "string", "description": "Anything else that may matter to this memory."},
        "type": {"type": "string", "enum": list(TYPES), "description": "long_term: who the user is. short_term: something on a date. experience: how to do a task without repeating a mistake."},
        "importance": {"type": "integer", "description": "1-10, how much it matters."},
        "confidence": {"type": "integer", "description": "1-5, how sure you are it is true."},
        "status": {"type": "string", "enum": list(STATUSES)},
        "event_time": {"type": "string", "description": "When the event happens or happened (ISO date or time), not when you write it down."},
        "parent": {"type": "string", "description": "link: the memory something is derived from or that replaces; supersede: the new memory."},
        "child": {"type": "string", "description": "link: the derived or replaced memory; supersede: the memory that is replaced."},
        "relation": {"type": "string", "enum": list(RELATIONS)},
        "filterStatus": {"type": "string", "description": "list: status to list (default active)."},
        "filterType": {"type": "string", "description": "list: only this type."},
        "limit": {"type": "integer", "description": "list: how many (default 30)."},
    }
