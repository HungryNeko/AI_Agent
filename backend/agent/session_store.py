"""Conversation storage: the functions the rest of the application uses to save and read conversations.

The data is in SQLite (`agent/db/`): one header row per conversation and its events as numbered rows, so saving a
turn appends events instead of rewriting the whole history, and listing, searching and paging are queries. Files that
belong to a conversation live in its folder (`agent/layout.py`) and are removed together with it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from agent import conversation_files, layout, titles
from agent.conversation_state import (  # noqa: F401 - re-exported: other modules and tests use them from here
    SUMMARY_LIMIT,
    TITLE_LIMIT,
    compact_state,
    events_to_transcript,
    make_title,
    plan_from_events,
    rewind_state,
    sanitize_title_text,
    slice_messages,
    trim_text,
)
from agent.db import conversations as store
from agent.db import transaction
from tools.code import parameters as parameterSave


# State keys that apply to one turn only (the server sets them for a wake-up or an automation) and are never saved.
TURN_ONLY_STATE = {"memory_readonly", "blocked_tools"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def create_conversation_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid4().hex[:8]}"


def validate_id(conversation_id: str) -> str:
    """The id, or ValueError("invalid conversation id")."""

    return layout.valid_id(conversation_id)


def conversation_exists(conversation_id: str) -> bool:
    return store.exists(validate_id(conversation_id))


# ---------------------------------------------------------------- reading


def list_conversations(*, limit: int = 50, query: str = "") -> list[dict[str, Any]]:
    return store.list_summaries(limit=limit, query=query)


def read_conversation(conversation_id: str) -> dict[str, Any]:
    clean = validate_id(conversation_id)
    conversation = store.get(clean)
    if conversation is not None:
        return conversation
    now = utc_now()
    return {"id": clean, "title": "Untitled", "created_at": now, "updated_at": now, "summary": "", "events": [], "state": {}}


def read_conversation_page(
    conversation_id: str,
    *,
    limit: int,
    before: int | None = None,
    since: int | None = None,
    include_state: bool = True,
) -> dict[str, Any]:
    """Return a window of events ending before ``before`` (or at the end), newest last.

    ``since`` instead returns everything from that index on, which lets a client that
    already holds the older part refresh just the tail.
    """

    clean = validate_id(conversation_id)
    total = store.event_count(clean)
    end = total if before is None else max(0, min(int(before), total))
    start = max(0, end - max(1, int(limit)))
    if since is not None:
        end = total
        start = max(0, min(int(since), total))
    page = store.get_page(clean, start, end, with_state=include_state)
    if page is None:
        return {**read_conversation(clean), "event_offset": 0, "total_events": 0, "has_more": False}
    page["event_offset"] = start
    page["total_events"] = total
    page["has_more"] = start > 0
    return page


def conversation_events(conversation_id: str) -> int:
    """How many events the conversation holds (0 when it does not exist)."""

    return store.event_count(validate_id(conversation_id))


def current_rev(conversation_id: str) -> int:
    """Revision of the saved chat state; clients send theirs so stale state can be detected."""

    return store.revision(validate_id(conversation_id))


def state_of(conversation_id: str) -> dict[str, Any]:
    return store.state_of(validate_id(conversation_id))


# ---------------------------------------------------------------- writing


def save_turn(
    conversation_id: str,
    *,
    user_text: str,
    turn_events: list[dict[str, Any]],
    state: dict[str, Any],
    attachments: list[dict[str, Any]] | None = None,
    user_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one turn (the user's message and the events it produced) and store the new chat state.

    Returns the conversation header with `event_count` (not the events: they are not read back).
    """

    clean = validate_id(conversation_id)
    now = utc_now()
    user_event: dict[str, Any] = {"type": "user", "text": user_text, "ts": now}
    if attachments:
        user_event["attachments"] = attachments
    if user_extra:
        user_event.update(user_extra)
    new_events = [user_event]
    for event in turn_events:
        public_event = {key: value for key, value in event.items() if key != "state"}
        public_event.setdefault("ts", now)
        new_events.append(public_event)
    parameters = parameterSave.list_parameters(clean)
    state = {key: value for key, value in state.items() if key not in TURN_ONLY_STATE}

    with transaction() as connection:
        row = store.header_row(connection, clean)
        current = store.assemble(row, None) if row is not None else {"id": clean, "created_at": now}
        was_empty = row is None or row["event_count"] == 0
        # Turns that did not stamp a new revision (stopped/failed) keep the saved one.
        state = dict(state)
        state.setdefault("rev", int(current.get("state", {}).get("rev") or 0))
        current.update(
            {
                "id": clean,
                "title": make_title(titles.heuristic_title(user_text) or user_text) if was_empty else current.get("title") or make_title(user_text),
                "title_auto": True if was_empty else current.get("title_auto", False),
                "updated_at": now,
                "summary": state.get("conversation_summary") or current.get("summary") or "",
                "state": state,
                "parameters": parameters,
            }
        )
        existing = row["event_count"] if row is not None else 0
        store.upsert_header(connection, current, event_count=existing)
        total = store.append_events(connection, clean, new_events)
        store.update(connection, clean, event_count=total)
        current["event_count"] = total
    return current


def add_event(conversation_id: str, event: dict[str, Any], *, state_updates: dict[str, Any] | None = None, parameters: list | None = None) -> dict[str, Any]:
    """Append one event outside a turn (a parameter was deleted ...), optionally merging keys into the chat state."""

    clean = validate_id(conversation_id)
    with transaction() as connection:
        row = store.header_row(connection, clean)
        if row is None:
            raise ValueError("conversation not found")
        state = dict(store.state_of(clean))
        state.update(state_updates or {})
        stored = {**event, "ts": event.get("ts") or utc_now()}
        total = store.append_events(connection, clean, [stored])
        changes: dict[str, Any] = {"state": state, "event_count": total, "updated_at": utc_now()}
        if parameters is not None:
            changes["parameters"] = parameters
        store.update(connection, clean, **changes)
    return read_conversation(clean)


def merge_state(conversation_id: str, updates: dict[str, Any]) -> None:
    """Add keys to the saved chat state (the server remembers a user's choice, such as allowing library changes)."""

    clean = validate_id(conversation_id)
    with transaction() as connection:
        if store.header_row(connection, clean) is None:
            return
        state = dict(store.state_of(clean))
        state.update(updates)
        store.update(connection, clean, state=state)


def set_auto_title(conversation_id: str, title: str) -> None:
    """Apply a generated title unless the user renamed the conversation meanwhile."""

    clean = validate_id(conversation_id)
    with transaction() as connection:
        row = store.header_row(connection, clean)
        if row is None or not row["title_auto"]:
            return
        store.update(connection, clean, title=make_title(title))


def set_title(conversation_id: str, title: str, *, summary: str | None = None) -> None:
    """Name a conversation, creating it when it does not exist yet (an automation's run history)."""

    clean = validate_id(conversation_id)
    now = utc_now()
    with transaction() as connection:
        if store.header_row(connection, clean) is None:
            store.upsert_header(connection, {"id": clean, "title": title, "created_at": now, "updated_at": now, "summary": summary or ""}, event_count=0)
            return
        changes: dict[str, Any] = {"title": title}
        if summary is not None:
            changes["summary"] = summary
        store.update(connection, clean, **changes)


def rename_conversation(conversation_id: str, title: str) -> dict[str, Any]:
    clean = validate_id(conversation_id)
    with transaction() as connection:
        store.update(connection, clean, title=make_title(title), title_auto=False, updated_at=utc_now())
    return read_conversation(clean)


def set_plan_decision(conversation_id: str, decision: str) -> dict[str, Any]:
    if decision not in {"approved", "rejected"}:
        raise ValueError("plan decision must be approved or rejected")
    clean = validate_id(conversation_id)
    with transaction() as connection:
        if store.header_row(connection, clean) is None:
            raise ValueError("conversation has no plan to review")
        state = dict(store.state_of(clean))
        plan = dict(state.get("plan") or {})
        if not plan.get("content"):
            raise ValueError("conversation has no plan to review")
        plan["status"] = decision
        state["plan"] = plan
        now = utc_now()
        event = {
            "type": "plan_decision",
            "decision": decision,
            "text": "Plan approved for Agent mode." if decision == "approved" else "Plan rejected.",
            "ts": now,
        }
        total = store.append_events(connection, clean, [event])
        store.update(connection, clean, state=state, event_count=total, updated_at=now)
    return read_conversation(clean)


def clear_plan(conversation_id: str) -> dict[str, Any]:
    clean = validate_id(conversation_id)
    with transaction() as connection:
        state = dict(store.state_of(clean))
        state["plan"] = None
        store.update(connection, clean, state=state, updated_at=utc_now())
    return read_conversation(clean)


def compress_conversation(conversation_id: str) -> dict[str, Any]:
    clean = validate_id(conversation_id)
    with transaction() as connection:
        conversation = read_conversation(clean)
        if store.header_row(connection, clean) is None:
            raise ValueError("conversation not found")
        compacted = compact_state(dict(conversation.get("state") or {}), conversation.get("events") or [])
        store.update(connection, clean, state=compacted, summary=compacted.get("conversation_summary", ""), updated_at=utc_now())
    return read_conversation(clean)


def truncate_conversation(conversation_id: str, event_index: int) -> dict[str, Any]:
    """Drop a user message and everything after it so that the turn can be re-run."""

    clean = validate_id(conversation_id)
    with transaction() as connection:
        conversation = read_conversation(clean)
        events = list(conversation.get("events") or [])
        if event_index < 0 or event_index >= len(events):
            raise ValueError("event index is out of range")
        if events[event_index].get("type") != "user":
            raise ValueError("only a user message can be edited")
        kept = events[:event_index]
        state = rewind_state(conversation, kept)
        state["conversation_id"] = clean
        state["parameters"] = parameterSave.list_parameters(clean)
        store.truncate_events(connection, clean, event_index)
        store.update(connection, clean, state=state, summary=state.get("conversation_summary", ""), event_count=event_index, updated_at=utc_now())
    return read_conversation(clean)


def branch_conversation(conversation_id: str, event_index: int, *, before: bool = False) -> dict[str, Any]:
    """Copy a conversation up to (and including) an event into a brand-new conversation.

    With ``before=True`` the event itself is left out, which is how forking from a
    user message works: the new conversation ends right before that message.
    """

    source_id = validate_id(conversation_id)
    source = read_conversation(source_id)
    events = list(source.get("events") or [])
    if event_index < 0 or event_index >= len(events):
        raise ValueError("branch event index is out of range")
    cut = event_index if before else event_index + 1
    branch_events = events[:cut]
    branch_id = create_conversation_id()
    state = rewind_state(source, branch_events)
    entries = []
    for event in branch_events:
        if event.get("type") == "parameters_changed":
            entries = event.get("parameters", [])
    parameterSave.clone_parameters(source_id, branch_id, entries)
    state["conversation_id"] = branch_id
    state["parameters"] = parameterSave.list_parameters(branch_id)
    now = utc_now()
    branch = {
        "id": branch_id,
        "title": make_title(f"Branch: {source.get('title') or 'Untitled'}"),
        "title_auto": False,
        "created_at": now,
        "updated_at": now,
        "summary": state.get("conversation_summary", ""),
        "events": branch_events,
        "state": state,
        "parameters": state["parameters"],
        "parent_id": source_id,
        "parent_event_index": event_index,
    }
    # Attached files are copied into the branch's own folder: deleting either conversation must not break the other.
    branch = conversation_files.copy_uploads_for_branch(source_id, branch_id, branch)
    store.replace(branch)
    return branch


def write_conversation(conversation: dict[str, Any]) -> None:
    """Store a whole conversation dict, replacing its events (imports and tests; turns use `save_turn`)."""

    conversation = dict(conversation)
    conversation["id"] = validate_id(str(conversation.get("id") or create_conversation_id()))
    now = utc_now()
    conversation.setdefault("created_at", now)
    conversation.setdefault("updated_at", now)
    store.replace(conversation)


def delete_conversation(conversation_id: str) -> None:
    """Delete the conversation and every file that belongs to it. Memory, knowledge and skills are not touched."""

    clean = validate_id(conversation_id)
    conversation_files.delete_conversation(clean, lambda: store.delete(clean))
