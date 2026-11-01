"""The parts of a conversation that are pure logic: rewinding the chat state to an earlier event, compressing it,
reading the plan out of the events, and titles. No file or database access, so they are easy to test."""

from __future__ import annotations

import re
from typing import Any

SUMMARY_LIMIT = 12_000
TITLE_LIMIT = 80


def rewind_state(source: dict[str, Any], kept_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Rebuild the chat state as it was after ``kept_events``.

    When the saved message list still lines up with the events, it is cut at the
    exact turn boundary. Otherwise (compressed or mid-turn cuts) the kept events are
    folded into a summary, like a manual compression.
    """

    source_events = list(source.get("events") or [])
    state = dict(source.get("state") or {})
    sliced = slice_messages(state, source_events, kept_events)
    if sliced is not None:
        state["messages"] = sliced
        state["web_search_results"] = []
        state["rag_results"] = []
        state.pop("injected_results", None)
        state.pop("plan_sent", None)  # unknown which message carried the plan after a cut: show it again
        state["tool_events"] = []
        state["response"] = ""
        state["conversation_summary"] = ""
    else:
        state["conversation_summary"] = ""
        state = compact_state(state, kept_events)
    if not any(event.get("type") == "user" for event in kept_events):
        state["tools_announced"] = False
    state["question_pending"] = None
    state["tool_error"] = ""
    plan = plan_from_events(kept_events)
    if plan:
        state["plan"] = plan
    else:
        state.pop("plan", None)
    state["todos"] = todos_from_events(kept_events)
    return state


def slice_messages(
    state: dict[str, Any],
    source_events: list[dict[str, Any]],
    kept_events: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    messages = list(state.get("messages") or [])
    user_positions = [i for i, message in enumerate(messages) if isinstance(message, dict) and message.get("role") == "user"]
    total_turns = sum(1 for event in source_events if event.get("type") == "user")
    if state.get("conversation_summary") or len(user_positions) != total_turns:
        return None
    # The cut must sit on a turn boundary: the next source event starts a new turn.
    next_event = source_events[len(kept_events)] if len(kept_events) < len(source_events) else None
    if next_event is not None and next_event.get("type") != "user":
        return None
    keep_turns = sum(1 for event in kept_events if event.get("type") == "user")
    if keep_turns >= total_turns:
        return messages
    return messages[: user_positions[keep_turns]]


def todos_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The checklist as the last `todos_updated` event left it."""

    todos: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") == "todos_updated":
            todos = list(event.get("todos") or [])
    return todos


def plan_from_events(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    plan: dict[str, Any] | None = None
    for event in events:
        kind = event.get("type")
        if kind in {"plan_updated", "plan_ready"}:
            plan = {
                "name": event.get("name") or "implementation-plan",
                "content": event.get("content") or "",
                "status": event.get("status") or ("ready" if kind == "plan_ready" else "draft"),
            }
        elif kind == "plan_decision" and plan:
            plan = {**plan, "status": event.get("decision") or plan.get("status")}
    return plan


def compact_state(state: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    summary_parts = []
    existing = str(state.get("conversation_summary") or "").strip()
    if existing:
        summary_parts.append(existing)
    summary_parts.append(events_to_transcript(events))
    summary = trim_text("\n\n".join(part for part in summary_parts if part), SUMMARY_LIMIT)

    system_messages = [
        message
        for message in state.get("messages") or []
        if isinstance(message, dict) and message.get("role") == "system"
    ]
    compacted = dict(state)
    compacted["messages"] = system_messages[:1]
    compacted["conversation_summary"] = summary
    compacted["web_search_results"] = []
    compacted["rag_results"] = []
    compacted.pop("injected_results", None)  # the history is gone, so results and plan must be shown again
    compacted.pop("plan_sent", None)
    compacted["tool_events"] = []
    compacted["response"] = ""
    return compacted


def events_to_transcript(events: list[dict[str, Any]]) -> str:
    lines = []
    for event in events:
        event_type = str(event.get("type") or "event")
        if event_type not in {
            "user",
            "assistant",
            "assistant_progress",
            "tool_call",
            "question_required",
            "error",
            "approval_required",
            "ai_review",
        }:
            continue
        text = str(event.get("text") or event.get("question") or "").strip()
        if not text:
            continue
        lines.append(f"{event_type}: {text}")
    return "\n".join(lines)


def make_title(text: str) -> str:
    clean = sanitize_title_text(text)
    return trim_text(clean, TITLE_LIMIT) or "Untitled"


def sanitize_title_text(text: str) -> str:
    clean = re.sub(r"!\[[^\]]*]\([^)]*\)", " ", text)
    clean = re.sub(r"\[[^\]]+]\([^)]*\)", " ", clean)
    clean = re.sub(r"https?://\S+", " ", clean)
    clean = re.sub(r"`{1,3}[^`]*`{1,3}", " ", clean)
    clean = clean.replace("#", " ").replace("*", " ").replace("_", " ")
    clean = " ".join(clean.split()).strip(" -:|,.;")
    if not clean or clean.lower().startswith(("backend/runtime/uploads", "data:image/")):
        return ""
    return clean


def trim_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 20].rstrip() + "\n...[truncated]"
