"""Conversations and their events. Everything that touches these two tables is here.

A conversation is a header row (title, times, summary, the chat `state` the next turn needs) plus numbered events
(`seq` 0, 1, 2 ... is the index the UI and the branch/edit endpoints use). A turn only appends events, so saving
does not rewrite the history, and a page of events is a range query.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from agent.db.connection import connect, reading, transaction

SEARCH_TEXT_LIMIT = 20_000
HEADER_KEYS = {
    "id",
    "title",
    "title_auto",
    "created_at",
    "updated_at",
    "summary",
    "events",
    "state",
    "parameters",
    "parent_id",
    "parent_event_index",
}


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def search_text(value: Any) -> str:
    """Every string inside an event, lower-cased, for the history search."""

    parts: list[str] = []

    def walk(item: Any) -> None:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            for key, child in item.items():
                if key != "state":
                    walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    return " ".join(parts).lower()[:SEARCH_TEXT_LIMIT]


def blob(title: str, summary: str) -> str:
    return f"{title}\n{summary}".lower()


# ---------------------------------------------------------------- reading


def exists(conversation_id: str) -> bool:
    return connect().execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone() is not None


def event_rows(connection: sqlite3.Connection, conversation_id: str, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
    limit = -1 if end is None else max(0, end - start)
    rows = connection.execute(
        "SELECT data_json FROM events WHERE conversation_id = ? AND seq >= ? ORDER BY seq LIMIT ?",
        (conversation_id, start, limit),
    ).fetchall()
    return [json.loads(row["data_json"]) for row in rows]


def assemble(row: sqlite3.Row, events: list[dict[str, Any]] | None, *, with_state: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": row["id"],
        "title": row["title"],
        "title_auto": bool(row["title_auto"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "summary": row["summary"],
        "parameters": json.loads(row["parameters_json"]),
    }
    if row["parent_id"] is not None:
        data["parent_id"] = row["parent_id"]
        data["parent_event_index"] = row["parent_event_index"]
    data.update(json.loads(row["extra_json"]))
    if events is not None:
        data["events"] = events
    if with_state:
        data["state"] = json.loads(row["state_json"])
    return data


def get(conversation_id: str) -> dict[str, Any] | None:
    """The whole conversation as a dict (header, events, state), or None."""

    with reading() as connection:
        row = connection.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row is None:
            return None
        return assemble(row, event_rows(connection, conversation_id))


def get_page(conversation_id: str, start: int, end: int, *, with_state: bool) -> dict[str, Any] | None:
    """The header with only the events from `start` up to `end`, and the total count."""

    with reading() as connection:
        row = connection.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row is None:
            return None
        page = assemble(row, event_rows(connection, conversation_id, start, end), with_state=with_state)
        page["total_events"] = row["event_count"]
        return page


def state_of(conversation_id: str) -> dict[str, Any]:
    row = connect().execute("SELECT state_json FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return json.loads(row["state_json"]) if row else {}


def event_count(conversation_id: str) -> int:
    row = connect().execute("SELECT event_count FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return int(row["event_count"]) if row else 0


def revision(conversation_id: str) -> int:
    row = connect().execute("SELECT rev FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return int(row["rev"]) if row else 0


def list_summaries(*, limit: int, query: str = "") -> list[dict[str, Any]]:
    needle = query.strip().lower()
    sql = "SELECT id, title, created_at, updated_at, summary, event_count FROM conversations"
    arguments: list[Any] = []
    if needle:
        sql += (
            " WHERE instr(search_blob, ?) > 0 OR EXISTS ("
            "SELECT 1 FROM events WHERE events.conversation_id = conversations.id AND instr(events.search_text, ?) > 0)"
        )
        arguments += [needle, needle]
    sql += " ORDER BY updated_at DESC, id LIMIT ?"
    arguments.append(max(1, int(limit)))
    return [
        {
            "id": row["id"],
            "title": row["title"] or "Untitled",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "summary": row["summary"],
            "message_count": row["event_count"],
        }
        for row in connect().execute(sql, arguments).fetchall()
    ]


def all_ids() -> list[str]:
    return [row["id"] for row in connect().execute("SELECT id FROM conversations ORDER BY id").fetchall()]


def mentioned_elsewhere(conversation_id: str, needle: str) -> bool:
    """True when another conversation's events or state contain the text (a file path two conversations share)."""

    connection = connect()
    if connection.execute(
        "SELECT 1 FROM events WHERE conversation_id <> ? AND instr(data_json, ?) > 0 LIMIT 1", (conversation_id, needle)
    ).fetchone():
        return True
    return (
        connection.execute(
            "SELECT 1 FROM conversations WHERE id <> ? AND instr(state_json, ?) > 0 LIMIT 1", (conversation_id, needle)
        ).fetchone()
        is not None
    )


# ---------------------------------------------------------------- writing


def upsert_header(connection: sqlite3.Connection, conversation: dict[str, Any], *, event_count: int | None = None) -> None:
    """Create or update the header row from a conversation dict (its `events` are written separately)."""

    state = conversation.get("state") or {}
    extra = {key: value for key, value in conversation.items() if key not in HEADER_KEYS}
    title = str(conversation.get("title") or "Untitled")
    summary = str(conversation.get("summary") or "")
    count = event_count if event_count is not None else len(conversation.get("events") or [])
    connection.execute(
        """
        INSERT INTO conversations (id, title, title_auto, created_at, updated_at, summary, parent_id, parent_event_index,
                                   rev, event_count, state_json, parameters_json, extra_json, search_blob)
        VALUES (:id, :title, :title_auto, :created_at, :updated_at, :summary, :parent_id, :parent_event_index,
                :rev, :event_count, :state_json, :parameters_json, :extra_json, :search_blob)
        ON CONFLICT (id) DO UPDATE SET
            title = excluded.title, title_auto = excluded.title_auto, created_at = excluded.created_at,
            updated_at = excluded.updated_at, summary = excluded.summary, parent_id = excluded.parent_id,
            parent_event_index = excluded.parent_event_index, rev = excluded.rev, event_count = excluded.event_count,
            state_json = excluded.state_json, parameters_json = excluded.parameters_json,
            extra_json = excluded.extra_json, search_blob = excluded.search_blob
        """,
        {
            "id": str(conversation["id"]),
            "title": title,
            "title_auto": 1 if conversation.get("title_auto") else 0,
            "created_at": str(conversation.get("created_at") or conversation.get("updated_at") or ""),
            "updated_at": str(conversation.get("updated_at") or conversation.get("created_at") or ""),
            "summary": summary,
            "parent_id": conversation.get("parent_id"),
            "parent_event_index": conversation.get("parent_event_index"),
            "rev": int(state.get("rev") or 0) if isinstance(state, dict) else 0,
            "event_count": count,
            "state_json": dumps(state),
            "parameters_json": dumps(conversation.get("parameters") or []),
            "extra_json": dumps(extra),
            "search_blob": blob(title, summary),
        },
    )


def insert_events(connection: sqlite3.Connection, conversation_id: str, events: list[dict[str, Any]], first_seq: int) -> None:
    connection.executemany(
        "INSERT INTO events (conversation_id, seq, type, ts, search_text, data_json) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                conversation_id,
                first_seq + offset,
                str(event.get("type") or "event"),
                str(event.get("ts") or ""),
                search_text(event),
                dumps(event),
            )
            for offset, event in enumerate(events)
        ],
    )


def append_events(connection: sqlite3.Connection, conversation_id: str, events: list[dict[str, Any]]) -> int:
    """Add events at the end; returns the new event count."""

    count = connection.execute("SELECT event_count FROM conversations WHERE id = ?", (conversation_id,)).fetchone()["event_count"]
    insert_events(connection, conversation_id, events, count)
    return count + len(events)


def header_row(connection: sqlite3.Connection, conversation_id: str) -> sqlite3.Row | None:
    return connection.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()


def update(connection: sqlite3.Connection, conversation_id: str, **changes: Any) -> None:
    """Change some header fields: title, title_auto, updated_at, summary, state, parameters, event_count."""

    row = header_row(connection, conversation_id)
    if row is None:
        raise ValueError("conversation not found")
    title = changes.get("title", row["title"])
    summary = changes.get("summary", row["summary"])
    state = changes.get("state")
    columns = {
        "title": title,
        "title_auto": int(bool(changes.get("title_auto", row["title_auto"]))),
        "updated_at": changes.get("updated_at", row["updated_at"]),
        "summary": summary,
        "search_blob": blob(title, summary),
        "event_count": changes.get("event_count", row["event_count"]),
    }
    if state is not None:
        columns["state_json"] = dumps(state)
        columns["rev"] = int(state.get("rev") or 0)
    if "parameters" in changes:
        columns["parameters_json"] = dumps(changes["parameters"])
    assignments = ", ".join(f"{name} = ?" for name in columns)
    connection.execute(f"UPDATE conversations SET {assignments} WHERE id = ?", [*columns.values(), conversation_id])


def replace(conversation: dict[str, Any]) -> None:
    """Store a whole conversation dict, replacing the events it had."""

    events = list(conversation.get("events") or [])
    with transaction() as connection:
        upsert_header(connection, conversation, event_count=len(events))
        connection.execute("DELETE FROM events WHERE conversation_id = ?", (conversation["id"],))
        insert_events(connection, conversation["id"], events, 0)


def copy_events(connection: sqlite3.Connection, source_id: str, target_id: str, count: int) -> None:
    """The first `count` events of one conversation as the events of another (a branch)."""

    connection.execute(
        "INSERT INTO events (conversation_id, seq, type, ts, search_text, data_json) "
        "SELECT ?, seq, type, ts, search_text, data_json FROM events WHERE conversation_id = ? AND seq < ?",
        (target_id, source_id, count),
    )


def truncate_events(connection: sqlite3.Connection, conversation_id: str, keep: int) -> None:
    connection.execute("DELETE FROM events WHERE conversation_id = ? AND seq >= ?", (conversation_id, keep))


def delete(conversation_id: str) -> bool:
    """Remove the conversation; its events go with it (foreign key cascade)."""

    with transaction() as connection:
        return connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,)).rowcount > 0
