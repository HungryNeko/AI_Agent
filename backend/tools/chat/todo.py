"""The checklist the agent keeps for a multi-step task: it lists the steps first and ticks them off as it goes.

Actions: `set` (send the whole list), `get` (read it back with the times), `clear` (close it; an empty `items` does the
same). The list lives in the chat state; the graph applies a request with `apply`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

STATUSES = ("pending", "running", "done")
ACTIONS = ("set", "get", "clear")
MAX_ITEMS = 20
MAX_TITLE_CHARS = 200


@dataclass(frozen=True)
class TodoItem:
    id: str
    title: str
    status: str = "pending"


@dataclass(frozen=True)
class TodoRequest:
    action: str = "set"
    items: tuple[TodoItem, ...] = ()


STATUS_WORDS = {
    "completed": "done", "complete": "done", "finished": "done", "success": "done", "succeeded": "done", "ok": "done",
    "in_progress": "running", "in-progress": "running", "in progress": "running", "active": "running", "started": "running", "doing": "running", "working": "running",
    "todo": "pending", "not_started": "pending", "queued": "pending", "waiting": "pending", "open": "pending",
}


def parse(arguments: dict[str, Any]) -> TodoRequest:
    action = str(arguments.get("action") or "").strip()
    raw = arguments.get("items")
    if action and action not in ACTIONS:
        raise ValueError(f"todo action must be one of: {', '.join(ACTIONS)}.")
    if action in {"get", "clear"}:
        return TodoRequest(action)
    if raw is None:
        raise ValueError("todo requires an items array (or action get / clear).")
    if not isinstance(raw, list):
        raise ValueError("todo items must be an array.")
    if not raw:
        return TodoRequest("clear")  # an empty list closes the checklist
    if len(raw) > MAX_ITEMS:
        raise ValueError(f"todo accepts at most {MAX_ITEMS} items.")
    items = []
    seen: set[str] = set()
    for number, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError("every todo item must be an object with title and status.")
        title = str(entry.get("title") or "").strip()
        status = str(entry.get("status") or "pending").strip().lower()
        status = STATUS_WORDS.get(status, status)  # completed, in_progress ... mean what they say
        if not title:
            raise ValueError("every todo item needs a title.")
        if status not in STATUSES:
            raise ValueError(f"todo status must be one of: {', '.join(STATUSES)}.")
        item_id = str(entry.get("id") or number).strip()[:40] or str(number)
        if item_id in seen:
            raise ValueError(f"duplicate todo id: {item_id}.")
        seen.add(item_id)
        items.append(TodoItem(item_id, title[:MAX_TITLE_CHARS], status))
    if sum(1 for item in items if item.status == "running") > 1:
        raise ValueError("only one todo item can be running at a time.")
    return TodoRequest("set", tuple(items))


def apply(request: TodoRequest, previous: list[dict[str, str]], now: datetime | None = None) -> tuple[list[dict[str, str]], str]:
    """The checklist after the request and the text the model reads. `get` leaves it unchanged."""

    if request.action == "get":
        return previous, describe(previous)
    if request.action == "clear":
        return [], "todoResult: checklist closed."
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds").replace("+00:00", "Z")
    before = {item["id"]: item for item in previous}
    todos = []
    for item in request.items:
        old = before.get(item.id, {})
        entry = {"id": item.id, "title": item.title, "status": item.status}
        started = old.get("started_at") or (stamp if item.status != "pending" else "")
        if started:
            entry["started_at"] = started
        if item.status == "done":
            entry["finished_at"] = old.get("finished_at") if old.get("status") == "done" and old.get("finished_at") else stamp
        todos.append(entry)
    return todos, saved_text(todos)


def saved_text(todos: list[dict[str, str]]) -> str:
    counts = {status: sum(1 for item in todos if item["status"] == status) for status in STATUSES}
    summary = f"{counts['done']} done, {counts['running']} running, {counts['pending']} pending"
    running = next((item["title"] for item in todos if item["status"] == "running"), "")
    pending = next((item["title"] for item in todos if item["status"] == "pending"), "")
    if not running and not pending:
        return f"todoResult: checklist saved ({summary}). All steps are done; close it with action clear when you no longer need it."
    parts = [f"Running: {running}." if running else "", f"Next: {pending}." if pending else ""]
    return f"todoResult: checklist saved ({summary}). {' '.join(part for part in parts if part)}"


def describe(todos: list[dict[str, str]]) -> str:
    if not todos:
        return "todoResult: there is no checklist."
    lines = ["todoResult: checklist (id | status | title | started | finished)"]
    lines += [
        f"{item['id']} | {item['status']} | {item['title']} | {item.get('started_at', '-')} | {item.get('finished_at', '-')}"
        for item in todos
    ]
    return "\n".join(lines)


def execute(request: TodoRequest) -> str:
    """Outside the graph there is no checklist to read or change: only the text of what a `set` would save."""

    return apply(request, [])[1]
