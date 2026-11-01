"""Scheduled automations and the record of each time one ran. Everything that touches these two tables is here.

An automation is a JSON document (title, action, schedule, prompt ...) under an id that looks like a file name
(`1718000000-daily-report.json`): the model, the UI and the conversations an automation wrote all know it by that id.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from agent.db.connection import connect, transaction

RUNS_KEPT_PER_AUTOMATION = 500
UNSAFE_CHARACTERS = set('/\\:*?"<>|')
MAX_ID_LENGTH = 200


def normalize_id(name: str) -> str:
    """The id for a name given by the model or the UI: a single safe name that ends in `.json`."""

    clean = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    stem = clean[:-5] if clean.lower().endswith(".json") else clean
    unsafe = any(char in UNSAFE_CHARACTERS or ord(char) < 32 for char in clean)
    if not stem or unsafe or ".." in clean or clean.startswith(".") or len(clean) > MAX_ID_LENGTH:
        raise ValueError("invalid automation name")
    if "." in stem and not clean.lower().endswith(".json"):
        raise ValueError("invalid automation name")
    return f"{stem}.json"


def new_id(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.strip().lower()).strip("-") or "automation"
    return f"{int(time.time())}-{slug[:48]}.json"


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def list_items() -> list[tuple[str, dict[str, Any]]]:
    """Every automation as (id, data), by id."""

    rows = connect().execute("SELECT id, data_json FROM automations ORDER BY id").fetchall()
    return [(row["id"], json.loads(row["data_json"])) for row in rows]


def get(automation_id: str) -> dict[str, Any] | None:
    row = connect().execute("SELECT data_json FROM automations WHERE id = ?", (automation_id,)).fetchone()
    return json.loads(row["data_json"]) if row else None


def save(automation_id: str, data: dict[str, Any]) -> None:
    created = str(data.get("created_at") or data.get("updated_at") or "")
    updated = str(data.get("updated_at") or created)
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO automations (id, data_json, created_at, updated_at) VALUES (?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET data_json = excluded.data_json, updated_at = excluded.updated_at
            """,
            (automation_id, dumps(data), created, updated),
        )


def delete(automation_id: str) -> bool:
    """Remove the automation and its run records."""

    with transaction() as connection:
        connection.execute("DELETE FROM automation_runs WHERE automation_id = ?", (automation_id,))
        return connection.execute("DELETE FROM automations WHERE id = ?", (automation_id,)).rowcount > 0


def append_run(record: dict[str, Any]) -> None:
    with transaction() as connection:
        automation_id = str(record.get("automation_id") or "")
        connection.execute(
            "INSERT OR REPLACE INTO automation_runs (run_id, automation_id, started_at, finished_at, status, data_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                str(record["run_id"]),
                automation_id,
                str(record.get("started_at") or ""),
                str(record.get("finished_at") or ""),
                str(record.get("status") or ""),
                dumps(record),
            ),
        )
        # The history is a log, not an archive: only the latest runs of each automation are kept.
        connection.execute(
            "DELETE FROM automation_runs WHERE automation_id = ? AND run_id NOT IN ("
            "SELECT run_id FROM automation_runs WHERE automation_id = ? ORDER BY started_at DESC, run_id DESC LIMIT ?)",
            (automation_id, automation_id, RUNS_KEPT_PER_AUTOMATION),
        )


def list_runs(*, automation_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Run records, newest first."""

    sql = "SELECT data_json FROM automation_runs"
    arguments: list[Any] = []
    if automation_id:
        sql += " WHERE automation_id = ?"
        arguments.append(automation_id)
    sql += " ORDER BY started_at DESC, run_id DESC LIMIT ?"
    arguments.append(max(1, int(limit)))
    return [json.loads(row["data_json"]) for row in connect().execute(sql, arguments).fetchall()]
