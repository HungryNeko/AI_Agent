"""The database schema as numbered migrations. `PRAGMA user_version` holds the number applied so far.

To change the schema, append a migration; never edit an old one (a server may already have run it).
"""

from __future__ import annotations

import sqlite3

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT 'Untitled',
            title_auto INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            parent_id TEXT,
            parent_event_index INTEGER,
            rev INTEGER NOT NULL DEFAULT 0,
            event_count INTEGER NOT NULL DEFAULT 0,
            state_json TEXT NOT NULL DEFAULT '{}',
            parameters_json TEXT NOT NULL DEFAULT '[]',
            extra_json TEXT NOT NULL DEFAULT '{}',
            search_blob TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX conversations_updated ON conversations (updated_at DESC);

        CREATE TABLE events (
            conversation_id TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            type TEXT NOT NULL,
            ts TEXT NOT NULL DEFAULT '',
            search_text TEXT NOT NULL DEFAULT '',
            data_json TEXT NOT NULL,
            PRIMARY KEY (conversation_id, seq)
        ) WITHOUT ROWID;

        CREATE TABLE automations (
            id TEXT PRIMARY KEY,
            data_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE automation_runs (
            run_id TEXT PRIMARY KEY,
            automation_id TEXT NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT '',
            data_json TEXT NOT NULL
        );
        CREATE INDEX automation_runs_by_automation ON automation_runs (automation_id, started_at DESC);

        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """,
    ),
]


def current_version(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def ensure_schema(connection: sqlite3.Connection) -> int:
    """Apply the migrations this database has not seen yet, each in its own transaction. Returns the version."""

    if current_version(connection) >= MIGRATIONS[-1][0]:
        return current_version(connection)
    for version, script in MIGRATIONS:
        if current_version(connection) >= version:
            continue
        connection.execute("BEGIN IMMEDIATE")
        try:
            # Another process may have applied it while this one waited for the write lock.
            if current_version(connection) < version:
                for statement in split_statements(script):
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version={version}")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")
    return current_version(connection)


def split_statements(script: str) -> list[str]:
    return [statement.strip() for statement in script.split(";") if statement.strip()]
