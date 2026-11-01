"""The LangGraph store that holds every memory: a SQLite file of its own (`user_data/memory.db`).

Namespaces: ("memory",) the memories, ("memory_edges",) their graph, ("core",) and ("core_history",) the core memory,
("memory_meta",) counters.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from langgraph.store.sqlite import SqliteStore

from agent import layout

_LOCK = threading.Lock()
_STORES: dict[str, tuple[sqlite3.Connection, SqliteStore]] = {}


def db_path() -> Path:
    configured = os.environ.get("AI_AGENT_MEMORY_DB", "").strip()
    return Path(configured) if configured else layout.RUNTIME_ROOT / "user_data" / "memory.db"


def get_store() -> SqliteStore:
    """The store for the current database path (one connection, shared by all threads; the store serialises its use)."""

    path = db_path()
    key = str(path)
    with _LOCK:
        entry = _STORES.get(key)
        if entry is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=30000")
            store = SqliteStore(connection)
            store.setup()
            owner_only(path)
            entry = _STORES[key] = (connection, store)
        return entry[1]


def owner_only(path: Path) -> None:
    """Memories are private: only the backend's own user may read the file (not the unprivileged agent-code user)."""

    if os.name != "posix":
        return
    for suffix in ("", "-wal", "-shm"):
        try:
            os.chmod(f"{path}{suffix}", 0o600)
        except OSError:
            pass


def close_all() -> None:
    with _LOCK:
        for connection, _ in _STORES.values():
            try:
                connection.close()
            except sqlite3.Error:
                pass
        _STORES.clear()
