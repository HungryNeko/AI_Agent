"""SQLite connections: one per thread, WAL, foreign keys on, transactions that wait for each other."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from agent import layout
from agent.db.schema import ensure_schema

BUSY_TIMEOUT_MS = 30_000
_LOCAL = threading.local()
_OPEN: set[sqlite3.Connection] = set()
_READY: set[str] = set()
_GUARD = threading.Lock()
_OPENING = threading.Lock()  # opening a database (switching its journal mode) is done one thread at a time
_GENERATION = 0  # bumped by close_all so other threads drop their (now closed) connections


def db_path() -> Path:
    """`AI_AGENT_DB` when set (tests, unusual deployments), otherwise `backend/runtime/app.db`."""

    configured = os.environ.get("AI_AGENT_DB", "").strip()
    return Path(configured) if configured else layout.RUNTIME_ROOT / "app.db"


def connect() -> sqlite3.Connection:
    """This thread's connection to the database; created (and the schema brought up to date) on first use."""

    path = str(db_path())
    if getattr(_LOCAL, "generation", None) != _GENERATION:
        _LOCAL.__dict__.pop("connections", None)
        _LOCAL.generation = _GENERATION
    connections: dict[str, sqlite3.Connection] = _LOCAL.__dict__.setdefault("connections", {})
    connection = connections.get(path)
    if connection is None:
        with _OPENING:
            connection = open_connection(Path(path))
        connections[path] = connection
        with _GUARD:
            _OPEN.add(connection)
    return connection


def open_connection(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Autocommit mode: transactions are explicit (`transaction`, `reading`), so a statement never opens one behind our back.
    connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    connection.execute("PRAGMA foreign_keys=ON")
    journal = os.environ.get("AI_AGENT_DB_JOURNAL", "wal").strip().lower() or "wal"
    # WAL lets readers and the writer work at the same time. A filesystem that cannot do shared memory (some network
    # and virtual mounts) answers with another mode; then SQLite simply keeps working with that one.
    retrying(lambda: connection.execute(f"PRAGMA journal_mode={journal}"))
    connection.execute("PRAGMA synchronous=NORMAL")
    owner_only(path)
    with _GUARD:
        needs_schema = str(path) not in _READY
    if needs_schema:
        ensure_schema(connection)
        with _GUARD:
            _READY.add(str(path))
    return connection


def owner_only(path: Path) -> None:
    """The database holds every conversation: only the backend's own user may read it, not the unprivileged user that
    runs agent code at security level L2. SQLite gives the -wal and -shm files the mode of the database file."""

    if os.name != "posix":
        return
    for suffix in ("", "-wal", "-shm"):
        try:
            os.chmod(f"{path}{suffix}", 0o600)
        except OSError:
            pass


def retrying(action, *, seconds: float = 20.0):
    """Run `action`, trying again while another process holds the database. Switching the journal mode does not wait
    for the busy timeout the way ordinary statements do."""

    deadline = time.monotonic() + seconds
    while True:
        try:
            return action()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc) and "busy" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.02)


@contextmanager
def transaction() -> Iterator[sqlite3.Connection]:
    """A write transaction. Taking the write lock up front (`BEGIN IMMEDIATE`) makes concurrent writers queue
    instead of failing halfway through. Nested use joins the outer transaction."""

    connection = connect()
    if connection.in_transaction:
        yield connection
        return
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


@contextmanager
def reading() -> Iterator[sqlite3.Connection]:
    """A read transaction: every query inside sees the same snapshot (a conversation and its events agree)."""

    connection = connect()
    if connection.in_transaction:
        yield connection
        return
    connection.execute("BEGIN")
    try:
        yield connection
    finally:
        connection.execute("COMMIT")


def close_all() -> None:
    """Close every connection of every thread (tests, shutdown); the next `connect()` opens a new one."""

    global _GENERATION
    with _GUARD:
        _GENERATION += 1
        connections = list(_OPEN)
        _OPEN.clear()
        _READY.clear()
    for connection in connections:
        try:
            connection.close()
        except sqlite3.Error:
            pass
    _LOCAL.__dict__.pop("connections", None)
    _LOCAL.generation = _GENERATION
