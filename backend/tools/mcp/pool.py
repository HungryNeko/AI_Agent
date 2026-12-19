"""Streamable HTTP sessions kept for a while, so that a call is one request instead of three (initialize, initialized, the call)."""

from __future__ import annotations

import hashlib
import itertools
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

IDLE_SECONDS = 120.0


@dataclass
class PooledSession:
    client: httpx.Client
    session_id: str
    last_used: float = field(default_factory=time.monotonic)
    ids: Any = field(default_factory=lambda: itertools.count(2))  # 1 was the initialize request

    def next_id(self) -> int:
        return next(self.ids)


_SESSIONS: dict[str, PooledSession] = {}
_LOCK = threading.Lock()
_OPEN_LOCKS: dict[str, threading.Lock] = {}


def key_of(server: dict[str, Any]) -> str:
    """One session per server address and headers (a changed configuration is a different server)."""

    raw = json.dumps({"url": server.get("url"), "headers": server.get("headers")}, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def acquire(server: dict[str, Any], opener: Callable[[], PooledSession | None]) -> PooledSession | None:
    """The live session for this server, opened with `opener` when there is none (None when the opener could not open one)."""

    key = key_of(server)
    with _LOCK:
        lock = _OPEN_LOCKS.setdefault(key, threading.Lock())
    with lock:  # one opener at a time per server; other servers are not held up
        with _LOCK:
            session = _SESSIONS.get(key)
            if session is not None and time.monotonic() - session.last_used > IDLE_SECONDS:
                _SESSIONS.pop(key, None)
                session.client.close()
                session = None
        if session is None:
            session = opener()
            if session is not None:
                with _LOCK:
                    _SESSIONS[key] = session
    if session is not None:
        session.last_used = time.monotonic()
    return session


def drop(server: dict[str, Any]) -> None:
    with _LOCK:
        session = _SESSIONS.pop(key_of(server), None)
    if session is not None:
        session.client.close()


def close_all() -> None:
    with _LOCK:
        sessions = list(_SESSIONS.values())
        _SESSIONS.clear()
    for session in sessions:
        session.client.close()
