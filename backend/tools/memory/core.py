"""Core memory: a small text that is in every conversation's system prompt, like the user's instruction.

For what is very important and true in every conversation. The agent keeps it short itself: the limit is enforced
here, and a write over the limit is refused so that the agent has to condense. Every version is kept, so a change can be
undone. A conversation reads it once, when it starts (prompt cache): a change takes effect in the next conversation.
"""

from __future__ import annotations

import os
from typing import Any

from tools.memory.backend import get_store
from tools.memory.models import utc_now

NAMESPACE = ("core",)
HISTORY = ("core_history",)
KEY = "main"
DEFAULT_LIMIT_CHARS = 1200
VERSIONS_KEPT = 30


def limit_chars() -> int:
    try:
        return max(200, int(os.environ.get("AI_AGENT_CORE_MEMORY_CHARS", DEFAULT_LIMIT_CHARS)))
    except ValueError:
        return DEFAULT_LIMIT_CHARS


def read() -> dict[str, Any]:
    item = get_store().get(NAMESPACE, KEY)
    base = {"text": "", "version": 0, "updated_at": "", "updated_by": ""}
    return {**base, **(item.value if item else {}), "limit": limit_chars()}


def write(text: str, *, by: str = "agent") -> dict[str, Any]:
    clean = text.strip()
    limit = limit_chars()
    if len(clean) > limit:
        raise ValueError(
            f"core memory is limited to {limit} characters and the new text has {len(clean)}. "
            "Condense it: keep only what is very important in every conversation, and move the rest to long-term memory."
        )
    current = read()
    if clean == current["text"]:
        return current
    value = {"text": clean, "version": current["version"] + 1, "updated_at": utc_now(), "updated_by": by}
    get_store().put(NAMESPACE, KEY, value)
    get_store().put(HISTORY, f"v{value['version']:06d}", value)
    prune_history(value["version"])
    return {**value, "limit": limit}


def history() -> list[dict[str, Any]]:
    items = get_store().search(HISTORY, limit=VERSIONS_KEPT + 5)
    return sorted((item.value for item in items), key=lambda value: value["version"], reverse=True)


def restore(version: int, *, by: str = "user") -> dict[str, Any]:
    item = get_store().get(HISTORY, f"v{int(version):06d}")
    if item is None:
        raise ValueError(f"core memory version {version} does not exist.")
    return write(item.value["text"], by=by)


def prune_history(latest: int) -> None:
    for item in get_store().search(HISTORY, limit=VERSIONS_KEPT + 50):
        if item.value["version"] <= latest - VERSIONS_KEPT:
            get_store().delete(HISTORY, item.key)


def prompt_section() -> str:
    """The text for the system prompt, empty when there is no core memory."""

    text = read()["text"]
    return f"coreMemory (always true and important; kept by you with the memory tool):\n{text}" if text else ""
