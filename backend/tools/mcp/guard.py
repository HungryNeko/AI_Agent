"""Which MCP tools only read. With changeSet switched on, only those may be called directly.

Anything not recognised counts as a write: refusing a read costs one more setting, letting a write through loses the
verification and the undo steps.
"""

from __future__ import annotations

import re
from fnmatch import fnmatchcase

from tools.settings import McpSettings

READ_WORDS = frozenset(
    "count describe fetch find get guide help info list lookup query read schema search show status usage view".split()
)
# These win over a read word, so `get_or_create` is a write.
WRITE_WORDS = frozenset(
    "add approve assign cancel clear create delete drop edit exec execute insert mark merge modify move patch post "
    "publish purge put register reject remove rename reset restore save send set unvoid update upload void write".split()
)


def is_read_only(server: str, tool: str, settings: McpSettings) -> bool:
    """The user's two lists decide first (write list before read list), then the words in the tool's name."""

    if matches_any(server, tool, settings.write_tools):
        return False
    if matches_any(server, tool, settings.read_only_tools):
        return True
    words = set(name_words(tool))
    return bool(words & READ_WORDS) and not words & WRITE_WORDS


def matches_any(server: str, tool: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(f"{server}.{tool}", pattern) or fnmatchcase(tool, pattern) for pattern in patterns)


def name_words(tool: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tool)
    return [word for word in re.split(r"[^a-z0-9]+", spaced.lower()) if word]


def direct_write_message(server: str, tool: str) -> str:
    return (
        f"MCP tool {server}.{tool} is treated as a write, so it cannot be called directly. Call changeSet with a do, "
        "check and undo step for it. If it only reads, the user can add it to change_set.read_only_tools "
        "(System settings)."
    )
