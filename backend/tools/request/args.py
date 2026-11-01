"""Small helpers for reading tool arguments."""

from __future__ import annotations
from typing import Any


def require_string(arguments: dict[str, Any], key: str, tool_name: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{tool_name} arguments must include non-empty string field `{key}`.")
    return value.strip()


def optional_string(value: object) -> str:
    return value if isinstance(value, str) else ""


def optional_bool(value: object) -> bool:
    return value if isinstance(value, bool) else False


def optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None
