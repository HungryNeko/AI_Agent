"""Paths into tool results, `$step.result.path` references, and the comparison a check expects."""

from __future__ import annotations

import re
from typing import Any

MISSING = object()
REFERENCE_RE = re.compile(r"\$([A-Za-z][\w-]*)\.(result|before)((?:\.[^.\s$]+)*)")


def lookup(value: Any, path: str) -> Any:
    """Follow dot-separated keys and list indexes; MISSING when the path is not there."""

    for key in path.split("."):
        if not key:
            continue
        try:
            value = value[int(key)] if isinstance(value, list) else value[key]
        except (KeyError, IndexError, TypeError, ValueError):
            return MISSING
    return value


def references(value: Any) -> list[tuple[str, str]]:
    """Every (step id, "result" or "before") the value refers to. A reference must be a whole string."""

    if isinstance(value, dict):
        return [found for item in value.values() for found in references(item)]
    if isinstance(value, list):
        return [found for item in value for found in references(item)]
    if not isinstance(value, str) or not REFERENCE_RE.search(value):
        return []
    match = REFERENCE_RE.fullmatch(value)
    if not match:
        raise ValueError(f"a reference must be the whole string, not part of one: {value!r}")
    return [(match[1], match[2])]


def resolve(value: Any, known: dict[tuple[str, str], Any]) -> Any:
    if isinstance(value, dict):
        return {key: resolve(item, known) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, known) for item in value]
    match = REFERENCE_RE.fullmatch(value) if isinstance(value, str) else None
    if not match:
        return value
    source = (match[1], match[2])
    found = lookup(known[source], match[3]) if source in known else MISSING
    if found is MISSING:
        raise ValueError(f"{value} is not available")
    return found


def meets(actual: Any, expected: Any) -> bool:
    """Equality, or one of the two operators {"$exists": bool} and {"$contains": item}."""

    if isinstance(expected, dict) and set(expected) == {"$exists"}:
        return (actual is not MISSING) == bool(expected["$exists"])
    if actual is MISSING:
        return False
    if isinstance(expected, dict) and set(expected) == {"$contains"}:
        return isinstance(actual, (list, str, dict)) and expected["$contains"] in actual
    return isinstance(actual, bool) == isinstance(expected, bool) and actual == expected
