"""The graph between memories (the ("memory_edges",) namespace). Edges only, never stored on the memories themselves.

An edge `parent -> child` with a relation: `derived_from` (a reflection, derived from what it summarises),
`supersedes` (the parent replaces the child), `contradicts`. The graph must stay acyclic.
"""

from __future__ import annotations

from typing import Any

from tools.memory.backend import get_store
from tools.memory.models import RELATIONS

NAMESPACE = ("memory_edges",)
LIMIT = 100_000


def edge_key(parent: str, child: str, relation: str) -> str:
    return f"{parent}>{child}:{relation}"


def all_edges() -> list[dict[str, Any]]:
    return [item.value for item in get_store().search(NAMESPACE, limit=LIMIT)]


def link(parent: str, child: str, relation: str) -> None:
    from tools.memory import records

    if relation not in RELATIONS:
        raise ValueError(f"relation must be one of: {', '.join(RELATIONS)}.")
    if parent == child:
        raise ValueError("a memory cannot be linked to itself.")
    if records.get(parent) is None or records.get(child) is None:
        raise ValueError("both memories must exist.")
    if reaches(child, parent):
        raise ValueError("this link would create a cycle; memories must form a directed acyclic graph.")
    get_store().put(NAMESPACE, edge_key(parent, child, relation), {"parent": parent, "child": child, "relation": relation})


def reaches(start: str, target: str) -> bool:
    """True when `target` can be reached from `start` by following edges parent -> child."""

    children: dict[str, list[str]] = {}
    for edge in all_edges():
        children.setdefault(edge["parent"], []).append(edge["child"])
    seen: set[str] = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node == target:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(children.get(node, []))
    return False


def of(memory_id: str) -> list[dict[str, Any]]:
    return [edge for edge in all_edges() if memory_id in (edge["parent"], edge["child"])]


def remove_for(memory_id: str) -> None:
    for edge in of(memory_id):
        get_store().delete(NAMESPACE, edge_key(edge["parent"], edge["child"], edge["relation"]))
