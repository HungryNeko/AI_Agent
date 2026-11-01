"""Old `conversations/<id>.json` files into the database."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent import layout
from agent.db import conversations as store
from agent.migrate.move import Move


@dataclass
class LegacyConversation:
    id: str
    path: Path
    text: str
    data: dict[str, Any]


def load(conversation_root: Path, warnings: list[str]) -> list[LegacyConversation]:
    found = []
    if not conversation_root.is_dir():
        return found
    for path in sorted(conversation_root.glob("*.json")):
        try:
            conversation_id = layout.valid_id(path.stem)
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
            if not isinstance(data, dict):
                raise TypeError("not a JSON object")
        except (OSError, ValueError, TypeError) as exc:
            warnings.append(f"{path.name} was left as it is: {exc}")
            continue
        found.append(LegacyConversation(conversation_id, path, text, data))
    return found


def rewrite(conversation: LegacyConversation, moves: list[Move]) -> dict[str, Any]:
    """The conversation with every old path replaced by where the file lives now."""

    text = json.dumps(conversation.data, ensure_ascii=False)
    for move in moves:
        if move.old_text:
            text = text.replace(move.old_text, move.new_text)
    data = json.loads(text)
    data["id"] = conversation.id
    data.setdefault("events", [])
    data.setdefault("state", {})
    if not isinstance(data["events"], list):
        data["events"] = []
    return data


def import_one(data: dict[str, Any]) -> str:
    """"imported", or "present" when the database already holds this conversation with the same number of events."""

    conversation_id = data["id"]
    if store.exists(conversation_id):
        return "present" if store.event_count(conversation_id) == len(data["events"]) else "different"
    store.replace(data)
    return "imported"


def verified(data: dict[str, Any]) -> bool:
    """True when what the database returns is what was read from the file."""

    stored = store.get(data["id"])
    if stored is None:
        return False
    expected = json.loads(json.dumps(data["events"], ensure_ascii=False, default=str))
    return stored["events"] == expected and stored["title"] == (data.get("title") or "Untitled")
