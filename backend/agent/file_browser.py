"""The files of a conversation, for the Files sidebar: what was uploaded, what the agent generated, its workspace; and
reading or saving one of the text files. Only files inside a conversation's own folder are ever touched."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent import layout
from agent.atomic import write_text_atomic

KINDS = {layout.UPLOADS: "upload", layout.RUNS: "generated", layout.MCP: "generated", layout.WORKSPACE: "workspace"}
HIDDEN_NAMES = {"snippet.py", "ai_agent_maps.py", "ai_agent_parameters.py", "ai_agent_bridge.py"}
HIDDEN_PARTS = {"_parameters", "_bridge", "__pycache__", "matplotlib", ".pip-cache"}
MAX_FILES = 300
MAX_EDIT_BYTES = 1_000_000
FILE_PATH = re.compile(r"backend/runtime/conversations/([^/]+)/(uploads|runs|mcp|workspace)/(.+)")


def visible(path: Path, base: Path) -> bool:
    parts = path.relative_to(base).parts
    return path.name not in HIDDEN_NAMES and not any(part in HIDDEN_PARTS or part.startswith(".") for part in parts)


def listing(conversation_id: str) -> list[dict[str, Any]]:
    """Files of one conversation, newest first (at most MAX_FILES)."""

    home = layout.conversation_dir(conversation_id)
    found: list[dict[str, Any]] = []
    for folder, kind in KINDS.items():
        base = home / folder
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.is_symlink() or not visible(path, base):
                continue
            stat = path.stat()
            parts = path.relative_to(base).parts
            # An upload sits in a folder named by its id: show just the file; a run folder is shown as `run_x/chart.png`.
            shown = "/".join(parts[1:] if folder == layout.UPLOADS else parts)
            found.append(
                {
                    "name": path.name,
                    "label": shown,
                    "path": layout.relative_to_project(path),
                    "kind": kind,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
                    "conversation_id": conversation_id,
                    "text": looks_like_text(path),
                }
            )
    found.sort(key=lambda item: item["modified"], reverse=True)
    return found[:MAX_FILES]


def looks_like_text(path: Path) -> bool:
    """Small files that decode as UTF-8 without NUL bytes can be edited in the browser."""

    try:
        if path.stat().st_size > MAX_EDIT_BYTES:
            return False
        sample = path.read_bytes()[:8192]
        return b"\0" not in sample and bool(sample.decode("utf-8", errors="ignore") or not sample)
    except OSError:
        return False


def counts() -> list[dict[str, Any]]:
    """Every conversation that has files, with how many (the 'other conversations' list)."""

    root = layout.CONVERSATION_ROOT
    result = []
    if not root.is_dir():
        return result
    for home in root.iterdir():
        if not home.is_dir():
            continue
        total, size = 0, 0
        for folder in KINDS:
            base = home / folder
            if base.is_dir():
                for path in base.rglob("*"):
                    if path.is_file() and not path.is_symlink() and visible(path, base):
                        total += 1
                        size += path.stat().st_size
        if total:
            result.append({"conversation_id": home.name, "count": total, "size": size})
    return result


def resolve(relative: str) -> Path:
    """The real path of a conversation file given as a project-relative path; ValueError for anything else."""

    clean = relative.replace("\\", "/").lstrip("/")
    match = FILE_PATH.fullmatch(clean)
    if not match or ".." in clean.split("/"):
        raise ValueError("not a file of a conversation")
    path = (layout.PROJECT_ROOT / clean).resolve()
    home = layout.conversation_dir(match.group(1)).resolve()
    if home not in path.parents:
        raise ValueError("not a file of a conversation")
    return path


def read_text(relative: str) -> dict[str, Any]:
    path = resolve(relative)
    if not path.is_file():
        raise FileNotFoundError(relative)
    if not looks_like_text(path):
        raise ValueError("this file is not text, or is larger than 1 MB: download it instead")
    return {"path": relative, "name": path.name, "size": path.stat().st_size, "content": path.read_text(encoding="utf-8", errors="replace")}


def write_text(relative: str, content: str) -> dict[str, Any]:
    path = resolve(relative)
    if not path.is_file():
        raise FileNotFoundError(relative)
    if len(content.encode("utf-8")) > MAX_EDIT_BYTES:
        raise ValueError("the file would be larger than 1 MB")
    write_text_atomic(path, content)
    return {"path": relative, "size": path.stat().st_size}
