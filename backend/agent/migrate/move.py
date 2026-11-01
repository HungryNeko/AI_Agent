"""Moving the old shared folders into the folder of the conversation that owns them.

A folder that several conversations refer to (a branch shares the history of its source) is copied for all but one
of them and moved for the last, so nothing is lost and every conversation ends up with files of its own.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from agent.migrate.report import Report

PROJECT_PREFIX = "backend/runtime"


@dataclass(frozen=True)
class Move:
    src: Path
    dst: Path
    kind: str
    old_text: str = ""  # how conversations wrote the old location (project-relative); "" when they never did
    new_text: str = ""


def conversation_text(conversation_id: str, *parts: str) -> str:
    return "/".join([PROJECT_PREFIX, "conversations", conversation_id, *parts])


def owner_of(name: str, conversation_ids: list[str]) -> str:
    """The conversation a folder named `<conversation>` or `<conversation>-<agent>` belongs to: the longest id that fits."""

    best = ""
    for conversation_id in conversation_ids:
        if (name == conversation_id or name.startswith(conversation_id + "-")) and len(conversation_id) > len(best):
            best = conversation_id
    return best


def execute(moves: list[Move], report: Report, manifest: list[dict[str, str]], *, dry_run: bool) -> None:
    by_source: dict[Path, list[Move]] = defaultdict(list)
    for move in moves:
        by_source[move.src].append(move)
    for source, group in by_source.items():
        pending = [move for move in group if not move.dst.exists()]
        if not pending:
            continue
        if not source.exists():
            report.warnings.append(f"{source} is gone, so {len(pending)} {pending[0].kind} folder(s) could not be moved")
            continue
        for move in pending[:-1]:
            report.folders_copied += 1
            if not dry_run:
                copy(move, manifest)
        report.folders_moved += 1
        if not dry_run:
            relocate(pending[-1], manifest)


def copy(move: Move, manifest: list[dict[str, str]]) -> None:
    move.dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(move.src, move.dst)
    manifest.append({"kind": move.kind, "how": "copied", "from": str(move.src), "to": str(move.dst)})


def relocate(move: Move, manifest: list[dict[str, str]]) -> None:
    move.dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(move.src), str(move.dst))
    manifest.append({"kind": move.kind, "how": "moved", "from": str(move.src), "to": str(move.dst)})


def remove_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass
