"""Bring an old runtime folder (JSON conversations, shared upload/run/parameter folders) to the current layout.

Safe to run again and again: what is already done is skipped, what cannot be done is reported and left alone, and
nothing is deleted (imported JSON files move to `runtime/legacy/`, folders move into their conversation).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from agent import layout
from agent.db import conversations as store
from agent.migrate import automations
from agent.migrate import conversations as legacy_conversations
from agent.migrate.archive import archive
from agent.migrate.move import Move, conversation_text, execute, owner_of, remove_if_empty
from agent.migrate.report import Report
from agent.migrate.scan import References, references


def needs_migration(runtime: Path) -> bool:
    """True when the runtime folder still holds data in the old layout."""

    conversations = runtime / "conversations"
    if conversations.is_dir() and any(conversations.glob("*.json")):
        return True
    for name, pattern in (("automations", "*.json"), ("automation_runs", "runs-*.jsonl")):
        folder = runtime / name
        if folder.is_dir() and any(folder.glob(pattern)):
            return True
    for name in ("parameters", "subagents"):
        folder = runtime / name
        if folder.is_dir() and any(folder.iterdir()):
            return True
    workspaces = runtime / "python_runs" / "_workspaces"
    return workspaces.is_dir() and any(workspaces.iterdir())


def migrate(runtime: Path, *, dry_run: bool = False) -> Report:
    report = Report(dry_run=dry_run)
    conversation_root = runtime / "conversations"
    legacy_root = runtime / "legacy"
    legacy = legacy_conversations.load(conversation_root, report.warnings)
    known_ids = sorted({item.id for item in legacy} | set(store.all_ids()))

    moves: dict[str, list[Move]] = {item.id: [] for item in legacy}
    shared: list[Move] = []
    for item in legacy:
        moves[item.id] += moves_for_references(runtime, conversation_root, item.id, references(item.text))
    shared += moves_for_owned_folders(runtime, conversation_root, known_ids)

    manifest: list[dict[str, str]] = []
    execute([move for group in moves.values() for move in group] + shared, report, manifest, dry_run=dry_run)

    for item in legacy:
        import_conversation(item, moves[item.id] + [m for m in shared if m.dst.is_relative_to(conversation_root / item.id)], report, legacy_root, dry_run=dry_run)

    automations.migrate(runtime, legacy_root, report, dry_run=dry_run)
    if not dry_run:
        for name in ("parameters", "subagents", "automations", "automation_runs"):
            remove_if_empty(runtime / name)
        remove_if_empty(runtime / "python_runs" / "_workspaces")
    report.leftovers = leftovers(runtime)
    if manifest and not dry_run:
        write_manifest(legacy_root, manifest)
    return report


def moves_for_references(runtime: Path, conversation_root: Path, conversation_id: str, refs: References) -> list[Move]:
    home = conversation_root / conversation_id
    moves = []
    for upload_id in sorted(refs.uploads):
        moves.append(
            Move(
                runtime / "uploads" / upload_id,
                home / layout.UPLOADS / upload_id,
                "upload",
                f"backend/runtime/uploads/{upload_id}/",
                conversation_text(conversation_id, layout.UPLOADS, upload_id) + "/",
            )
        )
    for run in sorted(refs.python_runs):
        moves.append(
            Move(
                runtime / "python_runs" / run,
                home / layout.RUNS / run,
                "python run",
                f"backend/runtime/python_runs/{run}",
                conversation_text(conversation_id, layout.RUNS, run),
            )
        )
    for run in sorted(refs.mcp_runs):
        moves.append(
            Move(
                runtime / "mcp_artifacts" / run,
                home / layout.MCP / run,
                "mcp artifacts",
                f"backend/runtime/mcp_artifacts/{run}",
                conversation_text(conversation_id, layout.MCP, run),
            )
        )
    return moves


def moves_for_owned_folders(runtime: Path, conversation_root: Path, conversation_ids: list[str]) -> list[Move]:
    """Parameters, sub-agent records and python workspaces are named after the conversation (or sub-agent) they serve."""

    moves = []
    for conversation_id in conversation_ids:
        source = runtime / "subagents" / conversation_id
        if source.is_dir():
            moves.append(Move(source, conversation_root / conversation_id / layout.SUBAGENTS, "sub-agent records"))
    for folder, name, with_text in (
        (runtime / "parameters", layout.PARAMETERS, False),
        (runtime / "python_runs" / "_workspaces", layout.WORKSPACE, True),
    ):
        if not folder.is_dir():
            continue
        for source in sorted(folder.iterdir()):
            owner = owner_of(source.name, conversation_ids)
            if not owner or not source.is_dir():
                continue
            home = conversation_root / owner / name
            target = home if source.name == owner else home / "agents" / source.name
            old = f"backend/runtime/python_runs/_workspaces/{source.name}" if with_text else ""
            new = conversation_text(owner, name) + ("" if source.name == owner else f"/agents/{source.name}") if with_text else ""
            moves.append(Move(source, target, name, old, new))
    return moves


def import_conversation(item, moves: list[Move], report: Report, legacy_root: Path, *, dry_run: bool) -> None:
    data = legacy_conversations.rewrite(item, moves)
    if dry_run:
        outcome = "present" if store.exists(item.id) and store.event_count(item.id) == len(data["events"]) else "imported"
    else:
        outcome = legacy_conversations.import_one(data)
    if outcome == "different":
        report.conversations_kept += 1
        report.warnings.append(f"conversation {item.id} exists in the database with other content; the file was left as it is")
        return
    if outcome == "imported":
        report.conversations_imported += 1
    else:
        report.conversations_present += 1
    if dry_run:
        return
    if not legacy_conversations.verified(data):
        report.conversations_kept += 1
        report.warnings.append(f"conversation {item.id} did not read back the same from the database; the file was left as it is")
        return
    archive(item.path, legacy_root, "conversations")
    report.files_archived += 1


def leftovers(runtime: Path) -> dict[str, int]:
    """Old shared folders nothing refers to. They stay where they are (uploads are still served from there)."""

    counts = {}
    for label, folder, pattern in (
        ("uploads", runtime / "uploads", "*"),
        ("python_runs", runtime / "python_runs", "run_*"),
        ("mcp_artifacts", runtime / "mcp_artifacts", "run_*"),
        ("parameters", runtime / "parameters", "*"),
        ("subagents", runtime / "subagents", "*"),
        ("python workspaces", runtime / "python_runs" / "_workspaces", "*"),
    ):
        count = len(list(folder.glob(pattern))) if folder.is_dir() else 0
        if count:
            counts[label] = count
    return counts


def write_manifest(legacy_root: Path, manifest: list[dict[str, str]]) -> None:
    legacy_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    (legacy_root / f"migration-{stamp}.json").write_text(
        json.dumps({"moves": manifest}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
