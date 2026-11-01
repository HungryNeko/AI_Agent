"""The files of a conversation: copying them into a branch and removing them with the conversation.

Where they live is `agent/layout.py`. Memory, knowledge and skills are not conversation files and are never touched here.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Callable
from typing import Any

from agent import layout
from agent.db import conversations as store
from tools.code import parameters as parameterSave

UPLOAD_REF = re.compile(r"uploads/([a-fA-F0-9]{32})/")


def attachment_ids(events: list[dict[str, Any]]) -> list[str]:
    """Upload ids attached anywhere in these events, in order, without repeats."""

    found: list[str] = []
    for event in events:
        for attachment in event.get("attachments") or []:
            upload_id = upload_id_of(attachment or {})
            if upload_id and upload_id not in found:
                found.append(upload_id)
    return found


def upload_id_of(attachment: dict[str, Any]) -> str:
    """The upload id of an attachment: its `id`, or the one in its `/api/uploads/<id>/...` url or its path."""

    candidates = [str(attachment.get("id") or "")]
    for key in ("url", "path"):
        match = UPLOAD_REF.search(str(attachment.get(key) or "").replace("\\", "/"))
        candidates.append(match.group(1) if match else "")
    for candidate in candidates:
        if layout.UPLOAD_ID_RE.fullmatch(candidate.lower()):
            return candidate.lower()
    return ""


def copy_uploads_for_branch(source_id: str, branch_id: str, branch: dict[str, Any]) -> dict[str, Any]:
    """Copy the files the branch's events attach into the branch's own folder and point its paths at the copies.

    Each conversation owns its files, so deleting the source later cannot break the branch. The upload ids (and so the
    `/api/uploads/...` URLs) stay the same; only the project-relative paths change.
    """

    replacements: dict[str, str] = {}
    for upload_id in attachment_ids(list(branch.get("events") or [])):
        home = layout.find_upload_dir(upload_id)
        if home is None:
            continue
        target = layout.subdir(branch_id, layout.UPLOADS, create=True) / upload_id
        if not target.exists():
            shutil.copytree(home, target)
        old = layout.relative_to_project(home)
        replacements[old] = layout.relative_to_project(target)
        replacements.setdefault(f"backend/runtime/uploads/{upload_id}", replacements[old])
    if not replacements:
        return branch
    text = json.dumps(branch, ensure_ascii=False)
    for old, new in replacements.items():
        text = text.replace(old, new)
    return json.loads(text)


ORPHAN_AGE_SECONDS = 7 * 24 * 3600


def sweep_orphans(*, max_age_seconds: float = ORPHAN_AGE_SECONDS, now: float | None = None) -> list[str]:
    """Remove folders of conversations that were never saved, e.g. files attached in a new chat that was then abandoned.

    Only folders that are old, have no conversation in the database and no old JSON file waiting to be migrated."""

    root = layout.CONVERSATION_ROOT
    if not root.is_dir():
        return []
    current = time.time() if now is None else now
    known = set(store.all_ids())
    removed = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name in known or (root / f"{entry.name}.json").exists():
            continue
        try:
            layout.valid_id(entry.name)
            newest = max([entry.stat().st_mtime] + [path.stat().st_mtime for path in entry.rglob("*")])
        except (ValueError, OSError):
            continue
        if current - newest >= max_age_seconds:
            layout.delete_conversation_dir(entry.name)
            removed.append(entry.name)
    return removed


def delete_conversation(conversation_id: str, delete_rows: Callable[[], object]) -> None:
    """Remove the conversation's rows and its folder (uploads, parameters, workspace, artifacts, sub-agent records)."""

    delete_rows()
    layout.delete_conversation_dir(conversation_id)
    parameterSave.delete_all(conversation_id)
