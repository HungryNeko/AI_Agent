"""Where the application keeps its runtime data, in one place.

```text
backend/runtime/
  app.db                      SQLite: conversations and their events, automations and their runs (agent/db/)
  conversations/<id>/         everything that belongs to one conversation, deleted together with it:
      uploads/<upload_id>/<file>    files the user attached
      parameters/                   values saved by parameterSave (sub-agents: parameters/agents/<key>/)
      workspace/                    the python tool's persistent scratch folder (sub-agents: workspace/<key>/)
      runs/run_*/                   artifacts of python calls
      mcp/run_*/                    images MCP tools returned
      subagents/                    transcripts of the sub-agents
  uploads/<upload_id>/<file>  uploads that belong to no conversation (a document staged for the knowledge base)
  rag_index/, logs/, ...      caches and logs
```

Long-term information (memory, knowledge, skills, instruction) is not here: it lives in `data/` and
`backend/runtime/user_data/`, and deleting a conversation never touches it.

This module imports nothing from the application, so every other module can use it.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = PROJECT_ROOT / "backend" / "runtime"
CONVERSATION_ROOT = RUNTIME_ROOT / "conversations"
LOOSE_UPLOAD_ROOT = RUNTIME_ROOT / "uploads"
LEGACY_ROOT = RUNTIME_ROOT / "legacy"

UPLOADS = "uploads"
PARAMETERS = "parameters"
WORKSPACE = "workspace"
RUNS = "runs"
MCP = "mcp"
SUBAGENTS = "subagents"

UPLOAD_ID_RE = re.compile(r"[a-f0-9]{32}")
_UPLOAD_HOME: dict[str, Path] = {}  # upload id -> its folder; filled on first use, a miss is looked up again


def valid_id(conversation_id: str) -> str:
    """The id, or ValueError: it becomes a folder name, so nothing that could leave the folder is allowed."""

    clean = str(conversation_id or "").strip()
    if not clean or len(clean) > 120 or any(char in clean for char in '/\\:*?"<>|\0') or ".." in clean or clean.startswith("."):
        raise ValueError("invalid conversation id")
    return clean


def conversation_dir(conversation_id: str) -> Path:
    return CONVERSATION_ROOT / valid_id(conversation_id)


def subdir(conversation_id: str, name: str, *, create: bool = False) -> Path:
    path = conversation_dir(conversation_id) / name
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


_OWNER: ContextVar[str] = ContextVar("conversation_owner", default="")


@contextmanager
def owner_scope(owner: str) -> Iterator[None]:
    """While a tool runs, the conversation whose folder receives its files (python runs, MCP images ...)."""

    token = _OWNER.set(owner)
    try:
        yield
    finally:
        _OWNER.reset(token)


def current_owner() -> str:
    return _OWNER.get()


def scoped_dir(owner: str, key: str, name: str, *, create: bool = False) -> Path:
    """`<conversation>/<name>/` for the conversation itself, `<conversation>/<name>/agents/<key>/` for one of its
    sub-agents (`key` is the sub-agent's own scope, `<conversation>-<agent>`)."""

    base = subdir(owner, name)
    path = base if key == owner else base / "agents" / (re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("._")[:120] or "default")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def delete_conversation_dir(conversation_id: str) -> None:
    shutil.rmtree(conversation_dir(conversation_id), ignore_errors=True)
    for upload_id, home in list(_UPLOAD_HOME.items()):
        if not home.exists():
            _UPLOAD_HOME.pop(upload_id, None)


def relative_to_project(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(resolved)


# ---------------------------------------------------------------- uploads


def new_upload_dir(upload_id: str, conversation_id: str = "") -> Path:
    """The folder for a new upload: inside the conversation's folder, or the loose upload folder without one."""

    base = subdir(conversation_id, UPLOADS) if conversation_id else LOOSE_UPLOAD_ROOT
    path = base / upload_id
    path.mkdir(parents=True, exist_ok=False)
    _UPLOAD_HOME[upload_id] = path
    return path


def find_upload_dir(upload_id: str) -> Path | None:
    """The folder of an upload (`/api/uploads/<id>/<file>` carries no conversation), or None."""

    clean = upload_id.strip().lower()
    if not UPLOAD_ID_RE.fullmatch(clean):
        return None
    known = _UPLOAD_HOME.get(clean)
    if known is not None and known.is_dir():
        return known
    loose = LOOSE_UPLOAD_ROOT / clean
    candidates = [loose] if loose.is_dir() else []
    if not candidates and CONVERSATION_ROOT.is_dir():
        candidates = [entry / UPLOADS / clean for entry in CONVERSATION_ROOT.iterdir() if (entry / UPLOADS / clean).is_dir()]
    if not candidates:
        return None
    _UPLOAD_HOME[clean] = candidates[0]
    return candidates[0]


def upload_file(upload_id: str, filename: str) -> Path | None:
    """The file behind `/api/uploads/<upload_id>/<filename>`; None when the upload or the file is unknown."""

    home = find_upload_dir(upload_id)
    name = Path(str(filename).replace("\\", "/")).name
    if home is None or not name or name in {".", ".."}:
        return None
    path = (home / name).resolve()
    try:
        path.relative_to(home.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def upload_project_path(upload_id: str, filename: str) -> str:
    """Project-relative path of an upload for the model and the tools (they read files by path)."""

    path = upload_file(upload_id, filename)
    if path is None:
        raise ValueError(f"upload not found: {upload_id}/{filename}")
    return relative_to_project(path)


def discard_loose_upload(path: Path) -> bool:
    """Remove the folder of a loose upload (a document staged for the knowledge base, now ingested). Files that belong
    to a conversation are never removed here."""

    resolved = path.resolve()
    loose = LOOSE_UPLOAD_ROOT.resolve()
    if resolved.parent.parent != loose:
        return False
    shutil.rmtree(resolved.parent, ignore_errors=True)
    _UPLOAD_HOME.pop(resolved.parent.name, None)
    return True


def upload_url_to_path(upload_id: str, filename: str) -> str:
    """Project-relative path for `/api/uploads/<id>/<file>`. An upload that does not exist maps to where a loose upload
    would be, so the caller's "file not found" names a sensible path."""

    try:
        return upload_project_path(upload_id, filename)
    except ValueError:
        return f"{relative_to_project(LOOSE_UPLOAD_ROOT)}/{upload_id}/{filename}"


def is_upload_path(relative: str) -> bool:
    """True for a project-relative path inside an upload folder (conversation or loose)."""

    clean = relative.replace("\\", "/").lstrip("/")
    return clean.startswith("backend/runtime/uploads/") or bool(
        re.fullmatch(r"backend/runtime/conversations/[^/]+/uploads/[^/]+/.+", clean)
    )


def is_artifact_path(relative: str) -> bool:
    """True for files of a conversation's folder that the artifact endpoint may serve: uploads, the artifacts of python and
    MCP calls (`runs/`, `mcp/`) and the workspace."""

    clean = relative.replace("\\", "/").lstrip("/")
    return is_upload_path(clean) or bool(re.fullmatch(r"backend/runtime/conversations/[^/]+/(runs|mcp|workspace)/.+", clean))
