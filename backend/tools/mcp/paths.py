"""Where MCP files live and small output helpers."""

from __future__ import annotations
import json
import re
import time
from pathlib import Path
from typing import Any
from agent import layout


def make_mcp_artifact_dir() -> Path:
    owner = layout.current_owner()
    base_dir = layout.subdir(owner, layout.MCP) if owner else project_root() / "backend" / "runtime" / "mcp_artifacts"
    base_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000:06d}"
    run_dir = base_dir / f"run_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def relative_to_project(path: Path) -> str:
    return str(path.resolve().relative_to(project_root())).replace("\\", "/")


def trim_json(value: dict[str, Any], max_chars: int) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...mcp response truncated..."


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = project_root() / path
    return path.resolve()


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]
