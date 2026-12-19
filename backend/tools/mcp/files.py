"""Uploaded files given to an MCP tool as base64 (the *_from_file arguments)."""

from __future__ import annotations
import base64
import mimetypes
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from agent import layout
from tools.mcp.paths import relative_to_project, resolve_project_path


BASE64_FROM_FILE_KEYS = {
    "content_base64_from_file": "content_base64",
    "body_base64_from_file": "body_base64",
    "image_base64_from_file": "image_base64",
    "file_base64_from_file": "file_base64",
}


def prepare_mcp_arguments(arguments: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    expanded_uploads: list[dict[str, Any]] = []
    prepared = expand_mcp_file_placeholders(arguments, expanded_uploads)
    if not isinstance(prepared, dict):
        raise ValueError("mcp arguments must be an object.")
    return prepared, expanded_uploads


def expand_mcp_file_placeholders(value: Any, expanded_uploads: list[dict[str, Any]]) -> Any:
    if isinstance(value, list):
        return [expand_mcp_file_placeholders(item, expanded_uploads) for item in value]
    if not isinstance(value, dict):
        return value

    expanded: dict[str, Any] = {}
    defaults: dict[str, str] = {}
    for key, item in value.items():
        if key in BASE64_FROM_FILE_KEYS:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"mcp `{key}` must be a non-empty uploaded file path or upload URL.")
            target_key = BASE64_FROM_FILE_KEYS[key]
            file_payload = encode_uploaded_file_for_mcp(item, target_key)
            expanded[target_key] = file_payload["base64"]
            defaults.setdefault("filename", file_payload["filename"])
            defaults.setdefault("content_type", file_payload["content_type"])
            expanded_uploads.append(
                {
                    "path": file_payload["path"],
                    "filename": file_payload["filename"],
                    "content_type": file_payload["content_type"],
                    "sizeBytes": file_payload["size_bytes"],
                    "targetKey": target_key,
                }
            )
            continue
        expanded[key] = expand_mcp_file_placeholders(item, expanded_uploads)

    for key, item in defaults.items():
        expanded.setdefault(key, item)
    return expanded


def encode_uploaded_file_for_mcp(reference: str, target_key: str) -> dict[str, Any]:
    path = resolve_uploaded_file_reference(reference)
    data = path.read_bytes()
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return {
        "base64": base64.b64encode(data).decode("ascii"),
        "content_type": content_type,
        "filename": path.name,
        "path": relative_to_project(path),
        "size_bytes": len(data),
        "target_key": target_key,
    }


def resolve_uploaded_file_reference(reference: str) -> Path:
    clean = reference.strip()
    parsed = urlparse(clean)
    if parsed.scheme in {"http", "https"}:
        clean = parsed.path
    if clean.startswith("/api/uploads/"):
        parts = clean.split("/", 4)
        if len(parts) < 5 or not parts[3] or not parts[4]:
            raise ValueError("mcp upload URL must be /api/uploads/{upload_id}/{filename}.")
        clean = layout.upload_url_to_path(unquote(parts[3]), unquote(parts[4]))
    else:
        clean = clean.split("?", 1)[0]

    path = resolve_project_path(clean)
    if not layout.is_artifact_path(relative_to_project(path)):
        raise ValueError(
            "mcp *_from_file arguments may only read uploaded files and files made in a conversation "
            "(backend/runtime/conversations/<id>/uploads, runs, mcp or workspace); other paths are refused."
        )
    if not path.is_file():
        raise ValueError(f"mcp uploaded file was not found: {relative_to_project(path)}")
    return path
