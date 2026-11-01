"""Images an MCP tool returns become local files; their base64 is kept out of the model's text."""

from __future__ import annotations
import base64
import binascii
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from tools.mcp.paths import make_mcp_artifact_dir, relative_to_project


IMAGE_BASE64_KEYS = {"body_base64", "image_base64", "b64_json"}


IMAGE_EXTENSIONS_BY_CONTENT_TYPE = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/svg+xml": ".svg",
}


def extract_image_artifacts(response: dict[str, Any]) -> list[str]:
    candidates: list[tuple[str, str]] = []
    collect_image_candidates(response, candidates)
    if not candidates:
        return []

    files: list[str] = []
    seen: set[str] = set()
    output_dir: Path | None = None
    for index, (encoded, content_type) in enumerate(candidates, start=1):
        image_bytes = decode_base64_data(encoded)
        if not image_bytes:
            continue
        digest = hashlib.sha256(image_bytes).hexdigest()[:12]
        if digest in seen:
            continue
        seen.add(digest)
        if output_dir is None:
            output_dir = make_mcp_artifact_dir()
        extension = image_extension(content_type, image_bytes)
        path = output_dir / f"image_{index:02d}_{digest}{extension}"
        path.write_bytes(image_bytes)
        files.append(relative_to_project(path))
    return files


def collect_image_candidates(value: Any, candidates: list[tuple[str, str]]) -> None:
    if isinstance(value, dict):
        content_type = dict_content_type(value)
        if str(value.get("type") or "").lower() == "image" and isinstance(value.get("data"), str):
            candidates.append((value["data"], content_type))
        for key in IMAGE_BASE64_KEYS:
            if isinstance(value.get(key), str) and is_image_candidate(value, content_type):
                candidates.append((value[key], content_type))
        for item in value.values():
            collect_image_candidates(item, candidates)
        return

    if isinstance(value, list):
        for item in value:
            collect_image_candidates(item, candidates)
        return

    if isinstance(value, str) and "base64" in value.lower():
        parsed = parse_possible_json(value)
        if parsed is not None:
            collect_image_candidates(parsed, candidates)


def dict_content_type(value: dict[str, Any]) -> str:
    for key in ("content_type", "contentType", "mime_type", "mimeType"):
        content_type = value.get(key)
        if isinstance(content_type, str) and content_type.strip():
            return content_type.strip()
    headers = value.get("headers")
    if isinstance(headers, dict):
        for key, header_value in headers.items():
            if isinstance(key, str) and key.lower() == "content-type" and isinstance(header_value, str):
                return header_value.strip()
    return ""


def is_image_candidate(value: dict[str, Any], content_type: str) -> bool:
    if content_type.lower().split(";", 1)[0].strip().startswith("image/"):
        return True
    for key in ("filename", "file_name", "name", "path", "url"):
        text = value.get(key)
        if isinstance(text, str) and image_extension_from_name(text):
            return True
    return False


def parse_possible_json(text: str) -> Any | None:
    clean = text.strip()
    if not clean.startswith(("{", "[")):
        return None
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


def decode_base64_data(encoded: str) -> bytes:
    data = encoded.strip()
    if data.startswith("data:image/") and "," in data:
        data = data.split(",", 1)[1]
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return b""


def image_extension(content_type: str, image_bytes: bytes) -> str:
    media_type = content_type.lower().split(";", 1)[0].strip()
    if media_type in IMAGE_EXTENSIONS_BY_CONTENT_TYPE:
        return IMAGE_EXTENSIONS_BY_CONTENT_TYPE[media_type]
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
        return ".gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return ".webp"
    if image_bytes.lstrip().startswith(b"<svg"):
        return ".svg"
    return ".bin"


def image_extension_from_name(name: str) -> str:
    suffix = Path(name.split("?", 1)[0]).suffix.lower()
    return suffix if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"} else ""


def redact_image_payloads(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        is_image_content = str(value.get("type") or "").lower() == "image"
        for key, item in value.items():
            if key in IMAGE_BASE64_KEYS and isinstance(item, str):
                redacted[key] = "<image base64 omitted; see files>"
            elif key == "data" and is_image_content and isinstance(item, str):
                redacted[key] = "<image base64 omitted; see files>"
            else:
                redacted[key] = redact_image_payloads(item)
        return redacted
    if isinstance(value, list):
        return [redact_image_payloads(item) for item in value]
    if isinstance(value, str) and "base64" in value.lower():
        parsed = parse_possible_json(value)
        if parsed is not None:
            return json.dumps(redact_image_payloads(parsed), ensure_ascii=False)
    return value
