"""What an MCP tool answered: its data, or the reason the server says it failed."""

from __future__ import annotations

import json
from typing import Any


class ToolFailed(ValueError):
    """The server answered and reported a failure. Any other exception means nobody knows what happened."""


def tool_data(response: dict[str, Any]) -> Any:
    """Structured content, parsed JSON or text of a `tools/call` response; raises ToolFailed on a reported error."""

    payload = response.get("result") or {}
    if response.get("error") or payload.get("isError"):
        raise ToolFailed("MCP error: " + json.dumps(response.get("error") or payload, ensure_ascii=False)[:4000])
    if "structuredContent" in payload:
        return payload["structuredContent"]
    content = payload.get("content", [])
    if len(content) == 1 and content[0].get("type") == "text":
        text = content[0].get("text", "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return payload


def reported_failure(data: Any) -> str:
    """Some servers answer normally with `success: false` in the data instead of setting isError."""

    for item in (data, data.get("result") if isinstance(data, dict) else None):
        if isinstance(item, dict) and item.get("success") is False:
            return json.dumps(item, ensure_ascii=False, default=str)[:4000]
    return ""
