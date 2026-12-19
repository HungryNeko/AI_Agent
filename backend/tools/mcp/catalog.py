"""The tools of an MCP server, loaded when needed and remembered: a short index for the model, one tool's full definition on
request. A server such as Rent has dozens of tools with long parameter schemas; the model only needs the whole thing for the
tool it is about to call."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import threading
import time
from typing import Any

from tools.mcp.config import require_server
from tools.mcp.sessions import run_session
from tools.settings import McpSettings

CACHE_SECONDS = 600
MAX_PAGES = 10
INDEX_LIMIT = 30  # tools shown for a query
FULL_INDEX_CHARS = 12_000  # above this the index without a query lists names only
LINE_DESCRIPTION_CHARS = 110
MAX_ARGUMENTS_SHOWN = 8

_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_LOCK = threading.Lock()


def clear() -> None:
    with _LOCK:
        _CACHE.clear()


def tools_of(server_name: str, settings: McpSettings, *, refresh: bool = False) -> list[dict[str, Any]]:
    """Every tool of the server (cached for ten minutes; a changed server configuration is a new cache entry)."""

    server = require_server(server_name, settings)
    key = f"{server_name}:{hashlib.sha256(json.dumps(server, sort_keys=True, default=str).encode()).hexdigest()[:16]}"
    with _LOCK:
        cached = _CACHE.get(key)
        if cached and not refresh and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]
    tools: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(MAX_PAGES):
        response = run_session(server, settings, method="tools/list", params={"cursor": cursor} if cursor else {})
        if "error" in response:
            raise ValueError(f"the MCP server could not list its tools: {json.dumps(response['error'], ensure_ascii=False)[:300]}")
        result = response.get("result") or {}
        tools += [tool for tool in result.get("tools") or [] if isinstance(tool, dict) and tool.get("name")]
        cursor = str(result.get("nextCursor") or "")
        if not cursor:
            break
    with _LOCK:
        _CACHE[key] = (time.monotonic(), tools)
    return tools


MARKER = re.compile(r"\[(listing|definition) ([0-9a-f]{10})\]")


def fingerprint(server_name: str, what: str, content: str) -> str:
    """Names what was shown: a changed tool list or definition gets a different one."""

    return hashlib.sha256(f"{server_name}\0{what}\0{content}".encode()).hexdigest()[:10]


def deduplicate(result_text: str, earlier_messages: list[dict[str, Any]]) -> str:
    """When the model already has this very listing or definition in its context, tell it so instead of sending it again.

    The check looks at the conversation's messages, so a listing that was compressed away is sent in full once more."""

    found = MARKER.search(result_text)
    if not found:
        return result_text
    marker = found.group(0)
    if not any(message.get("role") == "tool" and marker in str(message.get("content") or "") for message in earlier_messages):
        return result_text
    server = re.search(r"^server: (.*)$", result_text, re.MULTILINE)
    what = "list of tools" if found.group(1) == "listing" else "definition of this tool"
    return (
        f"mcpResult:\nunchanged: this {what}{' of ' + server.group(1) if server else ''} was already given earlier in this conversation "
        "and has not changed. Use that result; do not ask for it again. (describeTool gives the full parameters of one tool.)"
    )


def first_sentence(text: str) -> str:
    flat = " ".join(str(text or "").split())
    sentence = re.split(r"(?<=[.!?。！？])\s", flat, maxsplit=1)[0]
    return sentence if len(sentence) <= LINE_DESCRIPTION_CHARS else sentence[: LINE_DESCRIPTION_CHARS - 1] + "…"


def signature(tool: dict[str, Any]) -> str:
    schema = tool.get("inputSchema") or {}
    required = [name for name in schema.get("required") or [] if isinstance(name, str)]
    optional = [name for name in (schema.get("properties") or {}) if name not in required]
    names = [f"{name}*" for name in required] + optional
    shown = ", ".join(names[:MAX_ARGUMENTS_SHOWN]) + (", …" if len(names) > MAX_ARGUMENTS_SHOWN else "")
    return f"{tool['name']}({shown})"


def line(tool: dict[str, Any]) -> str:
    description = first_sentence(tool.get("description", ""))
    return f"- {signature(tool)}" + (f": {description}" if description else "")


def matching(tools: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    words = [word for word in re.split(r"\W+", query.lower()) if word]
    scored = []
    for tool in tools:
        name, description = tool["name"].lower(), str(tool.get("description", "")).lower()
        score = sum(3 * (word in name) + (word in description) for word in words)
        if score:
            scored.append((score, tool))
    return [tool for _, tool in sorted(scored, key=lambda item: -item[0])]


def index(server_name: str, tools: list[dict[str, Any]], query: str = "") -> str:
    """The short list the model reads: `name(required*, optional): first sentence`."""

    total = len(tools)
    chosen = matching(tools, query)[:INDEX_LIMIT] if query.strip() else tools
    if query.strip() and not chosen:
        return f"No tool of {server_name} matches '{query}' ({total} tools in all). Try other words, or list without a query."
    lines = [line(tool) for tool in chosen]
    text = "\n".join(lines)
    if len(text) > FULL_INDEX_CHARS:
        text = ", ".join(tool["name"] for tool in chosen)
        note = f" Only names are shown because there are many: narrow with query, or use describeTool."
    else:
        note = ""
    header = f"{server_name}: {len(chosen)} of {total} tools" + (f" matching '{query}'" if query.strip() else "") + "."
    footer = "(* = required.) describeTool gives the full parameters of one tool. This list is remembered for this conversation: do not list again."
    return f"{header}{note}\n{text}\n{footer}\n[listing {fingerprint(server_name, query, text)}]"


def describe(server_name: str, tools: list[dict[str, Any]], name: str) -> str:
    for tool in tools:
        if tool["name"] == name:
            body = json.dumps({"name": name, "description": tool.get("description", ""), "inputSchema": tool.get("inputSchema", {})}, ensure_ascii=False, indent=1)
            return f"{body}\n[definition {fingerprint(server_name, name, body)}]"
    close = difflib.get_close_matches(name, [tool["name"] for tool in tools], n=5, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else " List the tools with listTools (use query to narrow)."
    raise ValueError(f"{server_name} has no tool named '{name}'.{hint}")
