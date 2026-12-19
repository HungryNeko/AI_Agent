"""The MCP servers file and the lookup of one server."""

from __future__ import annotations
import json
import re
from dataclasses import field
from typing import Any
from tools.settings import McpSettings
from tools.mcp.paths import resolve_project_path


def load_config(settings: McpSettings) -> dict[str, dict[str, Any]]:
    path = resolve_project_path(settings.config_path)
    data: dict[str, Any] = {"servers": {}}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    local_path = path.with_name(f"{path.stem}.local{path.suffix}")
    if local_path.exists():
        data = merge_mcp_config(data, json.loads(local_path.read_text(encoding="utf-8")))
    servers = data.get("servers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise ValueError("mcp config must contain an object field `servers`.")
    clean: dict[str, dict[str, Any]] = {}
    for name, server in servers.items():
        if isinstance(name, str) and isinstance(server, dict):
            clean[name] = server
    return clean


def merge_mcp_config(base: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    base_servers = base.get("servers") if isinstance(base.get("servers"), dict) else {}
    local_servers = local.get("servers") if isinstance(local.get("servers"), dict) else {}
    merged["servers"] = {**base_servers, **local_servers}
    return merged


def require_server(name: str, settings: McpSettings) -> dict[str, Any]:
    server_name = name.strip()
    if not server_name:
        raise ValueError("mcp action requires server.")
    servers = load_config(settings)
    if server_name not in servers:
        same = [name for name in servers if name.casefold() == server_name.casefold()]  # RENT for Rent
        if len(same) == 1:
            server_name = same[0]
        else:
            raise ValueError(f"mcp server is not configured: {server_name}. Configured: {', '.join(sorted(servers)) or 'none'}.")
    server = servers[server_name]
    if not server.get("enabled", True):
        raise ValueError(f"mcp server is disabled: {server_name}")
    transport = str(server.get("transport") or "stdio")
    if transport == "streamable_http":
        if not isinstance(server.get("url"), str) or not server["url"].strip():
            raise ValueError(f"mcp server has no url: {server_name}")
        return server
    if transport != "stdio":
        raise ValueError(f"unsupported mcp transport for {server_name}: {transport}")
    if not isinstance(server.get("command"), str) or not server["command"].strip():
        raise ValueError(f"mcp server has no command: {server_name}")
    return server
