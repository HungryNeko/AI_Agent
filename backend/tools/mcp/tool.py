"""The mcp tool: list servers, list tools, call a tool."""

from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from agent.debug_log import log_event, log_exception
from tools.settings import McpSettings
from tools.mcp.files import prepare_mcp_arguments
from tools.mcp import catalog
from tools.mcp.config import load_config, require_server
from tools.mcp.guard import direct_write_message, is_read_only
from tools.mcp.sessions import run_session
from tools.mcp.images import extract_image_artifacts, redact_image_payloads
from tools.mcp.paths import trim_json


McpAction = Literal["listServers", "listTools", "describeTool", "callTool"]


@dataclass(frozen=True)
class McpRequest:
    action: McpAction
    server: str = ""
    tool: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    query: str = ""  # listTools: only tools that match these words


def execute(request: McpRequest, settings: McpSettings) -> dict[str, Any]:
    log_event("mcp.request", action=request.action, server=request.server, tool=request.tool, arguments=request.arguments)
    try:
        if not settings.can_model_call:
            raise ValueError("mcp is disabled for the model.")
        if request.action == "listServers":
            result = list_servers(settings)
        elif request.action == "listTools":
            result = list_tools(request.server, settings, query=request.query)
        elif request.action == "describeTool":
            result = describe_tool(request.server, request.tool, settings)
        elif request.action == "callTool":
            result = call_tool(request.server, request.tool, request.arguments, settings)
        else:
            raise ValueError(f"unknown mcp action: {request.action}")
    except Exception as exc:
        log_exception(
            "mcp.error",
            exc,
            action=request.action,
            server=request.server,
            tool=request.tool,
            arguments=request.arguments,
        )
        raise
    log_event("mcp.response", action=request.action, server=request.server, tool=request.tool, response=result)
    return result


def list_servers(settings: McpSettings) -> dict[str, Any]:
    config = load_config(settings)
    servers = []
    for name, server in sorted(config.items()):
        servers.append(
            {
                "name": name,
                "enabled": bool(server.get("enabled", True)),
                "transport": server.get("transport", "stdio"),
                "url": server.get("url", ""),
                "command": server.get("command", ""),
                "args": server.get("args", []),
            }
        )
    return {"action": "listServers", "servers": servers}


def list_tools(server_name: str, settings: McpSettings, *, raw: bool = False, query: str = "") -> dict[str, Any]:
    """`raw` (python code, the server test) is the server's whole answer; for the model it is a short index, loaded once
    and remembered, so that a server with dozens of tools does not fill the conversation."""

    server = require_server(server_name, settings)
    if raw:
        return {"action": "listTools", "server": server_name, "response": run_session(server, settings, method="tools/list", params={})}
    tools = catalog.tools_of(server_name, settings)
    return {"action": "listTools", "server": server_name, "response": catalog.index(server_name, tools, query)}


def describe_tool(server_name: str, tool_name: str, settings: McpSettings) -> dict[str, Any]:
    """The full definition (description and parameter schema) of one tool."""

    if not tool_name.strip():
        raise ValueError("mcp describeTool requires tool.")
    tools = catalog.tools_of(server_name, settings)
    return {"action": "describeTool", "server": server_name, "tool": tool_name, "response": catalog.describe(server_name, tools, tool_name)}


def call_tool(server_name: str, tool_name: str, arguments: dict[str, Any], settings: McpSettings, *, raw: bool = False) -> dict[str, Any]:
    if not tool_name.strip():
        raise ValueError("mcp callTool requires tool.")
    server = require_server(server_name, settings)
    # The one place every call passes (the mcp tool, parameterSave, python's call_mcp, automation): guard writes here.
    if settings.guard_writes and not is_read_only(server_name, tool_name, settings):
        raise ValueError(direct_write_message(server_name, tool_name))
    from tools.code import parameters as parameterSave

    arguments = parameterSave.to_wire(parameterSave.resolve_references(arguments))
    prepared_arguments, expanded_uploads = prepare_mcp_arguments(arguments)
    response = run_session(
        server,
        settings,
        method="tools/call",
        params={"name": tool_name, "arguments": prepared_arguments},
    )
    files = extract_image_artifacts(response)
    response_for_model = redact_image_payloads(response) if files else response
    result = {
        "action": "callTool",
        "server": server_name,
        "tool": tool_name,
        "response": response if raw else trim_json(response_for_model, settings.max_output_chars),
        "files": files,
    }
    if expanded_uploads:
        result["expandedUploads"] = expanded_uploads
    return result
