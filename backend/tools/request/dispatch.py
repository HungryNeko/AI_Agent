"""Which tool schemas a conversation gets, and turning the model's tool calls into requests."""

from __future__ import annotations
import json
from typing import Any
from tools.code import custom as createTool
from tools.code import parameters as parameterSave
from tools.chat import todo as todo
from tools.code import shell
from tools.memory import request as memory_request
from tools.packages import request as packages_request
from tools.web.native import NativeWebRequest
from tools.settings import ToolSettings
from tools.request.types import SYSTEM_TOOL_NAMES, ToolRequest
from tools.request.parse import parse_approval_request, parse_automation_request, parse_create_tool_request, parse_file_edit, parse_file_read, parse_history_request, parse_mcp_request, parse_model_request, parse_parameter_request, parse_plan_request, parse_question_request, parse_rag_request, parse_settings_request, parse_subagent_request
from tools.request.args import optional_int, require_string
from tools.mcp.changeset import parse_change_set
from tools.request.schemas import change_set_tool, shell_tool, curl_tool, file_editor_tool, file_reader_tool, mcp_tool, native_web_tool, python_tool, query_tool, rag_tool
from tools.request.schemas_app import packages_tool, agent_tool, approval_tool, automation_tool, create_tool, history_tool, memory_tool, model_tool, parameter_tool, plan_tool, question_tool, settings_tool, todo_tool


def build_openai_tools(settings: ToolSettings) -> list[dict[str, Any]]:
    """Build the `tools` payload for Chat Completions."""

    tools = []
    if settings.web_search.can_model_call and settings.allows("webSearch"):
        tools.append(
            query_tool(
                name="webSearch",
                description="Search the public web when current or external information is needed. If webSearchResult includes image URLs, include useful ones in the final answer as Markdown images using the exact URL.",
            )
        )
    if settings.allows("nativeWebSearch"):
        tools.append(native_web_tool("nativeWebSearch"))
    if settings.allows("webFetch"):
        tools.append(native_web_tool("webFetch"))
    if settings.rag.can_model_call and settings.allows("rag"):
        tools.append(rag_tool(read_only=settings.conversation_mode != "agent"))
    if settings.curl.can_model_call and settings.allows("curl"):
        tools.append(curl_tool())
    if settings.python.can_model_call and settings.allows("python"):
        tools.append(python_tool())
    if settings.python.can_model_call and settings.allows("shell"):
        tools.append(shell_tool())
    if settings.python.can_model_call and settings.allows("packages"):
        tools.append(packages_tool())
    if settings.file_reader.can_model_call and settings.allows("fileReader"):
        tools.append(file_reader_tool())
    if settings.file_editor.can_model_call and settings.allows("fileEditor"):
        tools.append(file_editor_tool(read_only=settings.conversation_mode != "agent"))
    if settings.mcp.can_model_call and settings.allows("mcp"):
        tools.append(mcp_tool())
    if settings.allows("changeSet"):
        tools.append(change_set_tool())
    if settings.history.can_model_call and settings.allows("history"):
        tools.append(history_tool())
    if settings.automation.can_model_call and settings.allows("automation"):
        tools.append(automation_tool())
        tools.append(settings_tool())
    tools.append(model_tool())
    if settings.allows("parameterSave"):
        tools.append(parameter_tool(read_only=settings.conversation_mode != "agent"))
    if settings.allows("plan"):
        tools.append(plan_tool())
    if settings.allows("todo"):
        tools.append(todo_tool())
    if settings.allows("memory"):
        tools.append(memory_tool())
    if settings.allows("createTool"):
        tools.append(create_tool())
        tools.extend(createTool.openai_schemas())
    if settings.question.can_model_call:
        tools.append(question_tool())
    if settings.allows("approval"):
        tools.append(approval_tool())
    if settings.allows("agent"):
        tools.append(agent_tool())
    return tools


def parse_openai_tool_calls(
    message: dict[str, Any],
    settings: ToolSettings,
) -> list[ToolRequest]:
    """Parse assistant `tool_calls` from an OpenAI-compatible response."""

    raw_tool_calls = message.get("tool_calls") or []
    if not isinstance(raw_tool_calls, list):
        raise ValueError("assistant tool_calls must be a list.")

    requests = [parse_one_tool_call(raw_tool_call, settings) for raw_tool_call in raw_tool_calls]
    for blocking in ("question", "approval"):
        if len(requests) > 1 and any(request.name == blocking for request in requests):
            raise ValueError(f"{blocking} must be the only tool call in an assistant step.")
    return requests


def parse_one_tool_call(raw_tool_call: object, settings: ToolSettings) -> ToolRequest:
    if not isinstance(raw_tool_call, dict):
        raise ValueError("tool_call must be an object.")

    call_id = raw_tool_call.get("id")
    function = raw_tool_call.get("function")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("tool_call.id is required.")
    if not isinstance(function, dict):
        raise ValueError("tool_call.function is required.")

    name = function.get("name")
    if name not in SYSTEM_TOOL_NAMES and not (isinstance(name, str) and name.startswith("custom__")):
        raise ValueError(f"Unknown tool: {name}")

    arguments = function.get("arguments") or "{}"
    if not isinstance(arguments, str):
        raise ValueError("tool_call.function.arguments must be a JSON string.")

    try:
        parsed_arguments = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ValueError(f"tool arguments must be valid JSON ({exc.msg} at character {exc.pos}). Start of what was received: {arguments[:160]!r}") from exc

    if not isinstance(parsed_arguments, dict):
        raise ValueError("tool arguments must be a JSON object.")

    validate_tool_allowed(name, settings)
    if name == "parameterSave":
        item = parse_parameter_request(parsed_arguments, settings)
        wrapped = None
        if item.action == "call":
            target = item.call["tool"]
            if target not in parameterSave.DATA_TOOLS and not target.startswith("custom__"):
                raise ValueError("parameterSave can only wrap data/query tools or Python/custom tools")
            wrapped = parse_one_tool_call({"id": call_id, "function": {
                "name": target, "arguments": json.dumps(item.call["arguments"]),
            }}, settings)
            if (wrapped.file_edit and wrapped.file_edit.action not in {"list", "read"}) or (
                wrapped.rag_request and wrapped.rag_request.action != "search"
            ):
                raise ValueError("parameterSave cannot wrap file writes or RAG ingestion")
        return ToolRequest(id=call_id, name=name, parameter_request=item, wrapped_request=wrapped)
    if name == "rag":
        rag_request = parse_rag_request(parsed_arguments)
        if settings.conversation_mode != "agent" and rag_request.action != "search":
            raise ValueError(f"rag action {rag_request.action} is not available in {settings.conversation_mode} mode.")
        return ToolRequest(id=call_id, name="rag", rag_request=rag_request)
    if name.startswith("custom__"):
        return ToolRequest(id=call_id, name=name, custom_arguments=parsed_arguments)
    if name == "nativeWebSearch":
        count = optional_int(parsed_arguments.get("count"))
        item = NativeWebRequest(
            kind="search",
            query=require_string(parsed_arguments, "query", "nativeWebSearch"),
            count=min(max(count, 1), 20) if count is not None else 5,
        )
        return ToolRequest(id=call_id, name="nativeWebSearch", native_web_request=item)
    if name == "webFetch":
        item = NativeWebRequest(kind="fetch", url=require_string(parsed_arguments, "url", "webFetch"))
        return ToolRequest(id=call_id, name="webFetch", native_web_request=item)
    if name == "curl":
        url = require_string(parsed_arguments, "url", "curl")
        return ToolRequest(id=call_id, name="curl", url=url)
    if name == "packages":
        return ToolRequest(id=call_id, name="packages", packages_request=packages_request.parse(parsed_arguments))
    if name == "shell":
        return ToolRequest(id=call_id, name="shell", shell_request=shell.parse(parsed_arguments))
    if name == "python":
        code = require_string(parsed_arguments, "code", "python")
        return ToolRequest(id=call_id, name="python", code=code)
    if name == "fileReader":
        return ToolRequest(id=call_id, name="fileReader", file_read=parse_file_read(parsed_arguments))
    if name == "fileEditor":
        file_edit = parse_file_edit(parsed_arguments)
        if settings.conversation_mode != "agent" and file_edit.action not in {"list", "read"}:
            raise ValueError(f"fileEditor action {file_edit.action} is not available in {settings.conversation_mode} mode.")
        return ToolRequest(id=call_id, name="fileEditor", file_edit=file_edit)
    if name == "mcp":
        return ToolRequest(id=call_id, name="mcp", mcp_request=parse_mcp_request(parsed_arguments))
    if name == "changeSet":
        return ToolRequest(id=call_id, name="changeSet", change_set_request=parse_change_set(parsed_arguments))
    if name == "history":
        return ToolRequest(id=call_id, name="history", history_request=parse_history_request(parsed_arguments))
    if name == "automation":
        return ToolRequest(id=call_id, name="automation", automation_request=parse_automation_request(parsed_arguments))
    if name == "settings":
        return ToolRequest(id=call_id, name="settings", settings_request=parse_settings_request(parsed_arguments))
    if name == "model":
        return ToolRequest(id=call_id, name="model", model_request=parse_model_request(parsed_arguments))
    if name == "plan":
        return ToolRequest(id=call_id, name="plan", plan_request=parse_plan_request(parsed_arguments))
    if name == "createTool":
        return ToolRequest(id=call_id, name="createTool", create_tool_request=parse_create_tool_request(parsed_arguments))
    if name == "question":
        return ToolRequest(id=call_id, name="question", question_request=parse_question_request(parsed_arguments))
    if name == "approval":
        return ToolRequest(id=call_id, name="approval", approval_request=parse_approval_request(parsed_arguments))
    if name == "agent":
        return ToolRequest(id=call_id, name="agent", subagent_request=parse_subagent_request(parsed_arguments))
    if name == "memory":
        return ToolRequest(id=call_id, name="memory", memory_request=memory_request.parse(parsed_arguments))
    if name == "todo":
        return ToolRequest(id=call_id, name="todo", todo_request=todo.parse(parsed_arguments))

    query = require_string(parsed_arguments, "query", "tool")
    return ToolRequest(id=call_id, name=name, query=query)


def validate_tool_allowed(name: str, settings: ToolSettings) -> None:
    if name == "question" and not settings.question.can_model_call:
        raise ValueError("question is disabled for this conversation.")
    base_name = "custom__*" if name.startswith("custom__") else name
    if not settings.allows(base_name):
        raise ValueError(f"{name} is not available in {settings.conversation_mode} mode.")
    if name == "webSearch" and not settings.web_search.can_model_call:
        raise ValueError("webSearch can only be called when web_search_mode is auto.")
    if name == "rag" and not settings.rag.can_model_call:
        raise ValueError("rag can only be called when rag_mode is on or auto.")
    if name == "curl" and not settings.curl.can_model_call:
        raise ValueError("curl can only be called when curl_mode is auto.")
    if name in {"python", "shell", "packages"} and not settings.python.can_model_call:
        raise ValueError("python can only be called when python_mode is auto.")
    if name == "fileReader" and not settings.file_reader.can_model_call:
        raise ValueError("fileReader can only be called when file_reader_mode is auto.")
    if name == "fileEditor" and not settings.file_editor.can_model_call:
        raise ValueError("fileEditor can only be called when file_editor_mode is auto.")
    if name == "mcp" and not settings.mcp.can_model_call:
        raise ValueError("mcp can only be called when mcp_mode is auto.")
    if name == "history" and not settings.history.can_model_call:
        raise ValueError("history can only be called when history_mode is auto.")
    if name == "automation" and not settings.automation.can_model_call:
        raise ValueError("automation can only be called when automation_mode is auto.")
    if name == "settings" and not settings.automation.can_model_call:
        raise ValueError("settings can only be called when automation_mode is auto.")
