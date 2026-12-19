"""One parser per tool: the model's JSON arguments into that tool's request type."""

from __future__ import annotations
import json
from typing import Any
from tools.code import custom as createTool
from tools.code import parameters as parameterSave
from tools.app.settings_tool import SettingsRequest
from tools.app.automation import AutomationRequest
from tools.code.custom import CreateToolRequest
from tools.files.editor import FileEditRequest
from tools.files.reader import FileReadRequest
from tools.app.history import HistoryRequest
from tools.mcp import McpRequest
from tools.app.models import ModelRequest
from tools.chat.plan import PlanRequest
from tools.chat.approval import ApprovalRequest, normalize_risk
from tools.chat.question import QuestionRequest
from tools.subagent import MAX_BLOCKING_SECONDS, MAX_TASK_LIST_ITEMS, MAX_TASK_PROMPT_CHARS, MAX_TASKS_PER_CALL, SUBAGENT_ACTIONS, SubagentRequest, SubagentTask, TaskItem
from tools.rag import RagRequest, normalize_method, normalize_sources
from tools.settings import ToolSettings
from tools.request.args import optional_bool, optional_int, optional_string, require_string


def parse_rag_request(arguments: dict[str, Any]) -> RagRequest:
    action = optional_string(arguments.get("action")) or "search"
    if action not in {"search", "ingest"}:
        raise ValueError("rag action must be one of: search, ingest.")
    query = optional_string(arguments.get("query")).strip()
    path = optional_string(arguments.get("path")).strip()
    if action == "search" and not query:
        raise ValueError("rag search requires a non-empty query.")
    if action == "ingest" and not path:
        raise ValueError("rag ingest requires an uploaded file path.")
    split_mode = optional_string(arguments.get("splitMode")) or "simple"
    if split_mode not in {"simple", "llm"}:
        raise ValueError("rag splitMode must be one of: simple, llm.")
    sources = arguments.get("sources") or []
    if not isinstance(sources, list):
        raise ValueError("rag sources must be an array.")
    rerank = arguments.get("rerank")
    limit = optional_int(arguments.get("limit"))
    searching = action == "search"
    method_text = optional_string(arguments.get("method")).strip()  # empty: the user's default method applies
    return RagRequest(
        action=action,
        query=query,
        path=path,
        name=optional_string(arguments.get("name")).strip(),
        split_mode=split_mode,
        chunk_model=optional_string(arguments.get("chunkModel")).strip(),
        overwrite=optional_bool(arguments.get("overwrite")),
        method=normalize_method(method_text) if searching and method_text else "",
        rerank=rerank if searching and isinstance(rerank, bool) else None,
        limit=max(1, min(10, limit)) if searching and limit else None,
        sources=normalize_sources([str(item) for item in sources]) if searching else (),
    )


def parse_parameter_request(arguments: dict[str, Any], settings: ToolSettings) -> parameterSave.ParameterRequest:
    action = require_string(arguments, "action", "parameterSave")
    if action not in {"call", "list", "inspect", "delete"}:
        raise ValueError("parameterSave action must be call, list, inspect, or delete")
    allowed = {
        "call": {"action", "call", "save"}, "list": {"action"},
        "inspect": {"action", "ref", "path", "offset", "limit"}, "delete": {"action", "ref"},
    }[action]
    unknown = set(arguments) - allowed
    if unknown:
        raise ValueError(f"parameterSave {action} unsupported fields: {', '.join(sorted(unknown))}; allowed: {', '.join(sorted(allowed))}")
    if action == "delete" and settings.conversation_mode != "agent":
        raise ValueError("parameterSave delete is only available in Agent mode")
    call = arguments.get("call", {})
    if not isinstance(call, dict):
        raise ValueError("parameterSave call must be an object")
    if action == "call":
        unknown = set(call) - {"tool", "arguments"}
        if unknown:
            raise ValueError(f"parameterSave call unsupported fields: {', '.join(sorted(unknown))}; allowed: tool, arguments")
        require_string(call, "tool", "parameterSave call")
        if not isinstance(call.get("arguments"), dict):
            raise ValueError("parameterSave call.arguments must be an object")
    saves = arguments.get("save", [])
    if not isinstance(saves, list) or len(saves) > 30:
        raise ValueError("parameterSave save must be an array of at most 30 entries")
    normalized = []
    for item in saves:
        if not isinstance(item, dict):
            raise ValueError("parameterSave save entry must be an object")
        unknown = set(item) - {"name", "path", "type"}
        if unknown:
            raise ValueError(f"parameterSave save unsupported fields: {', '.join(sorted(unknown))}; allowed: name, path, type")
        name = require_string(item, "name", "parameterSave save")
        data_type = item.get("type", "auto")
        path = item.get("path", "")
        if not isinstance(data_type, str) or data_type not in {"auto", "json", "ndarray", "table", "dataframe"}:
            raise ValueError("parameterSave save.type must be auto, json, ndarray, table, or dataframe; it converts the selected value after path extraction")
        if not isinstance(path, str):
            raise ValueError("parameterSave save.path must be a dot-path string relative to the decoded tool result (a variable name for Python)")
        if action == "call" and call["tool"] == "python" and not path:
            raise ValueError("Python save entries require a variable path, e.g. values")
        normalized.append({"name": name, "path": path, "type": data_type})
    offset, limit = arguments.get("offset", 0), arguments.get("limit", 0)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= 20:
        raise ValueError("inspect offset must be nonnegative; limit must be 0 to 20")
    ref = require_string(arguments, "ref", "parameterSave") if action in {"inspect", "delete"} else ""
    path = arguments.get("path", "")
    if not isinstance(path, str):
        raise ValueError("parameterSave path must be a string")
    return parameterSave.ParameterRequest(action, call, tuple(normalized), ref, path, offset, limit)


def parse_file_read(arguments: dict[str, Any]) -> FileReadRequest:
    return FileReadRequest(
        path=require_string(arguments, "path", "fileReader"),
        start_page=optional_int(arguments.get("startPage")),
        end_page=optional_int(arguments.get("endPage")),
        sheet=optional_string(arguments.get("sheet")),
        max_chars=optional_int(arguments.get("maxChars")),
    )


def parse_file_edit(arguments: dict[str, Any]) -> FileEditRequest:
    action = require_string(arguments, "action", "fileEditor")
    if action not in {"list", "read", "write", "replace", "insertAfter", "insertBefore", "append"}:
        raise ValueError("fileEditor action must be one of: list, read, write, replace, insertAfter, insertBefore, append.")
    return FileEditRequest(
        action=action,
        path=optional_string(arguments.get("path")),
        content=optional_string(arguments.get("content")),
        old_text=optional_string(arguments.get("oldText")),
        new_text=optional_string(arguments.get("newText")),
        anchor=optional_string(arguments.get("anchor")),
        pattern=optional_string(arguments.get("pattern")) or "**/*",
        overwrite=optional_bool(arguments.get("overwrite")),
        replace_all=optional_bool(arguments.get("replaceAll")),
        start_line=optional_int(arguments.get("startLine")),
        end_line=optional_int(arguments.get("endLine")),
        max_results=optional_int(arguments.get("maxResults")) or 80,
    )


def parse_mcp_request(arguments: dict[str, Any]) -> McpRequest:
    if not str(arguments.get("action") or "").strip():
        raise ValueError(
            "mcp needs `action`: listServers, listTools (server, optional query), describeTool (server, tool) or "
            "callTool (server, tool, arguments)."
        )
    action = require_string(arguments, "action", "mcp")
    if action not in {"listServers", "listTools", "describeTool", "callTool"}:
        raise ValueError("mcp action must be one of: listServers, listTools, describeTool, callTool.")
    raw_arguments = arguments.get("arguments", {})
    if raw_arguments is None:
        raw_arguments = {}
    if not isinstance(raw_arguments, dict):
        raise ValueError("mcp arguments must be an object.")
    return McpRequest(
        action=action,
        server=optional_string(arguments.get("server")),
        tool=optional_string(arguments.get("tool")),
        arguments=raw_arguments,
        query=optional_string(arguments.get("query")),
    )


def parse_history_request(arguments: dict[str, Any]) -> HistoryRequest:
    action = require_string(arguments, "action", "history")
    if action not in {"list", "read", "search"}:
        raise ValueError("history action must be one of: list, read, search.")
    limit = optional_int(arguments.get("limit")) or 10
    return HistoryRequest(
        action=action,
        conversation_id=optional_string(arguments.get("conversationId")),
        query=optional_string(arguments.get("query")),
        limit=max(1, min(50, limit)),
    )


def parse_automation_request(arguments: dict[str, Any]) -> AutomationRequest:
    action = require_string(arguments, "action", "automation")
    if action not in {"script", "mcp", "configureMcp", "reminder", "llm"}:
        raise ValueError("automation action must be one of: script, mcp, configureMcp, reminder, llm.")
    raw_mcp_arguments = arguments.get("mcpArguments", {})
    if raw_mcp_arguments is None:
        raw_mcp_arguments = {}
    raw_mcp_config = arguments.get("mcpConfig", {})
    if raw_mcp_config is None:
        raw_mcp_config = {}
    raw_schedule = arguments.get("schedule", {})
    if raw_schedule is None:
        raw_schedule = {}
    if not isinstance(raw_mcp_arguments, dict) or not isinstance(raw_mcp_config, dict) or not isinstance(raw_schedule, dict):
        raise ValueError("automation mcpArguments, mcpConfig, and schedule must be objects.")
    return AutomationRequest(
        action=action,
        title=optional_string(arguments.get("title")),
        prompt=optional_string(arguments.get("prompt")),
        code=optional_string(arguments.get("code")),
        mcp_server=optional_string(arguments.get("mcpServer")),
        mcp_tool=optional_string(arguments.get("mcpTool")),
        mcp_arguments=raw_mcp_arguments,
        mcp_config=raw_mcp_config,
        schedule=raw_schedule,
        target_automation=optional_string(arguments.get("targetAutomationId")),
        create_new=optional_bool(arguments.get("createNew")),
    )


def parse_settings_request(arguments: dict[str, Any]) -> SettingsRequest:
    action = require_string(arguments, "action", "settings")
    if action not in {"read", "update", "replace"}:
        raise ValueError("settings action must be one of: read, update, replace.")
    raw_patch = arguments.get("patch", {})
    raw_settings = arguments.get("settings", {})
    if raw_patch is None:
        raw_patch = {}
    if raw_settings is None:
        raw_settings = {}
    if not isinstance(raw_patch, dict) or not isinstance(raw_settings, dict):
        raise ValueError("settings patch and settings must be objects.")
    return SettingsRequest(action=action, patch=raw_patch, settings=raw_settings)


def parse_task_list(raw: object) -> list[TaskItem]:
    """The task list the agent must state before it creates any task."""

    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "agent spawn requires `taskList`: state the full list of tasks you are about to create "
            "(array of {id, title}) before spawning any of them."
        )
    if len(raw) > MAX_TASK_LIST_ITEMS:
        raise ValueError(f"taskList may have at most {MAX_TASK_LIST_ITEMS} items.")
    items: list[TaskItem] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, str):
            entry = {"title": entry}
        if not isinstance(entry, dict):
            raise ValueError("each taskList item must be a string or an object with id and title.")
        title = optional_string(entry.get("title")).strip()
        if not title:
            raise ValueError("each taskList item needs a non-empty `title`.")
        item_id = optional_string(entry.get("id")).strip() or f"t{index + 1}"
        if any(existing.id == item_id for existing in items):
            raise ValueError(f"duplicate taskList id: {item_id}.")
        items.append(TaskItem(id=item_id[:40], title=title[:200]))
    return items


def parse_subagent_request(arguments: dict[str, Any]) -> SubagentRequest:
    action = require_string(arguments, "action", "agent")
    if action not in SUBAGENT_ACTIONS:
        raise ValueError(f"agent action must be one of: {', '.join(SUBAGENT_ACTIONS)}.")

    raw_ids = arguments.get("ids")
    single = optional_string(arguments.get("id")).strip()
    if raw_ids is None:
        raw_ids = [single] if single else []
    if not isinstance(raw_ids, list) or any(not isinstance(item, str) for item in raw_ids):
        raise ValueError("agent ids must be an array of strings.")
    ids = tuple(dict.fromkeys(item.strip() for item in raw_ids if item.strip()))

    task_list: list[TaskItem] = []
    tasks: list[SubagentTask] = []
    if action == "spawn":
        task_list = parse_task_list(arguments.get("taskList"))
        raw_tasks = arguments.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            raise ValueError("agent spawn requires a non-empty `tasks` array.")
        if len(raw_tasks) > MAX_TASKS_PER_CALL:
            raise ValueError(f"agent spawn accepts at most {MAX_TASKS_PER_CALL} tasks per call.")
        for index, item in enumerate(raw_tasks):
            if not isinstance(item, dict):
                raise ValueError("each agent task must be an object.")
            prompt = require_string(item, "prompt", "agent task")
            if len(prompt) > MAX_TASK_PROMPT_CHARS:
                raise ValueError(f"agent task prompt is longer than {MAX_TASK_PROMPT_CHARS} characters.")
            tools_mode = optional_string(item.get("tools")).strip() or "full"
            if tools_mode not in {"full", "readonly"}:
                raise ValueError("agent task tools must be full or readonly.")
            rounds = optional_int(item.get("maxRounds"))
            python_timeout = item.get("pythonTimeout")
            known = {entry.id for entry in task_list}
            task_id = optional_string(item.get("taskId")).strip()
            if not task_id and len(raw_tasks) == len(task_list):
                task_id = task_list[index].id  # same length: map by position
            if task_id not in known:
                raise ValueError(
                    "each agent task needs `taskId` pointing at an item of `taskList` "
                    f"(known ids: {', '.join(sorted(known))})."
                )
            tasks.append(
                SubagentTask(
                    name=optional_string(item.get("name")).strip()[:60] or f"agent-{index + 1}",
                    prompt=prompt,
                    task_id=task_id,
                    tools=tools_mode,  # type: ignore[arg-type]
                    model=optional_string(item.get("model")).strip(),
                    max_rounds=min(max(rounds, 1), 100) if rounds is not None else 30,
                    python_timeout=float(min(max(python_timeout, 10), 7200))
                    if isinstance(python_timeout, (int, float)) and not isinstance(python_timeout, bool)
                    else 1800.0,
                )
            )
    message = optional_string(arguments.get("message")).strip()
    if action == "send" and (len(ids) != 1 or not message):
        raise ValueError("agent send requires exactly one `id` and a non-empty `message`.")
    if action in {"result", "cancel"} and not ids:
        raise ValueError(f"agent {action} requires `id` or `ids`.")

    timeout = arguments.get("timeout")
    timeout_seconds = (
        float(min(max(timeout, 1), MAX_BLOCKING_SECONDS))
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
        else MAX_BLOCKING_SECONDS
    )
    wait = arguments.get("wait", True)
    return SubagentRequest(
        action=action,  # type: ignore[arg-type]
        task_list=tuple(task_list),
        tasks=tuple(tasks),
        ids=ids,
        message=message,
        wait=wait if isinstance(wait, bool) else True,
        timeout=timeout_seconds,
    )


def parse_approval_request(arguments: dict[str, Any]) -> ApprovalRequest:
    return ApprovalRequest(
        action=require_string(arguments, "action", "approval"),
        title=optional_string(arguments.get("title")).strip(),
        details=optional_string(arguments.get("details")).strip(),
        risk=normalize_risk(arguments.get("risk")),
    )


def parse_question_request(arguments: dict[str, Any]) -> QuestionRequest:
    question = require_string(arguments, "question", "question")
    raw_options = arguments.get("options", [])
    if raw_options is None:
        raw_options = []
    if not isinstance(raw_options, list) or any(not isinstance(item, str) for item in raw_options):
        raise ValueError("question options must be an array of strings.")
    options = tuple(dict.fromkeys(item.strip() for item in raw_options if item.strip()))
    return QuestionRequest(
        question=question,
        options=options,
        multiple=optional_bool(arguments.get("multiple")),
        title=optional_string(arguments.get("title")).strip(),
        placeholder=optional_string(arguments.get("placeholder")).strip(),
    )


def parse_model_request(arguments: dict[str, Any]) -> ModelRequest:
    action = require_string(arguments, "action", "model")
    if action not in {"list", "refresh", "switch"}:
        raise ValueError("model action must be one of: list, refresh, switch.")
    return ModelRequest(
        action=action,
        provider=optional_string(arguments.get("provider")).strip(),
        model=optional_string(arguments.get("model")).strip(),
    )


def parse_plan_request(arguments: dict[str, Any]) -> PlanRequest:
    action = require_string(arguments, "action", "plan")
    if action not in {"update", "finalize"}:
        raise ValueError("plan action must be one of: update, finalize.")
    return PlanRequest(
        action=action,
        name=optional_string(arguments.get("name")).strip(),
        content=optional_string(arguments.get("content")),
    )


def parse_create_tool_request(arguments: dict[str, Any]) -> CreateToolRequest:
    action = require_string(arguments, "action", "createTool")
    if action not in {"list", "read", "save", "delete"}:
        raise ValueError("createTool action must be one of: list, read, save, delete.")
    parameters = arguments.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("createTool parameters must be an object")
    return CreateToolRequest(
        action=action,
        name=optional_string(arguments.get("name")).strip(),
        description=optional_string(arguments.get("description")),
        parameters=parameters,
        code=optional_string(arguments.get("code")),
    )
