"""LangGraph flow for the small command-line agent demo."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict
from urllib.parse import unquote
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from agent import edit_approval, layout, packages_approval
from agent.citation_check import citation_check, route_after_citation_check
from agent.app_settings import load_app_settings
from agent.config import PROJECT_ROOT, load_system_prompt
from agent.debug_log import log_event, log_exception
from agent.instructions import load_instruction
from agent.config import native_endpoint_kinds, native_web_supported
from agent.llm import add_usage, complete_chat_once, consume_usage
from agent.references import resolve_reference_context
from agent.reviewer import ReviewDecision, earlier_user_messages, review_tool_request
from prompts.context import TOOL_BUDGET_NOTICE, build_context_prompt, format_current_time
from prompts.tools import build_tools_prompt_from_settings, format_available
from tools import rag, security
from tools.code import parameters as parameterSave
from tools.chat import todo as todo_tool
from tools.memory import core as memory_core
from tools.mcp import catalog as mcp_catalog
from tools.packages import request as packages_request
from tools.memory import request as memory_request
from tools.memory import searchable
from tools.app import models as model_tool
from tools.executor import execute_tool
from tools.request import ToolRequest, build_openai_tools, parse_openai_tool_calls
from tools.settings import ToolSettings, make_tool_settings

Message = dict[str, Any]
Route = Literal["assistant_step", "tool_call", "tool_error", "conversation_end"]


class AgentEvent(TypedDict, total=False):
    type: str
    step_id: int
    text: str
    tool: str
    query: str
    url: str
    code: str
    question: str
    options: list[str]
    multiple: bool
    title: str
    placeholder: str
    name: str
    content: str
    status: str
    state: ChatState
    parameters: list[dict[str, Any]]
    usage: dict[str, int]


class ChatState(TypedDict):
    message: str
    todos: NotRequired[list[dict[str, str]]]
    memory_readonly: NotRequired[bool]
    packages_allow_all: NotRequired[bool]
    memory_auto: NotRequired[bool]
    conversation_id: NotRequired[str]
    owner_conversation_id: NotRequired[str]
    parameters: NotRequired[list[dict[str, Any]]]
    messages: NotRequired[list[Message]]
    model: NotRequired[str]
    system_prompt: NotRequired[str]
    web_search: NotRequired[bool]
    web_search_mode: NotRequired[str]
    web_search_provider: NotRequired[str]
    web_search_auto_switch: NotRequired[bool]
    web_search_base_url: NotRequired[str]
    rag_mode: NotRequired[str]
    rag_include_knowledge: NotRequired[bool]
    rag_include_memory: NotRequired[bool]
    rag_include_skills: NotRequired[bool]
    curl: NotRequired[bool]
    curl_mode: NotRequired[str]
    python: NotRequired[bool]
    python_mode: NotRequired[str]
    file_reader: NotRequired[bool]
    file_reader_mode: NotRequired[str]
    file_editor: NotRequired[bool]
    file_editor_mode: NotRequired[str]
    file_editor_approval: NotRequired[str]
    mcp: NotRequired[bool]
    mcp_mode: NotRequired[str]
    history: NotRequired[bool]
    history_mode: NotRequired[str]
    automation: NotRequired[bool]
    automation_mode: NotRequired[str]
    question_mode: NotRequired[str]
    developer_mode: NotRequired[bool]
    conversation_mode: NotRequired[str]
    attachments: NotRequired[list[dict[str, Any]]]
    rag_context: NotRequired[str]
    web_search_results: NotRequired[list[str]]
    rag_results: NotRequired[list[str]]
    conversation_summary: NotRequired[str]
    include_tool_rules: NotRequired[bool]
    include_context_rules: NotRequired[bool]
    tool_error: NotRequired[str]
    settings: NotRequired[ToolSettings]
    initialized: NotRequired[bool]
    tool_rounds: NotRequired[int]
    max_tool_rounds: NotRequired[int]
    response: NotRequired[str]
    tool_events: NotRequired[list[AgentEvent]]
    question_pending: NotRequired[dict[str, Any] | None]
    plan: NotRequired[dict[str, str] | None]
    tools_announced: NotRequired[bool]
    rev: NotRequired[int]
    blocked_tools: NotRequired[list[str]]
    run_id: NotRequired[str]
    python_timeout_seconds: NotRequired[float]
    bridge_depth: NotRequired[int]
    subagent_model: NotRequired[str]
    reasoning_effort: NotRequired[str]
    subagent_reasoning_effort: NotRequired[str]
    turn_usage: NotRequired[dict[str, int] | None]
    citation_retries: NotRequired[int]
    injected_results: NotRequired[list[int]]
    plan_sent: NotRequired[str]


def saved_rag_search_options() -> dict[str, Any]:
    """The user's saved RAG search settings (reranker and default method), read fresh for every turn."""

    try:
        saved = load_app_settings().get("rag_search") or {}
    except Exception:  # noqa: BLE001 - unreadable settings fall back to the defaults
        saved = {}
    return {
        "rag_rerank": str(saved.get("rerank") or "off"),
        "rag_rerank_model": str(saved.get("rerank_model") or ""),
        "rag_default_method": str(saved.get("default_method") or "hybrid"),
        "rag_require_citations": bool(saved.get("require_citations", True)),
    }


def saved_change_set_options() -> dict[str, Any]:
    """changeSet is read on the server each turn: neither the client's state nor the model can switch it off."""

    try:
        saved = load_app_settings()["change_set"]
    except (OSError, ValueError, KeyError):
        return {"guard_writes": True}  # unreadable settings must not remove the guard
    return {
        "guard_writes": saved["enabled"],
        "read_only_tools": tuple(saved["read_only_tools"]),
        "write_tools": tuple(saved["write_tools"]),
    }


def first_state(state: ChatState) -> dict[str, Any]:
    """Initialize backend-only settings and the fixed first system prompt."""

    settings = make_tool_settings(
        web_search=state.get("web_search") if "web_search_mode" not in state else None,
        web_search_mode=state.get("web_search_mode", "auto"),
        web_search_provider=state.get("web_search_provider", "duckduckgo"),
        web_search_auto_switch=state.get("web_search_auto_switch", False),
        web_search_base_url=state.get("web_search_base_url"),
        rag_mode=state.get("rag_mode", "auto"),
        rag_include_knowledge=state.get("rag_include_knowledge", True),
        rag_include_memory=state.get("rag_include_memory", True),
        rag_include_skills=state.get("rag_include_skills", True),
        **saved_rag_search_options(),
        curl=state.get("curl") if "curl_mode" not in state else None,
        curl_mode=state.get("curl_mode", "auto"),
        python=state.get("python") if "python_mode" not in state else None,
        python_mode=state.get("python_mode", "auto"),
        python_timeout_seconds=float(state.get("python_timeout_seconds", 60.0)),
        file_reader=state.get("file_reader") if "file_reader_mode" not in state else None,
        file_reader_mode=state.get("file_reader_mode", "auto"),
        file_editor=state.get("file_editor") if "file_editor_mode" not in state else None,
        file_editor_mode=state.get("file_editor_mode", "auto"),
        file_editor_approval=state.get("file_editor_approval", "auto"),
        mcp=state.get("mcp") if "mcp_mode" not in state else None,
        mcp_mode=state.get("mcp_mode", "auto"),
        history=state.get("history") if "history_mode" not in state else None,
        history_mode=state.get("history_mode", "off"),
        automation=state.get("automation") if "automation_mode" not in state else None,
        automation_mode=state.get("automation_mode", "off"),
        question_mode=state.get("question_mode", "light"),
        conversation_mode=state.get("conversation_mode", "agent"),
    )

    conversation_id = state.get("conversation_id") or uuid4().hex
    settings = replace(
        settings,
        mcp=replace(settings.mcp, **saved_change_set_options()),
        conversation_id=conversation_id,
        owner_conversation_id=str(state.get("owner_conversation_id") or conversation_id),
        memory_writable=not state.get("memory_readonly"),
        blocked_tools=tuple(state.get("blocked_tools") or ()),
        run_id=str(state.get("run_id") or ""),
        model=str(state.get("model") or ""),
        bridge_depth=int(state.get("bridge_depth") or 0),
        security_level=security.current_level(),  # server-side only: the client's state cannot raise it
        subagent_model=str(state.get("subagent_model") or ""),
        reasoning_effort=str(state.get("reasoning_effort") or "default"),
        subagent_reasoning=str(state.get("subagent_reasoning_effort") or "default"),
        native_tools=native_endpoint_kinds(state.get("model") or None) if settings.web_search.native else (),
    )
    if state.get("initialized") and state.get("messages"):
        return {"settings": settings, "conversation_id": conversation_id, "conversation_mode": settings.conversation_mode}

    system_prompt = load_system_prompt(
        web_search_mode=settings.web_search.mode,
        rag_mode=settings.rag.mode,
        curl_mode=settings.curl.mode,
        python_mode=settings.python.mode,
        file_reader_mode=settings.file_reader.mode,
        file_editor_mode=settings.file_editor.mode,
        mcp_mode=settings.mcp.mode,
        history_mode=settings.history.mode,
        instruction_text=load_instruction(),
        core_memory=core_memory_prompt(),
        include_tool_rules=True,
        include_context_rules=True,
    )
    if state.get("system_prompt"):
        system_prompt = f"{system_prompt}\n\nuserSystemPrompt:\n{state['system_prompt'].strip()}"

    return {
        "messages": [{"role": "system", "content": system_prompt}],
        "settings": settings,
        "conversation_id": conversation_id,
        "initialized": True,
        "tool_rounds": 0,
        "response": "",
        "tool_events": [],
        "question_pending": None,
        "tools_announced": False,
    }


def conversation_begin(state: ChatState) -> dict[str, Any]:
    """Add one user turn plus the small dynamic context visible this turn."""

    settings = state["settings"]
    log_event(
        "turn.begin",
        message=state["message"],
        model=state.get("model"),
        max_tool_rounds=state.get("max_tool_rounds", 20),
        tools=settings.model_view()["available"],
    )
    rag_results = list(state.get("rag_results") or [])
    auto_rag_context = rag.auto_context(state["message"], settings.rag)
    if auto_rag_context:
        rag_results.append(auto_rag_context)

    context_text = build_context_prompt(
        conversation_summary=state.get("conversation_summary"),
    )
    # Results already shown to the model (they sit in the history as tool messages / earlier context) are
    # not injected again: repeating them every turn grows the prompt quadratically and is all cache misses.
    web_results = list(state.get("web_search_results") or [])
    seen_web, seen_rag = seen_result_counts(state, len(web_results), len(rag_results))
    tool_text = build_tools_prompt_from_settings(
        settings,
        rag_context=state.get("rag_context"),
        web_search_results=web_results[seen_web:],
        rag_results=rag_results[seen_rag:],
        include_available=not state.get("tools_announced", False),
    )
    time_text = format_current_time()
    reference_text = resolve_reference_context(state["message"])
    attachment_text, image_parts = build_attachment_context(state.get("attachments") or [])
    active_plan = state.get("plan") or {}
    plan_text = ""
    plan_sent = state.get("plan_sent", "")
    if active_plan and settings.conversation_mode in {"plan", "agent"}:
        plan_text = (
            "activePlan:\n"
            f"name: {active_plan.get('name', 'implementation-plan')}\n"
            f"status: {active_plan.get('status', 'draft')}\n"
            f"content:\n{active_plan.get('content', '')}"
        )
        # The plan is only repeated when it changed; otherwise the earlier copy is still in the history.
        digest = hashlib.sha1(plan_text.encode("utf-8")).hexdigest()
        if digest == plan_sent:
            plan_text = ""
        else:
            plan_sent = digest
    native_web_text = ""
    if settings.web_search.native:
        native_web_text = (
            'nativeWebSearch: "enabled"'
            if native_web_supported(state.get("model"))
            else 'nativeWebSearch: "unavailable: the current provider has no native web search configured"'
        )
    user_parts = [
        part
        for part in [
            time_text,
            f'conversationMode: "{settings.conversation_mode}"',
            f'questionMode: "{state.get("question_mode", "light")}"',
            'developerMode: "enabled"' if state.get("developer_mode") else "",
            native_web_text,
            context_text,
            tool_text,
            reference_text,
            attachment_text,
            plan_text,
            f'userMessage: "{state["message"]}"',
        ]
        if part
    ]
    messages = list(state.get("messages") or [])
    user_text = "\n\n".join(user_parts)
    content: str | list[dict[str, Any]]
    if image_parts:
        content = [{"type": "text", "text": user_text}, *image_parts]
    else:
        content = user_text
    messages.append({"role": "user", "content": content})

    return {
        "messages": messages,
        "rag_results": rag_results,
        "tool_error": "",
        "tool_rounds": 0,
        "response": "",
        "tool_events": [],
        "question_pending": None,
        "tools_announced": True,
        "conversation_mode": settings.conversation_mode,
        "turn_usage": None,
        "citation_retries": 0,
        "plan_sent": plan_sent,
    }


def seen_result_counts(state: ChatState, web_total: int, rag_total: int) -> tuple[int, int]:
    """How many web/RAG results earlier turns already showed (0 after compression or when out of range)."""

    counts = state.get("injected_results") or [0, 0]
    seen_web, seen_rag = (int(counts[0]), int(counts[1])) if len(counts) == 2 else (0, 0)
    return (seen_web if seen_web <= web_total else 0, seen_rag if seen_rag <= rag_total else 0)


def build_attachment_context(attachments: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    lines: list[str] = []
    image_parts: list[dict[str, Any]] = []
    if not attachments:
        return "", []
    lines.append(
        "uploadedAttachments:\n"
        "Use these uploaded files when the user asks about attachments. For remote MCP file inputs, prefer absoluteUrl when present; for local MCP tools, use path. For batch uploads, pass every relevant file as an array if the MCP tool schema supports it."
    )
    for index, attachment in enumerate(attachments, start=1):
        path_text = str(attachment.get("path") or "")
        filename = str(attachment.get("filename") or Path(path_text).name or f"upload-{index}")
        content_type = str(attachment.get("content_type") or mimetypes.guess_type(filename)[0] or "")
        url = str(attachment.get("url") or "")
        absolute_url = str(attachment.get("absolute_url") or "")
        try:
            path = resolve_upload_path(path_text)
        except ValueError as exc:
            lines.append(f"- {filename}: unavailable ({exc})")
            continue
        detail = (
            f"- {filename}\n"
            f"  path: {relative_to_project(path)}\n"
            f"  mime: {content_type or 'application/octet-stream'}\n"
            f"  sizeBytes: {path.stat().st_size}"
        )
        if url:
            detail += f"\n  url: {url}"
        if absolute_url:
            detail += f"\n  absoluteUrl: {absolute_url}"
        lines.append(detail)
        if content_type.startswith("image/"):
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{content_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}",
                    },
                }
            )
        elif path.suffix.lower() in {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".tsv", ".log", ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css"}:
            text = path.read_text(encoding="utf-8", errors="replace")[:12000]
            lines.append(f"  textPreview:\n{text}")
    return "\n".join(lines), image_parts


def resolve_upload_path(path_text: str) -> Path:
    if path_text.startswith("/api/uploads/"):
        parts = path_text.split("/", 4)
        if len(parts) == 5:
            path_text = layout.upload_url_to_path(parts[3], unquote(parts[4]))
    raw = Path(path_text)
    path = raw if raw.is_absolute() else PROJECT_ROOT / raw
    resolved = path.resolve()
    if not layout.is_upload_path(relative_to_project(resolved)):
        raise ValueError("path is not an uploaded file")
    if not resolved.is_file():
        raise ValueError("file not found")
    return resolved


def relative_to_project(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")


def core_memory_prompt() -> str:
    """The core memory for the system prompt of a new conversation; a broken memory store never stops a chat."""

    try:
        return memory_core.prompt_section()
    except Exception as exc:  # noqa: BLE001
        log_exception("memory.core_error", exc)
        return ""


def agent_parameters(settings: ToolSettings) -> list[dict[str, Any]]:
    """The saved parameters of this agent (a sub-agent has its own, inside its parent's folder)."""

    if not settings.conversation_id:
        return []
    return parameterSave.list_parameters(settings.conversation_id, owner=settings.owner_conversation_id)


def assistant_step(state: ChatState) -> dict[str, Any]:
    """Ask the model once. Routing decides whether this is final or needs tools."""

    settings = state["settings"]
    messages = list(state["messages"])
    tools = build_openai_tools(settings)
    budget_spent = tool_budget_reached(state)
    if budget_spent:
        log_event(
            "tool_budget.exceeded",
            tool_rounds=state.get("tool_rounds", 0),
            max_tool_rounds=state.get("max_tool_rounds", 20),
        )
        messages.append({"role": "user", "content": TOOL_BUDGET_NOTICE})
        # Keep the same tools array and forbid calling them: dropping `tools` would change the very
        # start of the prompt and miss the provider's prompt cache for the whole conversation.

    request_messages = list(messages)
    extra_options: dict[str, Any] = {"native_web": True} if settings.web_search.native else {}
    if budget_spent:
        extra_options["tool_choice"] = "none"
    if settings.reasoning_effort != "default":
        extra_options["reasoning_effort"] = settings.reasoning_effort
    assistant_message = complete_chat_once(
        request_messages,
        model=state.get("model"),
        tools=tools,
        **extra_options,
    )
    turn_usage = add_usage(state.get("turn_usage"), consume_usage())
    messages = request_messages + [assistant_message]

    has_tool_calls = bool(assistant_message.get("tool_calls") or [])
    if budget_spent and has_tool_calls:
        return {
            "messages": messages,
            "response": str(assistant_message.get("content") or "Unable to produce a final answer."),
            "turn_usage": turn_usage,
        }

    return {
        "messages": messages,
        "response": "" if has_tool_calls else str(assistant_message.get("content") or ""),
        "turn_usage": turn_usage,
    }


def route_after_assistant_step(state: ChatState) -> Route:
    last_message = last_assistant_message(state)
    if state.get("response", "").startswith("Error:"):
        return "conversation_end"
    if (last_message.get("tool_calls") or []) and tool_budget_allows(state):
        return "tool_call"
    return "conversation_end"


def tool_call(state: ChatState) -> dict[str, Any]:
    """Run all tool calls from the last assistant message."""

    settings = state["settings"]
    try:
        tool_requests = parse_openai_tool_calls(last_assistant_message(state), settings)
    except ValueError as exc:
        log_exception("tool.parse_error", exc, assistant_message=last_assistant_message(state))
        return {"tool_error": str(exc)}

    messages = list(state["messages"])
    web_search_results = list(state.get("web_search_results") or [])
    rag_results = list(state.get("rag_results") or [])
    tool_events: list[AgentEvent] = []
    question_pending: dict[str, Any] | None = None
    active_model = state.get("model")
    active_plan = dict(state.get("plan") or {})
    active_todos = list(state.get("todos") or [])
    # Manual approval pauses the turn for the user, which only the main agent can do (sub-agents cannot ask).
    pause_for_edits = settings.file_editor.approval == "manual" and settings.allows("approval")
    pending_edits: list[dict[str, Any]] = []
    pending_ops: list[dict[str, Any]] = []

    for request in tool_requests:
        previous_parameters = agent_parameters(settings)
        review_decision = maybe_review_tool_request(request, state)
        if review_decision and not review_decision.approved:
            result = f'toolError: "aiReview denied {request.name}: {review_decision.reason}"'
            tool_events.append({"type": "ai_review", "tool": request.name, "text": f"denied: {review_decision.reason}"})
        else:
            if review_decision:
                tool_events.append({"type": "ai_review", "tool": request.name, "text": f"approved: {review_decision.reason}"})
            if request.name == "todo" and request.todo_request:
                # The checklist is part of the chat state, so the graph (not the executor) applies and reads it.
                active_todos, result = todo_tool.apply(request.todo_request, active_todos)
                if request.todo_request.action != "get":
                    tool_events.append({"type": "todos_updated", "tool": "todo", "todos": active_todos})
            elif request.name == "packages" and request.packages_request:
                # A library change is shown to the user first (what and how big); the server makes it after approval.
                try:
                    security.require_tool("packages")
                    result, operation = packages_request.handle(
                        request.packages_request, allow_all=bool(state.get("packages_allow_all")), writable=settings.memory_writable
                    )
                    if operation is not None:
                        pending_ops.append(operation)
                except Exception as exc:  # noqa: BLE001
                    result = f'toolError: "packages failed: {exc}"'
            else:
                result = execute_tool(request, reviewed_tool_settings(request, settings))
                if request.name == "mcp" and request.mcp_request and request.mcp_request.action in {"listTools", "describeTool"}:
                    result = mcp_catalog.deduplicate(result, messages)  # the model already has it: do not spend its tokens twice
        if pause_for_edits and request.name == "fileEditor" and request.file_edit and file_editor_approval_required(result):
            pending_edits.append(edit_approval.pending_edit(request.file_edit, result))
            result += edit_approval.PAUSE_NOTE
        current_parameters = agent_parameters(settings)
        if current_parameters != previous_parameters:
            tool_events.append({"type": "parameters_changed", "tool": "parameterSave",
                                "text": f"Conversation parameters: {len(current_parameters)}",
                                "parameters": current_parameters})
        messages.append(
            {
                "role": "tool",
                "tool_call_id": request.id,
                "content": result,
            }
        )
        if request.name == "webSearch":
            web_search_results.append(result)
        if request.name == "rag":
            rag_results.append(result)
        if result.startswith("toolError:"):
            tool_events.append({"type": "error", "text": result})
        elif request.name == "question" and request.question_request:
            item = request.question_request
            question_pending = {
                "question": item.question,
                "options": list(item.options),
                "multiple": item.multiple,
                "title": item.title,
                "placeholder": item.placeholder,
            }
            tool_events.append({"type": "question_required", "tool": "question", **question_pending})
        elif request.name == "approval" and request.approval_request:
            item = request.approval_request
            # Same pause mechanism as question: the turn ends until the user decides.
            question_pending = {
                "kind": "approval",
                "action": item.action,
                "title": item.title,
                "details": item.details,
                "risk": item.risk,
            }
            tool_events.append({"type": "approval_request", "tool": "approval", **question_pending})
        elif request.name == "settings":
            tool_events.append({"type": "settings_changed", "tool": "settings", "text": result})
        elif request.name == "model" and request.model_request:
            if request.model_request.action == "switch":
                active_model = model_tool.resolve_model_selection(request.model_request)
                tool_events.append({"type": "model_changed", "tool": "model", "text": active_model})
            elif request.model_request.action == "refresh":
                tool_events.append({"type": "models_changed", "tool": "model", "text": result})
        elif request.name == "memory" and request.memory_request and not result.startswith("toolError"):
            told = memory_request.notice(request.memory_request, result)
            if told:
                tool_events.append({"type": told[0], "tool": "memory", "text": told[1]})
        elif request.name == "rag" and searchable.PATH_PREFIX in result:
            used = result.count(searchable.PATH_PREFIX)
            tool_events.append({"type": "memory_used", "tool": "rag", "text": f"Used memory ({used} found by search)"})
        elif request.name == "plan" and request.plan_request:
            item = request.plan_request
            active_plan = {
                "name": item.name.strip() or active_plan.get("name") or "implementation-plan",
                "content": item.content.strip(),
                "status": "ready" if item.action == "finalize" else "draft",
            }
            event_type = "plan_ready" if item.action == "finalize" else "plan_updated"
            tool_events.append({"type": event_type, "tool": "plan", **active_plan})
        elif request.name == "fileEditor" and file_editor_approval_required(result) and not pause_for_edits:
            tool_events.append({"type": "approval_required", "tool": "fileEditor", "text": result})

    if pending_edits and question_pending is None:
        question_pending = edit_approval.approval_request(pending_edits)
        tool_events.append({"type": "approval_request", "tool": "fileEditor", **question_pending})
    elif pending_ops and question_pending is None:
        question_pending = packages_approval.approval_request(pending_ops)
        tool_events.append({"type": "approval_request", "tool": "packages", **question_pending})

    update: dict[str, Any] = {
        "messages": messages,
        "web_search_results": web_search_results,
        "rag_results": rag_results,
        "tool_events": tool_events,
        "tool_rounds": state.get("tool_rounds", 0) + 1,
        "tool_error": "",
        "question_pending": question_pending,
        "plan": active_plan or None,
        "todos": active_todos,
        "parameters": agent_parameters(settings),
    }
    if active_model:
        update["model"] = active_model
    return update

def route_after_tool_call(state: ChatState) -> Route:
    if state.get("tool_error"):
        return "tool_error"
    if state.get("question_pending"):
        return "conversation_end"
    return "assistant_step"


def tool_error(state: ChatState) -> dict[str, Any]:
    """Return a tool error message so the model can correct its next step."""

    error = state.get("tool_error") or "unknown tool error"
    log_event("tool.error_prompt", error=error)
    reminder = f"toolError: {error}\n{format_available(state['settings'])}"
    messages = list(state["messages"])
    tool_call_ids = read_last_tool_call_ids(state)

    if tool_call_ids:
        for tool_call_id in tool_call_ids:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": reminder,
                }
            )
    else:
        messages.append({"role": "user", "content": reminder})

    return {
        "messages": messages,
        "tool_error": "",
        "tool_rounds": state.get("tool_rounds", 0) + 1,
    }


def conversation_end(state: ChatState) -> dict[str, Any]:
    return {
        "response": state.get("response", ""),
        "injected_results": [len(state.get("web_search_results") or []), len(state.get("rag_results") or [])],
    }


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("first_state", first_state)
    graph.add_node("conversation_begin", conversation_begin)
    graph.add_node("assistant_step", assistant_step)
    graph.add_node("tool_call", tool_call)
    graph.add_node("tool_error", tool_error)
    graph.add_node("citation_check", citation_check)
    graph.add_node("conversation_end", conversation_end)

    graph.add_edge(START, "first_state")
    graph.add_edge("first_state", "conversation_begin")
    graph.add_edge("conversation_begin", "assistant_step")
    graph.add_conditional_edges(
        "assistant_step",
        route_after_assistant_step,
        {
            "tool_call": "tool_call",
            "conversation_end": "citation_check",  # a final answer is checked before the turn ends
        },
    )
    graph.add_conditional_edges(
        "citation_check",
        route_after_citation_check,
        {
            "assistant_step": "assistant_step",
            "conversation_end": "conversation_end",
        },
    )
    graph.add_conditional_edges(
        "tool_call",
        route_after_tool_call,
        {
            "assistant_step": "assistant_step",
            "tool_error": "tool_error",
            "conversation_end": "conversation_end",
        },
    )
    graph.add_edge("tool_error", "assistant_step")
    graph.add_edge("conversation_end", END)
    return graph.compile(checkpointer=checkpointer)


def new_chat_state(
    *,
    model: str | None = None,
    system_prompt: str | None = None,
    web_search: bool = False,
    web_search_mode: str = "auto",
    web_search_provider: str = "duckduckgo",
    web_search_auto_switch: bool = False,
    web_search_base_url: str | None = None,
    rag_mode: str = "auto",
    rag_include_knowledge: bool = True,
    rag_include_memory: bool = True,
    rag_include_skills: bool = True,
    curl: bool = False,
    curl_mode: str = "auto",
    python: bool = False,
    python_mode: str = "auto",
    file_reader: bool = False,
    file_reader_mode: str = "auto",
    file_editor: bool = False,
    file_editor_mode: str = "auto",
    file_editor_approval: str = "auto",
    mcp: bool = False,
    mcp_mode: str = "auto",
    history: bool = False,
    history_mode: str = "off",
    automation: bool = False,
    automation_mode: str = "off",
    question_mode: str = "light",
    developer_mode: bool = False,
    conversation_mode: str = "agent",
    rag_context: str | None = None,
    web_search_results: list[str] | None = None,
    rag_results: list[str] | None = None,
    conversation_summary: str | None = None,
    include_tool_rules: bool = False,
    include_context_rules: bool = False,
    tool_error: str | None = None,
    max_tool_rounds: int = 20,
) -> ChatState:
    resolved_web_search_mode = "auto" if web_search and web_search_mode == "off" else web_search_mode
    resolved_curl_mode = "auto" if curl and curl_mode == "off" else curl_mode
    resolved_python_mode = "auto" if python and python_mode == "off" else python_mode
    resolved_file_reader_mode = "auto" if file_reader and file_reader_mode == "off" else file_reader_mode
    resolved_file_editor_mode = "auto" if file_editor and file_editor_mode == "off" else file_editor_mode
    resolved_mcp_mode = "auto" if mcp and mcp_mode == "off" else mcp_mode
    resolved_history_mode = "auto" if history and history_mode == "off" else history_mode
    resolved_automation_mode = "auto" if automation and automation_mode == "off" else automation_mode
    state: ChatState = {
        "message": "",
        "web_search": web_search,
        "web_search_mode": resolved_web_search_mode,
        "web_search_provider": web_search_provider,
        "web_search_auto_switch": web_search_auto_switch,
        "rag_mode": rag_mode,
        "rag_include_knowledge": rag_include_knowledge,
        "rag_include_memory": rag_include_memory,
        "rag_include_skills": rag_include_skills,
        "curl": curl,
        "curl_mode": resolved_curl_mode,
        "python": python,
        "python_mode": resolved_python_mode,
        "file_reader": file_reader,
        "file_reader_mode": resolved_file_reader_mode,
        "file_editor": file_editor,
        "file_editor_mode": resolved_file_editor_mode,
        "file_editor_approval": file_editor_approval,
        "mcp": mcp,
        "mcp_mode": resolved_mcp_mode,
        "history": history,
        "history_mode": resolved_history_mode,
        "automation": automation,
        "automation_mode": resolved_automation_mode,
        "question_mode": question_mode,
        "developer_mode": developer_mode,
        "conversation_mode": conversation_mode,
        "max_tool_rounds": max_tool_rounds,
    }
    if web_search_base_url:
        state["web_search_base_url"] = web_search_base_url
    if model:
        state["model"] = model
    if system_prompt:
        state["system_prompt"] = system_prompt
    if rag_context:
        state["rag_context"] = rag_context
    if web_search_results:
        state["web_search_results"] = web_search_results
    if rag_results:
        state["rag_results"] = rag_results
    if conversation_summary:
        state["conversation_summary"] = conversation_summary
    if include_tool_rules:
        state["include_tool_rules"] = include_tool_rules
    if include_context_rules:
        state["include_context_rules"] = include_context_rules
    if tool_error:
        state["tool_error"] = tool_error
    return state


def run_turn(state: ChatState, message: str) -> ChatState:
    app = build_graph()
    next_state = dict(state)
    next_state["message"] = message
    return app.invoke(next_state)


def stream_turn(state: ChatState, message: str) -> Iterator[AgentEvent]:
    """Run one turn and yield simple UI events from LangGraph streaming."""

    app = build_graph()
    current_state: ChatState = dict(state)
    current_state["message"] = message

    try:
        for chunk in app.stream(current_state, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            for node, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                current_state.update(update)
                if node == "assistant_step":
                    step_id = current_state.get("tool_rounds", 0) + 1
                    for event in describe_assistant_progress_events(current_state):
                        yield {**event, "step_id": step_id}
                    for event in describe_tool_call_events(current_state):
                        yield {**event, "step_id": step_id}
                if node in {"tool_call", "citation_check"}:
                    yield from update.get("tool_events") or []
                if update.get("tool_error"):
                    yield {"type": "error", "text": str(update["tool_error"])}
    except Exception as exc:
        log_exception("turn.stream_error", exc, message=message, state=current_state)
        raise

    log_event("turn.end", response=current_state.get("response", ""), state=current_state)
    final_event: AgentEvent = {
        "type": "assistant",
        "text": current_state.get("response", ""),
        "state": current_state,
    }
    if current_state.get("turn_usage"):
        final_event["usage"] = current_state["turn_usage"]
    yield final_event


def run_agent(
    message: str,
    *,
    model: str | None = None,
    system_prompt: str | None = None,
    web_search: bool = False,
    web_search_mode: str = "auto",
    web_search_provider: str = "duckduckgo",
    web_search_base_url: str | None = None,
    rag_mode: str = "auto",
    rag_include_knowledge: bool = True,
    rag_include_memory: bool = True,
    rag_include_skills: bool = True,
    curl: bool = False,
    curl_mode: str = "auto",
    python: bool = False,
    python_mode: str = "auto",
    file_reader: bool = False,
    file_reader_mode: str = "auto",
    file_editor: bool = False,
    file_editor_mode: str = "auto",
    file_editor_approval: str = "auto",
    mcp: bool = False,
    mcp_mode: str = "auto",
    history: bool = False,
    history_mode: str = "off",
    question_mode: str = "light",
    developer_mode: bool = False,
    conversation_mode: str = "agent",
    rag_context: str | None = None,
    web_search_results: list[str] | None = None,
    rag_results: list[str] | None = None,
    conversation_summary: str | None = None,
    include_tool_rules: bool = False,
    include_context_rules: bool = False,
    tool_error: str | None = None,
    max_tool_rounds: int = 20,
) -> str:
    state = new_chat_state(
        model=model,
        system_prompt=system_prompt,
        web_search=web_search,
        web_search_mode=web_search_mode,
        web_search_provider=web_search_provider,
        web_search_base_url=web_search_base_url,
        rag_mode=rag_mode,
        rag_include_knowledge=rag_include_knowledge,
        rag_include_memory=rag_include_memory,
        rag_include_skills=rag_include_skills,
        curl=curl,
        curl_mode=curl_mode,
        python=python,
        python_mode=python_mode,
        file_reader=file_reader,
        file_reader_mode=file_reader_mode,
        file_editor=file_editor,
        file_editor_mode=file_editor_mode,
        file_editor_approval=file_editor_approval,
        mcp=mcp,
        mcp_mode=mcp_mode,
        history=history,
        history_mode=history_mode,
        question_mode=question_mode,
        developer_mode=developer_mode,
        conversation_mode=conversation_mode,
        rag_context=rag_context,
        web_search_results=web_search_results,
        rag_results=rag_results,
        conversation_summary=conversation_summary,
        include_tool_rules=include_tool_rules,
        include_context_rules=include_context_rules,
        tool_error=tool_error,
        max_tool_rounds=max_tool_rounds,
    )
    result = run_turn(state, message)
    return result.get("response", "")


def tool_call_key(request: ToolRequest) -> str:
    if request.name == "webSearch":
        return f"{request.name}:{request.query}"
    if request.name in {"nativeWebSearch", "webFetch"} and request.native_web_request:
        item = request.native_web_request
        return f"{request.name}:{item.query}:{item.url}:{item.count}"
    if request.name == "rag" and request.rag_request:
        item = request.rag_request
        return (
            f"rag:{item.action}:{item.query}:{item.path}:{item.name}:{item.split_mode}:{item.chunk_model}:{item.overwrite}"
            f":{item.method}:{item.rerank}:{item.limit}:{','.join(item.sources)}"
        )
    if request.name == "curl":
        return f"{request.name}:{request.url}"
    if request.name == "python":
        return f"{request.name}:{request.code}"
    if request.name == "fileReader" and request.file_read:
        item = request.file_read
        return f"{request.name}:{item.path}:{item.start_page}:{item.end_page}:{item.sheet}:{item.max_chars}"
    if request.name == "fileEditor" and request.file_edit:
        edit = request.file_edit
        return f"{request.name}:{edit.action}:{edit.path}:{edit.old_text}:{edit.new_text}:{edit.anchor}:{edit.content}"
    if request.name == "mcp" and request.mcp_request:
        mcp_request = request.mcp_request
        return f"{request.name}:{mcp_request.action}:{mcp_request.server}:{mcp_request.tool}:{mcp_request.arguments}"
    if request.name == "changeSet" and request.change_set_request:
        return f"{request.name}:{request.change_set_request.steps}"
    if request.name == "question" and request.question_request:
        item = request.question_request
        return f"{request.name}:{item.question}:{item.options}:{item.multiple}"
    if request.name == "approval" and request.approval_request:
        return f"{request.name}:{request.approval_request.action}:{request.approval_request.details}"
    if request.name == "agent" and request.subagent_request:
        item = request.subagent_request
        if item.action in {"status", "wait", "result"}:
            return f"{request.name}:{request.id}"  # checking on agents may legitimately repeat
        return f"{request.name}:{item.action}:{item.ids}:{item.message}:{[(t.name, t.prompt) for t in item.tasks]}"
    return request.name


def tool_budget_allows(state: ChatState) -> bool:
    max_rounds = int(state.get("max_tool_rounds", 20))
    return max_rounds < 0 or state.get("tool_rounds", 0) < max_rounds


def tool_budget_reached(state: ChatState) -> bool:
    return not tool_budget_allows(state)



def describe_agent_request(request: ToolRequest) -> str:
    item = request.subagent_request
    if item is None:
        return "missing subagent_request"
    if item.action == "spawn":
        names = ", ".join(task.name for task in item.tasks)
        return f"spawn {len(item.tasks)} ({names}){'' if item.wait else ' in background'}"
    return f"{item.action} {', '.join(item.ids)}".strip()


def describe_file_edit_target(request: ToolRequest) -> str:
    if not request.file_edit:
        return "missing file_edit"
    edit = request.file_edit
    return f"{edit.action} {edit.path}".strip()


def describe_change_set(request: ToolRequest) -> str:
    item = request.change_set_request
    writes = ", ".join(f"{step.do.server}.{step.do.tool}" for step in item.steps)
    return f"{item.goal} [{writes}]".strip()


def describe_mcp_target(request: ToolRequest) -> str:
    if not request.mcp_request:
        return "missing mcp_request"
    item = request.mcp_request
    return f"{item.action} {item.server} {item.tool}".strip()


def format_repeated_tool_call_error(request: ToolRequest, previous_count: int) -> str:
    target = describe_tool_call_target(request)
    return (
        f'toolError: "repeated tool call blocked: {request.name} already used '
        f'{previous_count} times with this exact input this turn: {target}. '
        "Use a different source/input or answer from available results."
        '"'
    )

def describe_tool_call_target(request: ToolRequest) -> str:
    if request.name == "curl":
        return request.url
    if request.name == "python":
        return request.code
    if request.name == "shell" and request.shell_request:
        return request.shell_request.command
    if request.name == "packages" and request.packages_request:
        return f"{request.packages_request.action} {' '.join(request.packages_request.requirements or request.packages_request.names or (request.packages_request.name,))}".strip()
    if request.name == "rag" and request.rag_request:
        return request.rag_request.query or request.rag_request.path
    if request.name == "fileReader" and request.file_read:
        return request.file_read.path
    if request.name == "fileEditor":
        return describe_file_edit_target(request)
    if request.name == "mcp":
        return describe_mcp_target(request)
    if request.name == "changeSet" and request.change_set_request:
        return describe_change_set(request)
    if request.name == "question" and request.question_request:
        return request.question_request.question
    if request.name == "approval" and request.approval_request:
        return request.approval_request.action
    if request.name == "agent" and request.subagent_request:
        return describe_agent_request(request)
    return request.query


def file_editor_approval_required(result: str) -> bool:
    return result.startswith("fileEditorResult:") and "approvalRequired: True" in result


def maybe_review_tool_request(request: ToolRequest, state: ChatState) -> ReviewDecision | None:
    request = request.wrapped_request or request
    settings = state["settings"]
    if settings.file_editor.approval != "aiReview" or not is_high_risk_tool_request(request):
        return None
    try:
        return review_tool_request(
            request,
            user_message=state.get("message", ""),
            assistant_message=last_assistant_message(state),
            model=state.get("model"),
            earlier_user_messages=earlier_user_messages(list(state.get("messages") or []), state.get("message", "")),
        )
    except Exception as exc:  # noqa: BLE001
        log_exception("ai_review.error", exc, tool=request.name, target=describe_tool_call_target(request))
        return ReviewDecision(False, f"reviewer failed: {exc}")


def reviewed_tool_settings(request: ToolRequest, settings: ToolSettings) -> ToolSettings:
    if request.name == "fileEditor" and settings.file_editor.approval == "aiReview":
        return replace(settings, file_editor=replace(settings.file_editor, approval="auto"))
    return settings


def is_high_risk_tool_request(request: ToolRequest) -> bool:
    request = request.wrapped_request or request
    if request.name == "rag" and request.rag_request:
        return request.rag_request.action == "ingest"
    if request.name == "fileEditor" and request.file_edit:
        return request.file_edit.action not in {"list", "read"}
    if request.name in {"python", "shell"} or request.name.startswith("custom__"):
        return True
    if request.name == "mcp" and request.mcp_request:
        return request.mcp_request.action == "callTool"
    if request.name == "changeSet":
        return True
    if request.name == "automation" and request.automation_request:
        return request.automation_request.action in {"script", "mcp", "configureMcp"}
    if request.name == "settings" and request.settings_request:
        return request.settings_request.action in {"update", "replace"}
    return False


def describe_assistant_progress_events(state: ChatState) -> Iterator[AgentEvent]:
    assistant_message = last_assistant_message(state)
    if not assistant_message.get("tool_calls"):
        return
    text = str(assistant_message.get("content") or "").strip()
    if text:
        yield {"type": "assistant_progress", "text": text}


def describe_tool_call_events(state: ChatState) -> Iterator[AgentEvent]:
    settings = state.get("settings")
    if not settings:
        return
    try:
        requests = parse_openai_tool_calls(last_assistant_message(state), settings)
    except ValueError:
        return
    for request in requests:
        yield describe_tool_request(request)


def describe_tool_request(request: ToolRequest) -> AgentEvent:
    if request.name in {"nativeWebSearch", "webFetch"} and request.native_web_request:
        item = request.native_web_request
        target = item.query or item.url
        event: AgentEvent = {"type": "tool_call", "tool": request.name, "text": f"{request.name}: {target}"}
        if item.query:
            event["query"] = item.query
        if item.url:
            event["url"] = item.url
        return event
    if request.name == "webSearch":
        return {
            "type": "tool_call",
            "tool": request.name,
            "query": request.query,
            "text": f"webSearch: {request.query}",
        }
    if request.name == "rag":
        item = request.rag_request
        if item and item.action == "ingest":
            return {
                "type": "tool_call",
                "tool": request.name,
                "action": item.action,
                "path": item.path,
                "text": f"rag: ingest {item.path}",
            }
        return {
            "type": "tool_call",
            "tool": request.name,
            "query": item.query if item else "",
            "text": f"rag: {item.query if item else ''}",
        }
    if request.name == "curl":
        return {
            "type": "tool_call",
            "tool": request.name,
            "url": request.url,
            "text": f"curl: {request.url}",
        }
    if request.name == "python":
        first_line = request.code.splitlines()[0] if request.code.splitlines() else ""
        return {
            "type": "tool_call",
            "tool": request.name,
            "code": request.code,
            "text": f"python: {first_line[:120]}",
        }
    if request.name == "fileReader" and request.file_read:
        return {
            "type": "tool_call",
            "tool": request.name,
            "path": request.file_read.path,
            "text": f"fileReader: {request.file_read.path}",
        }
    if request.name == "fileEditor" and request.file_edit:
        edit = request.file_edit
        return {
            "type": "tool_call",
            "tool": request.name,
            "action": edit.action,
            "path": edit.path,
            "text": f"fileEditor: {edit.action} {edit.path}".strip(),
        }
    if request.name == "mcp" and request.mcp_request:
        item = request.mcp_request
        target = item.tool or item.server
        return {
            "type": "tool_call",
            "tool": request.name,
            "action": item.action,
            "text": f"mcp: {item.action} {target}".strip(),
        }
    if request.name == "history" and request.history_request:
        item = request.history_request
        target = item.conversation_id or item.query or ""
        return {
            "type": "tool_call",
            "tool": request.name,
            "action": item.action,
            "text": f"history: {item.action} {target}".strip(),
        }
    if request.name == "automation" and request.automation_request:
        item = request.automation_request
        target = item.title or item.mcp_tool or item.mcp_server or ""
        return {
            "type": "tool_call",
            "tool": request.name,
            "action": item.action,
            "text": f"automation: {item.action} {target}".strip(),
        }
    if request.name == "question" and request.question_request:
        return {
            "type": "tool_call",
            "tool": request.name,
            "text": f"question: {request.question_request.question}",
        }
    if request.name == "approval" and request.approval_request:
        return {
            "type": "tool_call",
            "tool": request.name,
            "text": f"approval: {request.approval_request.action}",
        }
    if request.name == "agent" and request.subagent_request:
        return {"type": "tool_call", "tool": request.name, "text": f"agent: {describe_agent_request(request)}"}
    if request.name == "changeSet" and request.change_set_request:
        return {"type": "tool_call", "tool": request.name, "text": f"changeSet: {describe_change_set(request)}"}
    return {
        "type": "tool_call",
        "tool": request.name,
        "text": f"tool: {request.name}",
    }


def last_assistant_message(state: ChatState) -> Message:
    for message in reversed(state.get("messages") or []):
        if message.get("role") == "assistant":
            return message
    return {}


def read_last_tool_call_ids(state: ChatState) -> list[str]:
    ids: list[str] = []
    for tool_call in last_assistant_message(state).get("tool_calls") or []:
        if isinstance(tool_call, dict) and isinstance(tool_call.get("id"), str):
            ids.append(tool_call["id"])
    return ids


# first_state: initialize fixed prompt rules -> conversation_begin
# conversation_begin: previous messages + user message + auto tool context + available tools -> assistant_step
# assistant_step: model answers or requests tools -> conversation_end or tool_call
# conversation_end: return the answer, ready for the next CLI input
# tool_call: execute one or more tool calls and return results to the model -> assistant_step or tool_error
# tool_error: tell the model why the call failed and remind it of the right format -> assistant_step
# compact: future node; summarize old messages when the context becomes too long -> conversation_begin
