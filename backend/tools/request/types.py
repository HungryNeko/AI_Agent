"""The parsed form of one tool call."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from tools.code import custom as createTool
from tools.code import parameters as parameterSave
from tools.chat import todo as todo
from tools.code.shell import ShellRequest
from tools.packages.request import PackagesRequest
from tools.memory import request as memory_request
from tools.memory.request import MemoryRequest
from tools.app.settings_tool import SettingsRequest
from tools.app.automation import AutomationRequest
from tools.code.custom import CreateToolRequest
from tools.files.editor import FileEditRequest
from tools.files.reader import FileReadRequest
from tools.app.history import HistoryRequest
from tools.mcp import McpRequest
from tools.mcp.changeset import ChangeSetRequest
from tools.app.models import ModelRequest
from tools.chat.plan import PlanRequest
from tools.chat.todo import TodoRequest
from tools.chat.approval import ApprovalRequest
from tools.web.native import NativeWebRequest
from tools.chat.question import QuestionRequest
from tools.subagent import SubagentRequest
from tools.rag import RagRequest


ToolName = str
SYSTEM_TOOL_NAMES = {
    "webSearch",
    "nativeWebSearch",
    "webFetch",
    "rag",
    "curl",
    "python",
    "shell",
    "fileReader",
    "fileEditor",
    "mcp",
    "changeSet",
    "history",
    "automation",
    "settings",
    "question",
    "approval",
    "agent",
    "model",
    "plan",
    "todo",
    "memory",
    "packages",
    "createTool",
    "parameterSave",
}


@dataclass(frozen=True)
class ToolRequest:
    id: str
    name: ToolName
    query: str = ""
    url: str = ""
    code: str = ""
    rag_request: RagRequest | None = None
    file_read: FileReadRequest | None = None
    file_edit: FileEditRequest | None = None
    mcp_request: McpRequest | None = None
    change_set_request: ChangeSetRequest | None = None
    history_request: HistoryRequest | None = None
    automation_request: AutomationRequest | None = None
    settings_request: SettingsRequest | None = None
    model_request: ModelRequest | None = None
    plan_request: PlanRequest | None = None
    todo_request: TodoRequest | None = None
    shell_request: ShellRequest | None = None
    packages_request: PackagesRequest | None = None
    memory_request: MemoryRequest | None = None
    create_tool_request: CreateToolRequest | None = None
    custom_arguments: dict[str, Any] | None = None
    question_request: QuestionRequest | None = None
    approval_request: ApprovalRequest | None = None
    native_web_request: NativeWebRequest | None = None
    subagent_request: SubagentRequest | None = None
    parameter_request: parameterSave.ParameterRequest | None = None
    wrapped_request: ToolRequest | None = None
