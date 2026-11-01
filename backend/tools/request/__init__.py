"""OpenAI-compatible tool schemas and tool-call parsing."""

from tools.request.types import ToolName, SYSTEM_TOOL_NAMES, ToolRequest
from tools.request.dispatch import build_openai_tools, parse_openai_tool_calls, parse_one_tool_call, validate_tool_allowed
from tools.request.parse import parse_rag_request, parse_parameter_request, parse_file_read, parse_file_edit, parse_mcp_request, parse_history_request, parse_automation_request, parse_settings_request, parse_task_list, parse_subagent_request, parse_approval_request, parse_question_request, parse_model_request, parse_plan_request, parse_create_tool_request
from tools.request.args import require_string, optional_string, optional_bool, optional_int
from tools.request.schemas import native_web_tool, query_tool, RAG_SEARCH_TEXT, RAG_SEARCH_PROPERTIES, rag_tool, curl_tool, python_tool, file_reader_tool, file_editor_tool, mcp_tool
from tools.request.schemas_app import history_tool, automation_tool, settings_tool, question_tool, approval_tool, agent_tool, model_tool, parameter_tool, plan_tool, memory_tool, todo_tool, create_tool
from tools.request.schema_base import function_tool

__all__ = [
    "ToolName",
    "SYSTEM_TOOL_NAMES",
    "ToolRequest",
    "build_openai_tools",
    "parse_openai_tool_calls",
    "parse_one_tool_call",
    "validate_tool_allowed",
    "parse_rag_request",
    "parse_parameter_request",
    "parse_file_read",
    "parse_file_edit",
    "parse_mcp_request",
    "parse_history_request",
    "parse_automation_request",
    "parse_settings_request",
    "parse_task_list",
    "parse_subagent_request",
    "parse_approval_request",
    "parse_question_request",
    "parse_model_request",
    "parse_plan_request",
    "parse_create_tool_request",
    "require_string",
    "optional_string",
    "optional_bool",
    "optional_int",
    "native_web_tool",
    "query_tool",
    "RAG_SEARCH_TEXT",
    "RAG_SEARCH_PROPERTIES",
    "rag_tool",
    "curl_tool",
    "python_tool",
    "file_reader_tool",
    "file_editor_tool",
    "mcp_tool",
    "history_tool",
    "automation_tool",
    "settings_tool",
    "question_tool",
    "approval_tool",
    "agent_tool",
    "model_tool",
    "parameter_tool",
    "plan_tool",
    "memory_tool",
    "todo_tool",
    "create_tool",
    "function_tool",
]
