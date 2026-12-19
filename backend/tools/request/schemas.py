"""Schemas of the data and file tools (web, rag, curl, python, files, mcp)."""

from __future__ import annotations
import json
from typing import Any, Literal
from tools.request.schema_base import function_tool


def native_web_tool(name: Literal["nativeWebSearch", "webFetch"]) -> dict[str, Any]:
    if name == "nativeWebSearch":
        return function_tool(
            name=name,
            description=(
                "Search the web with the model provider's own search engine. Supports operators such as site:, -site:, "
                "lang:, after: and before:. Use it for current or external information; read a promising result in full with webFetch."
            ),
            properties={
                "query": {"type": "string", "description": "The search query (up to 128 characters)."},
                "count": {"type": "integer", "description": "Number of results, 1-20 (default 5)."},
            },
            required=["query"],
        )
    return function_tool(
        name=name,
        description="Fetch one public web page through the provider's fetch service and return its text as Markdown. Prefer it over curl for reading web pages.",
        properties={"url": {"type": "string", "description": "An http(s) URL without credentials."}},
        required=["url"],
    )


def query_tool(*, name: Literal["webSearch", "rag"], description: str) -> dict[str, Any]:
    return function_tool(
        name=name,
        description=description,
        properties={
            "query": {
                "type": "string",
                "description": "The search query.",
            }
        },
        required=["query"],
    )


RAG_SEARCH_TEXT = (
    "Search local knowledge, memory (data/memory), and skills (data/skills/<name>/SKILL.md). Two retrievers index the "
    "same chunks: bm25 (keywords) and vector (similarity). Pick method per question: hybrid (default) fuses both and "
    "suits most questions; bm25 for exact names, identifiers, error messages and rare terms; vector for paraphrases and "
    "questions that describe an idea in other words. If results look off-topic, retry with the other method or set "
    "rerank=true, which re-scores the best candidates with a model (slower, more precise). Results include sourceType, "
    "path, section and the context that was indexed with the chunk. Citations are mandatory: every result has a `cite:` "
    "tag, and an answer that uses a result must cite it with that tag copied exactly, for example [knowledge/api.md#3]. "
    "Quote only text that really is in the cited chunk. The system checks every citation: a tag no search returned, or a "
    "quote that is not in the chunk, sends your answer back for a rewrite. If no result was relevant, say so and end the "
    'answer with the line "Sources: none used".'
)
RAG_SEARCH_PROPERTIES = {
    "query": {"type": "string", "description": "Required for search."},
    "method": {"type": "string", "enum": ["hybrid", "vector", "bm25"], "description": "Search only. Default hybrid."},
    "rerank": {"type": "boolean", "description": "Search only. Re-score the best candidates with a reranker. Defaults to the user's setting."},
    "limit": {"type": "integer", "description": "Search only. Results to return, 1-10 (default 5)."},
    "sources": {
        "type": "array",
        "items": {"type": "string", "enum": ["knowledge", "memory", "skill"]},
        "description": "Search only. Restrict the search to these sources.",
    },
}


def rag_tool(*, read_only: bool = False) -> dict[str, Any]:
    return function_tool(
        name="rag",
        description=f"{RAG_SEARCH_TEXT} This mode is read-only." if read_only else (
            f"{RAG_SEARCH_TEXT} Ingest adds an uploaded document to user knowledge as Markdown: first inspect "
            "the upload with fileReader, then pass the same path here; never copy the extracted content into "
            "tool arguments. Use simple splitting (free and deterministic) unless the user asks for llm splitting "
            "(a dedicated model with strict token limits and incremental caching)."
        ),
        properties={
            "action": {"type": "string", "enum": ["search"] if read_only else ["search", "ingest"]},
            **RAG_SEARCH_PROPERTIES,
            **({} if read_only else {
                "path": {"type": "string", "description": "Uploaded file path required for ingest."},
                "name": {"type": "string", "description": "Optional destination Markdown filename."},
                "splitMode": {"type": "string", "enum": ["simple", "llm"]},
                "chunkModel": {"type": "string", "description": "Dedicated configured model for LLM splitting."},
                "overwrite": {"type": "boolean"},
            }),
        },
        required=["action"],
    )


def curl_tool() -> dict[str, Any]:
    return function_tool(
        name="curl",
        description="Fetch one public http(s) API URL with GET when direct JSON/text/image data is needed. If the endpoint or parameters are uncertain, search the official API documentation first; after a failed request, do not retry the same URL blindly, change the endpoint or parameters instead. If curlResult contains image URLs or image content, include useful images in the final answer as Markdown images using the exact URL.",
        properties={
            "url": {
                "type": "string",
                "description": "Full http(s) URL to fetch, including query parameters.",
            }
        },
        required=["url"],
    )


def shell_tool() -> dict[str, Any]:
    return function_tool(
        name="shell",
        description="Run one command line like a terminal: install packages (pip, apt-get, conda), git, builds, tests, system checks, file operations. Each call is a new process, so `cd` and exported variables do not carry over (chain commands with && in one call); the working directory is this conversation's persistent workspace folder. It runs with the permissions of the current security level (the unprivileged user at L2, the backend itself at L3), has no stdin (pass -y or --yes to installers) and times out after timeoutSeconds (default 60, at most 900). Only commands that would wipe the system or a disk are refused. Prefer python for calculations and analysis, webSearch/curl for the web, fileReader/fileEditor for project files; use shell when a task needs the command line. Tell the user what a command will change before running one that installs, deletes or overwrites things.",
        properties={
            "command": {"type": "string", "description": "The command line, run with bash (sh) or cmd on Windows."},
            "timeoutSeconds": {"type": "number", "description": "How long to wait, default 60, at most 900."},
        },
        required=["command"],
    )


def python_tool() -> dict[str, Any]:
    return function_tool(
        name="python",
        description="Run Python for math, statistics, data analysis, plotting, and local scripting. The current working directory is the artifact directory of THIS call only (every call gets a fresh one); save charts/files there with relative names like chart.png. To keep state between python calls (checkpoints, intermediate data, results of a long job) write to the persistent folder named by the predefined string variable WORKSPACE (one per conversation, separate for each sub-agent), e.g. json.dump(state, open(os.path.join(WORKSPACE, 'state.json'), 'w')); WORKSPACE is also listed in the result when it has files. For lightweight coordinate maps, `from ai_agent_maps import write_osm_scatter` is available to create OpenStreetMap/Leaflet HTML scatter-map artifacts from lat/lon points; mention the returned HTML path in the answer. Before you submit, re-read the code: quotes and brackets balanced, every module imported (math, json, os, ...), colours written as 6-digit #RRGGBB, and note that matplotlib is a recent version (boxplot takes tick_labels=, not labels=). The time limit is 60 seconds by default. A ModuleNotFoundError means the library is not installed: use the packages tool (the user approves, after seeing the size) instead of calling pip from code; code cannot install libraries itself. If pythonResult lists image files, include them in the final answer as Markdown images using the exact returned path, for example ![chart](<path from the result>). Prefer webSearch or curl for web and API fetching. Local file reads, network access, imports, and normal Python introspection are available; obvious destructive operations and writes outside the artifact directory are blocked. Inside Python code (this tool and custom tools) these functions are predefined: call_mcp(server, tool, arguments) returns the data of an MCP tool, list_mcp_servers()/list_mcp_tools(server) list them, ask_llm(prompt, system=...) runs one model completion on your own prompt and returns the text, and run_agent(prompt, tools='full'|'readonly') runs a whole agent loop on your own prompt and returns its final answer. Time spent waiting on them does not count against the python timeout.",
        properties={
            "code": {
                "type": "string",
                "description": "Python code to run. Print concise results and save artifacts with relative filenames in the current working directory.",
            }
        },
        required=["code"],
    )


def file_reader_tool() -> dict[str, Any]:
    return function_tool(
        name="fileReader",
        description=(
            "Read and extract text from a local project file or uploaded file without modifying it. "
            "Supports PDF, DOCX, PPTX, XLSX, HTML, CSV, Markdown, source code, and other UTF-8 text. "
            "Use startPage/endPage for PDF pages or PowerPoint slides, and sheet for one Excel worksheet. "
            "Scanned image-only PDFs need OCR and may return no text."
        ),
        properties={
            "path": {
                "type": "string",
                "description": "Project-relative path (an attachment's path), or local /api/uploads URL.",
            },
            "startPage": {"type": "integer", "description": "Optional 1-based first PDF page or slide."},
            "endPage": {"type": "integer", "description": "Optional 1-based last PDF page or slide."},
            "sheet": {"type": "string", "description": "Optional XLSX worksheet name."},
            "maxChars": {"type": "integer", "description": "Optional bounded output size."},
        },
        required=["path"],
    )


def file_editor_tool(*, read_only: bool = False) -> dict[str, Any]:
    actions = ["list", "read"] if read_only else ["list", "read", "write", "replace", "insertAfter", "insertBefore", "append"]
    description = (
        "Read project files and list directories for understanding or planning. This mode is read-only."
        if read_only
        else "Edit project files using stable text anchors. Memory lives under data/memory and skills live under data/skills/<name>/SKILL.md. List and read before editing. Write-like actions may return approvalRequired instead of applying, depending on backend approval policy; then the change is not applied yet. Prefer replace with exact oldText, insertBefore/insertAfter with exact anchor, write for new files, and append for simple additions. Not editable: backend/runtime (the application's own data), .git, secrets and dependency folders. No delete, move, rename, shell, or protected-file operations are available."
    )
    return function_tool(
        name="fileEditor",
        description=description,
        properties={
            "action": {
                "type": "string",
                "enum": actions,
            },
            "path": {"type": "string", "description": "Project-relative file or directory path."},
            "content": {"type": "string", "description": "Content for write/append/insert operations."},
            "oldText": {"type": "string", "description": "Exact text to replace."},
            "newText": {"type": "string", "description": "Replacement text."},
            "anchor": {"type": "string", "description": "Exact unique anchor for insertBefore/insertAfter."},
            "pattern": {"type": "string", "description": "Glob pattern for list, default **/*."},
            "overwrite": {"type": "boolean", "description": "Allow write to replace an existing file."},
            "replaceAll": {"type": "boolean", "description": "Allow replace to update all oldText matches."},
            "startLine": {"type": "integer", "description": "First 1-based line for read."},
            "endLine": {"type": "integer", "description": "Last 1-based line for read."},
            "maxResults": {"type": "integer", "description": "Maximum listed files."},
        },
        required=["action"],
    )


def mcp_tool() -> dict[str, Any]:
    return function_tool(
        name="mcp",
        description="Use configured MCP servers only. Tools are loaded on demand: listServers shows the servers; listTools shows a short index of one server (name, required arguments marked *, one line each; add query words to narrow it); describeTool gives the full parameters of one tool. The index is remembered for this conversation, so list once, never before every call, and skip both when the server and tool are already known from earlier in the conversation. Never provide URLs, headers, commands, or connection details; pass only server, tool, and arguments. Uploaded attachments have path, url, and absoluteUrl: give remote MCP servers absoluteUrl and local ones path. For MCP file-byte inputs, do not inline large base64; use content_base64_from_file, body_base64_from_file, image_base64_from_file, or file_base64_from_file with an uploaded file path or /api/uploads URL so the backend injects exact bytes. For batches, pass arrays of file objects with these *_from_file fields when supported. If mcpResult lists image files or markdownImages, include useful images in the final answer with Markdown image syntax using the exact returned path.",
        properties={
            "action": {
                "type": "string",
                "enum": ["listServers", "listTools", "describeTool", "callTool"],
            },
            "server": {"type": "string", "description": "Configured MCP server name."},
            "tool": {"type": "string", "description": "MCP tool name for callTool and describeTool."},
            "query": {"type": "string", "description": "listTools: words to narrow the index, e.g. 'invoice export'."},
            "arguments": {"type": "object", "description": "Arguments object passed to the MCP tool."},
        },
        required=["action"],
    )


def change_set_tool() -> dict[str, Any]:
    call = {
        "server": {"type": "string", "description": "Configured MCP server; defaults to the top-level server."},
        "tool": {"type": "string"},
        "arguments": {"type": "object"},
    }
    check = {
        **call,
        "expect": {"type": "object", "description": "Dot path into the check's result -> value it must have after the change, e.g. {\"item.price\": 3000}. Also {\"$exists\": true} or {\"$contains\": x}."},
        "expectError": {"type": "string", "description": "Instead of expect, for deletions: text the check's error must contain after the change."},
    }
    step = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Name used in references; defaults to s1, s2, ..."},
            "do": {"type": "object", "properties": call, "description": "The write."},
            "check": {"type": "object", "properties": check, "description": "A read-only call that proves the write happened."},
            "undo": {"type": "object", "properties": call, "description": "The call that reverses the write."},
            "irreversible": {"type": "boolean", "description": "No undo exists (sending, purging). Only allowed as the last step."},
        },
        "required": ["do", "check"],
    }
    return function_tool(
        name="changeSet",
        description=(
            "Make MCP writes with verification and undo. Steps run in order; each check runs right after its do, and when a "
            "check fails the earlier steps are undone in reverse order. Put writes that depend on each other in one call. "
            "Look up the exact tool names and arguments first (mcp listTools) and read the current data. References are "
            "whole strings: \"$s1.result.item.id\" is what step s1's do returned, \"$s1.before.item.price\" is what its "
            "check returned before the change (use it in undo to restore old values). The expectation must be false before "
            "the change and true after it. An irreversible step needs the user's agreement first (approval tool). A step looks like "
            "{\"do\": {\"tool\": \"item_update\", \"arguments\": {\"id\": 3, \"price\": 3000}}, \"check\": {\"tool\": \"item_get\", "
            "\"arguments\": {\"id\": 3}, \"expect\": {\"item.price\": 3000}}, \"undo\": {\"tool\": \"item_update\", \"arguments\": "
            "{\"id\": 3, \"price\": \"$s1.before.item.price\"}}}."
        ),
        properties={
            "goal": {"type": "string", "description": "One line: what this change achieves."},
            "server": {"type": "string", "description": "Default MCP server for all calls."},
            "steps": {"type": "array", "items": step},
        },
        required=["steps"],
    )
