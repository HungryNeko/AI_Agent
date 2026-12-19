"""Problems seen in real use, each fixed once and kept fixed."""

import subprocess
import sys

import pytest

from agent import layout
from tools.chat import todo
from tools.code import procs
from tools.mcp import config
from tools.request.parse import parse_mcp_request
from tools.settings import McpSettings


def test_a_timeout_names_the_real_limit_not_the_polling_step():
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        procs.run_tracked([sys.executable, "-c", "import time; time.sleep(5)"], timeout=1.0, grace=lambda: 0.0)

    assert raised.value.timeout == 1.0  # it used to say 0.2 seconds


def test_an_mcp_server_name_is_matched_ignoring_case(monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda settings: {"Rent": {"transport": "streamable_http", "url": "http://x/mcp"}})

    assert config.require_server("RENT", McpSettings(mode="auto"))["url"] == "http://x/mcp"
    with pytest.raises(ValueError, match="Configured: Rent"):
        config.require_server("Other", McpSettings(mode="auto"))


def test_a_missing_mcp_action_lists_the_choices():
    with pytest.raises(ValueError, match="listServers, listTools.*describeTool.*callTool"):
        parse_mcp_request({"arguments": {}})


def test_checklist_statuses_are_understood_in_other_words():
    request = todo.parse({"items": [{"title": "a", "status": "completed"}, {"title": "b", "status": "In_Progress"}, {"title": "c", "status": "todo"}]})

    assert [item.status for item in request.items] == ["done", "running", "pending"]
    with pytest.raises(ValueError, match="pending, running, done"):
        todo.parse({"items": [{"title": "a", "status": "banana"}]})


def test_invalid_json_arguments_show_what_was_received():
    from tools.request import parse_one_tool_call
    from tools.settings import make_tool_settings

    call = {"id": "x", "function": {"name": "curl", "arguments": '{"url": "https://example.com", '}}

    with pytest.raises(ValueError, match="Start of what was received.*example.com"):
        parse_one_tool_call(call, make_tool_settings(curl_mode="auto"))


def test_a_search_that_finds_nothing_is_an_empty_list_not_an_error(monkeypatch):
    from tools.settings import WebSearchSettings
    from tools.web import search

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, *args, **kwargs):
            raise RuntimeError("No results found.")

    monkeypatch.setattr(search, "import_ddgs", lambda: Client)

    assert search.duckduckgo_search("zzzz", WebSearchSettings()) == []


def test_the_sub_agent_limit_message_makes_sense_with_nothing_running():
    from agent import subagents

    manager = subagents.SubagentManager()
    tasks = tuple(subagents.SubagentTask(name=f"t{number}", prompt="x") for number in range(subagents.MAX_PER_CONVERSATION + 1))

    with pytest.raises(ValueError, match=r"requested but at most \d+ may run.*0 are running now: start at most \d+"):
        manager.spawn("chat-1", tasks, type("Settings", (), {"run_id": ""})(), watch=False)


def test_the_file_reader_and_mcp_files_may_use_what_a_conversation_made():
    from tools.files import reader

    generated = layout.subdir("chat-1", layout.RUNS, create=True) / "run_20260101_000000_000001"
    generated.mkdir()
    (generated / "chart.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    relative = layout.relative_to_project(generated / "chart.csv")

    reader.ensure_not_protected(layout.PROJECT_ROOT / relative, layout.PROJECT_ROOT)  # the output of python: readable
    with pytest.raises(ValueError, match="only the files of conversations"):
        reader.ensure_not_protected(layout.PROJECT_ROOT / "backend/runtime/app.db", layout.PROJECT_ROOT)
    with pytest.raises(ValueError, match="only the files of conversations"):
        reader.ensure_not_protected(layout.PROJECT_ROOT / "backend/runtime/conversations/chat-1/parameters/index.json", layout.PROJECT_ROOT)
