from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from agent import app_settings
from agent.graph import first_state
from tools import security
from tools.app import automation, settings_tool
from tools.executor import execute_tool
from tools.mcp import changeset
from tools.mcp.guard import is_read_only
from tools.mcp.tool import McpRequest, call_tool
from tools.request import ToolRequest
from tools.request.dispatch import build_openai_tools, parse_one_tool_call
from tools.settings import McpSettings, make_tool_settings

SERVER = Path(__file__).with_name("fake_change_server.py")


@pytest.fixture(autouse=True)
def full_access(monkeypatch):
    monkeypatch.setattr(security, "current_level", lambda: "L3")  # stdio servers are code; L2 needs Linux and root


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "items.json"
    path.write_text(json.dumps({"next": 2, "items": {"1": {"id": 1, "price": 100}}}), encoding="utf-8")
    return path


@pytest.fixture
def settings(tmp_path, store):
    config = tmp_path / "servers.json"
    server = {"transport": "stdio", "command": sys.executable, "args": [str(SERVER), str(store)]}
    config.write_text(json.dumps({"servers": {"shop": server}}), encoding="utf-8")
    return McpSettings(config_path=str(config), guard_writes=True)


def items(store):
    return json.loads(store.read_text(encoding="utf-8"))["items"]


def set_price(step_id, price, **fault):
    return {
        "id": step_id,
        "do": {"tool": "update_item", "arguments": {"id": 1, "price": price, **fault}},
        "check": {"tool": "get_item", "arguments": {"id": 1}, "expect": {"item.price": price}},
        "undo": {"tool": "update_item", "arguments": {"id": 1, "price": f"${step_id}.before.item.price"}},
    }


def create(step_id="c", **fault):
    return {
        "id": step_id,
        "do": {"tool": "create_item", "arguments": {"price": 7, **fault}},
        "check": {"tool": "get_item", "arguments": {"id": f"${step_id}.result.id"}, "expect": {"item.price": 7}},
        "undo": {"tool": "delete_item", "arguments": {"id": f"${step_id}.result.id"}},
    }


def run(settings, *steps):
    request = changeset.parse_change_set({"server": "shop", "goal": "test", "steps": list(steps)})
    report = changeset.execute(request, settings)
    return report["status"], {step["id"]: step for step in report["steps"]}


@pytest.mark.parametrize("tool", ["get_item", "lease_list_trash", "db_schema", "sql_query", "invoice_render_status", "listTools"])
def test_names_that_read(tool):
    assert is_read_only("any", tool, McpSettings())


@pytest.mark.parametrize("tool", ["update_item", "sql_execute", "api_request", "get_or_create_tag", "send_mail", "mystery"])
def test_anything_else_is_a_write(tool):
    assert not is_read_only("any", tool, McpSettings())


def test_the_two_lists_overrule_the_name():
    settings = McpSettings(read_only_tools=("shop.api_request", "shop.peek*"), write_tools=("sql_query",))
    assert is_read_only("shop", "api_request", settings)
    assert is_read_only("shop", "peek_all", settings)
    assert not is_read_only("other", "api_request", settings)
    assert not is_read_only("shop", "sql_query", settings)


def test_direct_writes_are_refused_and_reads_pass(settings, store):
    with pytest.raises(ValueError, match="changeSet"):
        call_tool("shop", "update_item", {"id": 1, "price": 5}, settings)
    assert items(store)["1"]["price"] == 100
    assert call_tool("shop", "get_item", {"id": 1}, settings)["tool"] == "get_item"
    call_tool("shop", "update_item", {"id": 1, "price": 5}, replace(settings, guard_writes=False))
    assert items(store)["1"]["price"] == 5


def test_every_route_to_a_write_is_guarded(settings, store):
    tool_settings = replace(make_tool_settings(automation_mode="auto"), mcp=settings)
    request = McpRequest("callTool", "shop", "update_item", {"id": 1, "price": 5})
    direct = execute_tool(ToolRequest(id="1", name="mcp", mcp_request=request), tool_settings)
    assert direct.startswith("toolError:") and "changeSet" in direct
    scheduled = automation.AutomationRequest(action="mcp", mcp_server="shop", mcp_tool="update_item", mcp_arguments={"id": 1, "price": 5})
    with pytest.raises(ValueError, match="changeSet"):
        automation.execute(scheduled, tool_settings)
    assert items(store)["1"]["price"] == 100


def test_committed_with_references(settings, store):
    status, steps = run(settings, set_price("p", 150), create())
    assert status == "committed", steps
    assert items(store)["1"]["price"] == 150 and items(store)["2"]["price"] == 7
    assert steps["p"]["before"]["item"]["price"] == 100


@pytest.mark.parametrize("fault", ["refuse", "soft_refuse", "silent"])
def test_a_failed_step_undoes_the_earlier_ones_in_reverse(settings, store, fault):
    status, steps = run(settings, set_price("p", 150), create(), set_price("q", 200, fault=fault))
    assert status == "rolled_back", steps
    assert items(store) == {"1": {"id": 1, "price": 100}}
    assert [steps[key]["state"] for key in ("p", "c", "q")] == ["undone", "undone", "unchanged"]


@pytest.mark.parametrize("fault", ["partial", "crash"])
def test_the_state_decides_when_do_reports_a_problem(settings, store, fault):
    """The write went through although the answer was an error or never came."""

    status, steps = run(settings, set_price("p", 150, fault=fault))
    assert status == "committed", steps
    assert "note" in steps["p"]


def test_a_partly_done_step_is_undone_too(settings, store):
    step = set_price("p", 150, fault="partial")
    step["check"]["expect"]["item.note"] = "done"  # the second half never happened
    status, steps = run(settings, step)
    assert status == "rolled_back" and steps["p"]["state"] == "undone", steps
    assert items(store)["1"]["price"] == 100


def test_a_create_with_no_answer_needs_attention(settings, store):
    status, steps = run(settings, set_price("p", 150), create(fault="crash"))
    assert status == "needs_attention", steps
    assert steps["c"]["state"] == "unknown" and steps["p"]["state"] == "still_applied"
    assert steps["p"]["undo"]["arguments"]["price"] == 100  # can be done by hand


def test_a_failing_undo_stops_and_says_what_is_left(settings, store):
    second = create()
    second["undo"]["arguments"]["fault"] = "refuse"
    status, steps = run(settings, set_price("p", 150), second, set_price("q", 200, fault="refuse"))
    assert status == "needs_attention", steps
    assert [steps[key]["state"] for key in ("p", "c")] == ["still_applied", "still_applied"]
    assert items(store)["1"]["price"] == 150 and "2" in items(store)
    assert steps["c"]["undo"]["arguments"]["id"] == 2


def test_an_undo_that_restores_the_wrong_value_is_not_counted(settings, store):
    step = set_price("p", 150)
    step["undo"]["arguments"]["price"] = 999
    status, steps = run(settings, step, set_price("q", 200, fault="refuse"))
    assert status == "needs_attention" and steps["p"]["state"] == "still_applied", steps


def test_someone_elses_later_change_is_not_overwritten(settings, store):
    status, steps = run(settings, set_price("p", 150), create(fault="meddle"))
    assert status == "needs_attention", steps
    assert steps["p"]["state"] == "unknown" and "someone else" in steps["p"]["note"]
    assert items(store)["1"]["price"] == 777


def test_an_undo_that_cannot_be_built_is_never_reported_as_done(settings, store):
    step = create()
    step["check"]["arguments"]["id"] = "$c.result.wrong"
    step["undo"]["arguments"]["id"] = "$c.result.wrong"
    status, steps = run(settings, step)
    assert status == "needs_attention", steps
    assert steps["c"]["state"] != "undone" and "2" in items(store)


def test_a_created_record_that_fails_its_check_is_removed(settings, store):
    step = create()
    step["check"]["expect"]["item.note"] = "never"
    status, steps = run(settings, step)
    assert status == "rolled_back" and "2" not in items(store), steps


def test_a_check_that_keeps_failing_to_read_does_not_hide_a_write(settings, store):
    step = set_price("p", 150)
    step["check"]["arguments"]["id"] = 42  # reads nothing, before and after
    step["undo"]["arguments"]["price"] = 100
    status, _ = run(settings, step)
    assert items(store)["1"]["price"] == 100  # the undo was still sent


def test_a_check_that_already_passes_is_refused(settings, store):
    status, steps = run(settings, set_price("p", 150), set_price("q", 150))
    assert status == "rolled_back", steps
    assert "already passes" in steps["q"]["note"] and items(store)["1"]["price"] == 100


def test_deletion_is_checked_by_the_error_and_undone_by_recreating(settings, store):
    delete = {
        "id": "d",
        "do": {"tool": "delete_item", "arguments": {"id": 1}},
        "check": {"tool": "get_item", "arguments": {"id": 1}, "expectError": "not found"},
        "undo": {"tool": "create_item", "arguments": {"price": "$d.before.item.price"}},
    }
    status, _ = run(settings, delete)
    assert status == "committed" and "1" not in items(store)


def test_an_irreversible_last_step_that_is_refused_rolls_back(settings, store):
    last = set_price("z", 500, fault="refuse")
    del last["undo"]
    last["irreversible"] = True
    status, _ = run(settings, create(), last)
    assert status == "rolled_back" and "2" not in items(store)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda step: step.pop("undo"), "needs an undo"),
        (lambda step: step.pop("check"), "needs a check"),
        (lambda step: step["check"].pop("expect"), "exactly one of"),
        (lambda step: step.update(irreversible=True), "cannot have an undo"),
        (lambda step: step["do"].update(arguments={"id": "$p.result.id"}), "its own"),
        (lambda step: step["do"].update(arguments={"id": "$nope.result.id"}), "not an earlier step"),
        (lambda step: step["do"].update(arguments={"path": "/x/$p.before.id"}), "whole string"),
    ],
)
def test_a_plan_that_could_not_be_checked_or_undone_is_rejected(change, message):
    step = set_price("p", 1)
    change(step)
    with pytest.raises(ValueError, match=message):
        changeset.parse_change_set({"server": "shop", "steps": [step]})


def test_a_write_cannot_serve_as_a_check(settings, store):
    step = set_price("p", 150)
    step["check"]["tool"] = "update_item"
    with pytest.raises(ValueError, match="read-only"):
        run(settings, step)
    assert items(store)["1"]["price"] == 100


def test_through_the_tool_call_and_executor(settings, store):
    tool_settings = replace(make_tool_settings(), mcp=settings)
    arguments = {"server": "shop", "steps": [set_price("p", 150), set_price("q", 200, fault="refuse")]}
    call = {"id": "1", "function": {"name": "changeSet", "arguments": json.dumps(arguments)}}
    result = execute_tool(parse_one_tool_call(call, tool_settings), tool_settings)
    assert result.startswith("toolError: changeSet rolled_back.")
    assert items(store)["1"]["price"] == 100


def names(tool_settings):
    return {tool["function"]["name"] for tool in build_openai_tools(tool_settings)}


def test_the_tool_is_offered_only_when_switched_on_and_writing_is_possible(settings):
    on = replace(make_tool_settings(), mcp=settings)
    assert "changeSet" in names(on)
    assert "changeSet" not in names(replace(on, mcp=replace(settings, guard_writes=False)))
    assert "changeSet" not in names(replace(on, conversation_mode="ask"))
    assert "changeSet" not in names(replace(on, security_level="L1"))


def test_the_switch_is_read_from_the_app_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    state = {"mcp_mode": "auto", "change_set": {"enabled": False}}  # the client cannot switch it off
    assert first_state(state)["settings"].mcp.guard_writes
    app_settings.patch_app_settings({"change_set": {"enabled": False, "read_only_tools": ["shop.peek"]}})
    mcp = first_state(state)["settings"].mcp
    assert not mcp.guard_writes and mcp.read_only_tools == ("shop.peek",)


def test_the_settings_tool_cannot_switch_it_off(tmp_path, monkeypatch):
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    with pytest.raises(ValueError, match="only the user"):
        settings_tool.execute(settings_tool.SettingsRequest("update", patch={"change_set": {"enabled": False}}))
    settings_tool.execute(settings_tool.SettingsRequest("replace", settings={"change_set": {"enabled": False}}))
    assert app_settings.load_app_settings()["change_set"]["enabled"] is True


def test_a_refused_undo_is_not_hidden_by_a_check_that_reads_nothing(settings, store):
    step = create()
    step["check"] = {"tool": "get_item", "arguments": {"id": 42}, "expect": {"item.id": "$c.result.id"}}
    step["undo"]["arguments"]["fault"] = "refuse"
    status, steps = run(settings, step)
    assert status == "needs_attention" and steps["c"]["state"] != "undone", steps
    assert "2" in items(store)
