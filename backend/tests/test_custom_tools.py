from tools.code import custom as createTool
from tools.chat import plan as plan
from tools.code.custom import CreateToolRequest
from tools.chat.plan import PlanRequest


def test_custom_tool_save_read_and_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(createTool, "CUSTOM_TOOL_ROOT", tmp_path / "custom_tools")
    parameters = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
    }

    result = createTool.execute(
        CreateToolRequest(
            action="save",
            name="Double Value",
            description="Double an integer",
            parameters=parameters,
            code="def run(arguments):\n    return arguments['value'] * 2",
        )
    )
    saved = createTool.read_tool("double_value", include_code=True)
    schemas = createTool.openai_schemas()

    assert '"status": "saved"' in result
    assert saved["function_name"] == "custom__double_value"
    assert schemas[0]["function"]["name"] == "custom__double_value"
    assert schemas[0]["function"]["parameters"] == parameters


def test_custom_tool_delete_removes_tool(tmp_path, monkeypatch):
    monkeypatch.setattr(createTool, "CUSTOM_TOOL_ROOT", tmp_path / "custom_tools")
    parameters = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
    }
    createTool.execute(
        CreateToolRequest(
            action="save",
            name="temporary",
            description="A tool to delete",
            parameters=parameters,
            code="def run(arguments):\n    return arguments['value'] * 2",
        )
    )
    assert createTool.list_tools()

    deleted = createTool.execute(CreateToolRequest(action="delete", name="temporary"))

    assert '"status": "deleted"' in deleted
    assert createTool.list_tools() == []
    assert not (tmp_path / "custom_tools" / "temporary").exists()


def test_plan_tool_uses_session_payload_and_exports_only_explicitly(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "PLAN_ROOT", tmp_path / "plans")

    result = plan.execute(PlanRequest(action="finalize", name="Release Plan", content="# Release\n1. Test"))

    assert "# Release" in result
    assert '"status": "ready"' in result
    assert not (tmp_path / "plans").exists()

    saved = plan.save_copy("Release Plan", "# Release\n1. Test")

    assert saved["status"] == "saved"
    assert (tmp_path / "plans" / "release-plan.md").is_file()
