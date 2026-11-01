"""Everything a conversation produces lives in its folder and is deleted with it."""

import base64

from agent import layout, server, session_store, subagents
from fastapi.testclient import TestClient
from tools import executor, mcp
from tools.code import parameters as parameterSave
from tools.code import python as python_tool
from tools.settings import PythonSettings, make_tool_settings

PNG = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
    )
).decode()


def tool_settings(conversation_id="chat-1", owner=""):
    from dataclasses import replace

    return replace(make_tool_settings(python_mode="auto"), conversation_id=conversation_id, owner_conversation_id=owner or conversation_id)


def test_python_runs_and_workspace_go_to_the_conversation_folder():
    settings = tool_settings()
    with executor.tool_scope(settings):
        result = python_tool.run("open('out.txt','w').write('x')\nopen(WORKSPACE + '/keep.txt','w').write('y')",
                                 settings.python, workspace_key="chat-1")

    assert result["return_code"] == 0
    run_dirs = list(layout.subdir("chat-1", layout.RUNS).glob("run_*"))
    assert len(run_dirs) == 1 and (run_dirs[0] / "out.txt").read_text() == "x"
    assert (layout.subdir("chat-1", layout.WORKSPACE) / "keep.txt").read_text() == "y"


def test_a_sub_agent_has_its_own_workspace_and_parameters_inside_its_parents_folder():
    settings = tool_settings("chat-1-a1", owner="chat-1")
    with executor.tool_scope(settings):
        python_tool.run("open(WORKSPACE + '/note.txt','w').write('agent')", settings.python, workspace_key="chat-1-a1")

    assert (layout.subdir("chat-1", layout.WORKSPACE) / "agents" / "chat-1-a1" / "note.txt").read_text() == "agent"
    assert parameterSave.scope_root("chat-1-a1", "chat-1") == layout.subdir("chat-1", layout.PARAMETERS) / "agents" / "chat-1-a1"
    assert parameterSave.scope_root("chat-1") == layout.subdir("chat-1", layout.PARAMETERS)


def test_an_explicit_artifact_root_is_used_as_given(tmp_path):
    settings = PythonSettings(artifact_root=str(tmp_path / "mine"))
    with layout.owner_scope("chat-1"):
        python_tool.run("open('out.txt','w').write('x')", settings)

    assert list((tmp_path / "mine").glob("run_*/out.txt"))
    assert not layout.subdir("chat-1", layout.RUNS).exists()


def test_mcp_images_go_to_the_conversation_folder(monkeypatch):
    monkeypatch.setattr(mcp.paths, "project_root", lambda: layout.PROJECT_ROOT)
    response = {"result": {"content": [{"type": "image", "data": PNG, "mimeType": "image/png"}]}}
    with layout.owner_scope("chat-1"):
        files = mcp.extract_image_artifacts(response)

    assert files and files[0].startswith("backend/runtime/conversations/chat-1/mcp/run_")
    assert (layout.PROJECT_ROOT / files[0]).is_file()


def test_everything_goes_when_the_conversation_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", layout.PROJECT_ROOT)
    session_store.save_turn("chat-1", user_text="hi", turn_events=[], state={})
    settings = tool_settings()
    with executor.tool_scope(settings):
        python_tool.run("open('chart.png','wb').write(b'x')", settings.python, workspace_key="chat-1")
    subagents.MANAGER._write_json("chat-1", "a1.json", {"id": "a1"})
    memory = tmp_path / "memory" / "fact.md"
    memory.parent.mkdir()
    memory.write_text("kept", encoding="utf-8")
    assert layout.conversation_dir("chat-1").is_dir()

    assert TestClient(server.app).delete("/api/conversations/chat-1").status_code == 200

    assert not layout.conversation_dir("chat-1").exists()
    assert memory.read_text(encoding="utf-8") == "kept"


def test_a_python_artifact_of_a_conversation_can_be_served(monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", layout.PROJECT_ROOT)
    settings = tool_settings()
    with executor.tool_scope(settings):
        result = python_tool.run("open('chart.png','wb').write(b'img')", settings.python)

    response = TestClient(server.app).get("/api/artifact", params={"path": result["files"][0]})

    assert response.status_code == 200 and response.content == b"img"
