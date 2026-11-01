import json

from fastapi.testclient import TestClient

from agent import server


def test_data_file_endpoints_use_allowed_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    knowledge = tmp_path / "knowledge"
    memory = tmp_path / "memory"
    skills = tmp_path / "skills"
    for path in [knowledge, memory, skills]:
        path.mkdir()
    monkeypatch.setattr(
        server,
        "ALLOWED_DATA_ROOTS",
        {"knowledge": knowledge, "memory": memory, "skills": skills},
    )

    client = TestClient(server.app)
    response = client.put(
        "/api/data/file",
        json={"path": str(memory / "MEMORY.md"), "content": "remember compact prompts"},
    )
    assert response.status_code == 200

    list_response = client.get("/api/data/files", params={"kind": "memory"})
    assert list_response.status_code == 200
    assert list_response.json()["files"] == ["memory/MEMORY.md"]

    read_response = client.get("/api/data/file", params={"path": str(memory / "MEMORY.md")})
    assert read_response.json()["content"] == "remember compact prompts"


def test_skill_import_writes_skill_entrypoint(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    skills = tmp_path / "skills"
    skills.mkdir()
    monkeypatch.setattr(server, "ALLOWED_DATA_ROOTS", {"skills": skills})

    client = TestClient(server.app)
    response = client.post("/api/skills/import", json={"name": "demo", "content": "# Demo"})

    assert response.status_code == 200
    assert response.json()["path"] == "skills/demo/SKILL.md"
    assert (skills / "demo" / "SKILL.md").read_text(encoding="utf-8") == "# Demo"


def test_mcp_server_form_endpoint_updates_config(tmp_path, monkeypatch):
    config = tmp_path / "servers.json"
    monkeypatch.setattr(server, "MCP_CONFIG_PATH", config)

    client = TestClient(server.app)
    response = client.put(
        "/api/mcp/servers/rent",
        json={
            "name": "rent",
            "enabled": True,
            "transport": "streamable_http",
            "url": "[http://127.0.0.1:5050/mcp](http://127.0.0.1:5050/mcp)",
            "timeout": 5,
            "sse_read_timeout": 300,
        },
    )

    assert response.status_code == 200
    data = client.get("/api/mcp/servers").json()
    assert data["servers"]["rent"] == {
        "enabled": True,
        "transport": "streamable_http",
        "url": "http://127.0.0.1:5050/mcp",
        "timeout": 5,
        "sse_read_timeout": 300,
    }


def test_mcp_server_endpoint_can_use_path_name(tmp_path, monkeypatch):
    config = tmp_path / "servers.json"
    monkeypatch.setattr(server, "MCP_CONFIG_PATH", config)

    client = TestClient(server.app)
    response = client.put(
        "/api/mcp/servers/rent",
        json={
            "transport": "streamable_http",
            "url": "http://127.0.0.1:5050/mcp",
            "timeout": 5,
            "sse_read_timeout": 300,
        },
    )

    assert response.status_code == 200
    assert client.get("/api/mcp/servers").json()["servers"]["rent"]["url"] == "http://127.0.0.1:5050/mcp"


def test_mcp_test_endpoint_uses_form_config(monkeypatch):
    seen = {}

    def fake_test_server_config(config, settings):
        seen["config"] = config
        return {"action": "testConnection", "response": '{"result":{"tools":[]}}'}

    monkeypatch.setattr(server.mcp_tool, "test_server_config", fake_test_server_config)

    client = TestClient(server.app)
    response = client.post(
        "/api/mcp/test",
        json={
            "transport": "streamable_http",
            "url": "http://127.0.0.1:5050/mcp",
            "timeout": 5,
            "sse_read_timeout": 300,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert seen["config"]["url"] == "http://127.0.0.1:5050/mcp"


def test_artifact_endpoint_serves_python_run_files(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    artifact_root = tmp_path / "backend" / "runtime" / "python_runs"
    artifact_root.mkdir(parents=True)
    image = artifact_root / "chart.png"
    image.write_bytes(b"fake-png")
    monkeypatch.setattr(server, "ARTIFACT_ROOTS", [artifact_root])

    client = TestClient(server.app)
    response = client.get("/api/artifact", params={"path": "backend/runtime/python_runs/chart.png"})

    assert response.status_code == 200
    assert response.content == b"fake-png"


def test_instruction_endpoint_reads_and_writes(monkeypatch, tmp_path):
    instruction = tmp_path / "instruction.md"
    monkeypatch.setattr(server, "load_instruction", lambda: instruction.read_text(encoding="utf-8") if instruction.exists() else "")

    def fake_save_instruction(content):
        instruction.write_text(content + "\n", encoding="utf-8")

    monkeypatch.setattr(server, "save_instruction", fake_save_instruction)
    client = TestClient(server.app)

    response = client.put("/api/instruction", json={"content": "Use concise answers."})

    assert response.status_code == 200
    assert client.get("/api/instruction").json()["content"].strip() == "Use concise answers."


def test_conversation_endpoints_use_json_store(tmp_path, monkeypatch):
    conversation_id = server.session_store.create_conversation_id()
    server.session_store.save_turn(
        conversation_id,
        user_text="hello history",
        turn_events=[{"type": "assistant", "text": "hi"}],
        state={"messages": [{"role": "system", "content": "system"}]},
    )

    client = TestClient(server.app)
    listed = client.get("/api/conversations").json()["conversations"]
    compressed = client.post(f"/api/conversations/{conversation_id}/compress").json()

    assert listed[0]["id"] == conversation_id
    assert compressed["status"] == "compressed"
    assert compressed["state"]["conversation_summary"]


def test_conversation_can_be_renamed_and_deleted(tmp_path, monkeypatch):
    conversation_id = server.session_store.create_conversation_id()
    server.session_store.save_turn(conversation_id, user_text="hello", turn_events=[], state={})
    conversation_path = tmp_path / f"{conversation_id}.json"
    client = TestClient(server.app)

    renamed = client.patch(f"/api/conversations/{conversation_id}", json={"title": "New title"})
    deleted = client.delete(f"/api/conversations/{conversation_id}")

    assert renamed.status_code == 200
    assert renamed.json()["title"] == "New title"
    assert deleted.status_code == 200
    assert not conversation_path.exists()
    assert server.session_store.list_conversations() == []


def test_conversation_can_branch_from_an_event(tmp_path, monkeypatch):
    conversation_id = "source-chat"
    server.session_store.write_conversation(
        {
            "id": conversation_id,
            "title": "Source",
            "events": [
                {"type": "user", "text": "first"},
                {"type": "assistant", "text": "answer"},
                {"type": "user", "text": "later"},
            ],
            "state": {"messages": [{"role": "system", "content": "rules"}]},
        }
    )
    client = TestClient(server.app)

    response = client.post(f"/api/conversations/{conversation_id}/branch", json={"event_index": 1})

    assert response.status_code == 200
    data = response.json()
    assert data["parent_id"] == conversation_id
    assert [item["text"] for item in data["events"]] == ["first", "answer"]


def test_conversation_plan_requires_explicit_approval_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(server.plan_tool, "PLAN_ROOT", tmp_path / "plans")
    conversation_id = "plan-chat"
    server.session_store.write_conversation(
        {
            "id": conversation_id,
            "title": "Plan",
            "events": [],
            "state": {"plan": {"name": "demo", "content": "# Demo", "status": "ready"}},
        }
    )
    client = TestClient(server.app)

    approved = client.post(f"/api/conversations/{conversation_id}/plan/decision", json={"decision": "approved"})
    exported = client.post(f"/api/conversations/{conversation_id}/plan/save-copy")

    assert approved.status_code == 200
    assert approved.json()["state"]["plan"]["status"] == "approved"
    assert exported.status_code == 200
    assert (tmp_path / "plans" / "demo.md").read_text(encoding="utf-8") == "# Demo\n"


def test_pause_and_resume_endpoints_track_run_state():
    client = TestClient(server.app)

    assert client.post("/api/chat/pause", json={"run_id": "run-1"}).status_code == 200
    assert server.is_paused_run("run-1") is True
    assert client.post("/api/chat/resume", json={"run_id": "run-1"}).status_code == 200
    assert server.is_paused_run("run-1") is False


def test_config_endpoint_reads_and_writes(tmp_path, monkeypatch):
    config_path = tmp_path / "api_configs.json"
    config_path.write_text('{"default_provider":"demo","default_model":"m","providers":{"demo":{"base_url":"http://x","models":["m"]}}}', encoding="utf-8")
    monkeypatch.setattr(server, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(server, "CONFIG_PATH", config_path, raising=False)
    monkeypatch.setattr("agent.config.CONFIG_PATH", config_path)
    client = TestClient(server.app)

    response = client.put(
        "/api/config",
        json={"config": {"default_provider": "demo", "default_model": "m2", "providers": {"demo": {"base_url": "http://x", "models": ["m2"]}}}},
    )

    assert response.status_code == 200
    assert client.get("/api/config").json()["config"]["default_model"] == "m2"


def test_settings_endpoint_persists_json_config(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    local_settings_path = tmp_path / "settings.local.json"
    monkeypatch.setattr("agent.app_settings.SETTINGS_PATH", settings_path)
    client = TestClient(server.app)

    response = client.patch(
        "/api/settings",
        json={
            "patch": {
                "ui": {"theme": "dark", "language": "en"},
                "chat": {"max_tool_rounds": -1},
                "rag_ingestion": {
                    "split_mode": "llm",
                    "model": "deepseek:deepseek-chat",
                    "contextual": "llm",
                    "embedding_model": "openai:text-embedding-3-small",
                },
                "rag_search": {"rerank": "llm", "default_method": "bm25"},
            }
        },
    )

    assert response.status_code == 200
    data = client.get("/api/settings").json()
    assert data["path"] == "data/settings.local.json"
    assert data["settings"]["ui"] == {"theme": "dark", "language": "en"}
    assert data["settings"]["chat"]["max_tool_rounds"] == -1
    assert data["settings"]["rag_ingestion"] == {
        "split_mode": "llm",
        "model": "deepseek:deepseek-chat",
        "contextual": "llm",
        "context_model": "",
        "embedding_model": "openai:text-embedding-3-small",
    }
    assert data["settings"]["rag_search"] == {"rerank": "llm", "rerank_model": "", "default_method": "bm25", "require_citations": True}
    assert local_settings_path.exists()


def test_rag_reindex_endpoint_reports_vector_status():
    client = TestClient(server.app)
    response = client.post("/api/rag/reindex")

    assert response.status_code == 200
    assert response.json()["index"] == "hybrid"


def test_rag_reindex_endpoint_passes_llm_chunking_options(monkeypatch):
    seen = {}

    def fake_index_status(settings, options=None, **kwargs):
        seen.update(kwargs)
        seen["options"] = options
        return {"status": "ready", "index": "hybrid", "chunk_count": 3}

    monkeypatch.setattr(server.rag, "index_status", fake_index_status)
    client = TestClient(server.app)

    response = client.post(
        "/api/rag/reindex",
        json={"split_mode": "llm", "chunk_model": "deepseek:deepseek-chat", "force": True},
    )

    assert response.status_code == 200
    assert seen["force"] is True
    assert (seen["options"].split_mode, seen["options"].chunk_model) == ("llm", "deepseek:deepseek-chat")
    assert seen["options"].contextual == "off"  # everything else comes from the saved RAG settings


def test_rag_ingest_endpoint_routes_upload_to_markdown_pipeline(monkeypatch):
    seen = {}

    def fake_ingest(request, settings, options=None):
        seen["request"] = request
        seen["options"] = options
        return {"status": "saved", "path": "backend/runtime/user_data/knowledge/report.md"}

    monkeypatch.setattr(server.rag, "ingest_uploaded_file", fake_ingest)
    client = TestClient(server.app)

    response = client.post(
        "/api/rag/ingest",
        json={
            "path": "backend/runtime/uploads/abc/report.docx",
            "name": "report.md",
            "split_mode": "llm",
            "chunk_model": "deepseek:deepseek-chat",
        },
    )

    assert response.status_code == 200
    assert seen["request"].action == "ingest"
    assert seen["request"].split_mode == "llm"
    assert seen["request"].chunk_model == "deepseek:deepseek-chat"
    assert seen["options"].split_mode == "llm"


def test_delete_user_data_file_refreshes_rag(tmp_path, monkeypatch):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    note = knowledge / "note.md"
    note.write_text("delete me", encoding="utf-8")
    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(server, "ALLOWED_DATA_ROOTS", {"knowledge": knowledge})
    monkeypatch.setattr(
        server,
        "refresh_rag",
        lambda split_mode=None, chunk_model="": {
            "chunk_count": 0,
            "documents_removed": 1,
            "llm_calls": 0,
        },
    )
    client = TestClient(server.app)

    response = client.delete(
        "/api/data/file",
        params={"path": str(note), "split_mode": "llm", "chunk_model": "chunker"},
    )

    assert response.status_code == 200
    assert response.json()["rag"]["documents_removed"] == 1
    assert not note.exists()


def test_upload_endpoint_stores_runtime_file(tmp_path, monkeypatch):
    client = TestClient(server.app)

    response = client.post("/api/uploads", params={"filename": "note.txt"}, content=b"hello")

    assert response.status_code == 200
    data = response.json()
    path = data["path"]
    assert path.startswith("backend/runtime/uploads/")
    assert path.endswith("/note.txt")
    assert data["url"].startswith(f"/api/uploads/{data['id']}/")
    assert data["absolute_url"].endswith(data["url"])
    assert data["size"] == 5
    assert (server.layout.PROJECT_ROOT / path).read_bytes() == b"hello"

    download = client.get(data["url"])

    assert download.status_code == 200
    assert download.content == b"hello"
    assert client.get(f"/api/uploads/{data['id']}/other.txt").status_code == 404
    assert client.get("/api/uploads/not-an-id/note.txt").status_code == 400


def test_an_upload_belongs_to_its_conversation_and_goes_with_it(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", server.layout.PROJECT_ROOT)
    client = TestClient(server.app)
    server.session_store.save_turn("chat-files", user_text="hi", turn_events=[], state={})
    memory = tmp_path / "memory.md"
    memory.write_text("long-term", encoding="utf-8")

    response = client.post("/api/uploads", params={"filename": "report.txt", "conversation_id": "chat-files"}, content=b"data")
    loose = client.post("/api/uploads", params={"filename": "loose.txt"}, content=b"loose")

    data = response.json()
    assert data["path"].startswith("backend/runtime/conversations/chat-files/uploads/")
    assert client.get(data["url"]).content == b"data"
    assert client.get("/api/artifact", params={"path": data["path"]}).content == b"data"
    assert loose.json()["path"].startswith("backend/runtime/uploads/")

    assert client.delete("/api/conversations/chat-files").status_code == 200

    assert client.get(data["url"]).status_code == 404
    assert not (server.layout.PROJECT_ROOT / data["path"]).exists()
    assert client.get(loose.json()["url"]).content == b"loose"  # an upload of no conversation stays
    assert memory.read_text(encoding="utf-8") == "long-term"


def test_upload_rejects_an_unsafe_conversation_id():
    client = TestClient(server.app)

    response = client.post("/api/uploads", params={"filename": "a.txt", "conversation_id": "../x"}, content=b"x")

    assert response.status_code == 400


def test_upload_absolute_url_uses_forwarded_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECT_ROOT", tmp_path)
    client = TestClient(server.app)

    response = client.post(
        "/api/uploads",
        params={"filename": "photo.png"},
        content=b"image",
        headers={
            "content-type": "image/png",
            "x-forwarded-proto": "https",
            "x-forwarded-host": "agent.example.com",
            "x-forwarded-prefix": "/app",
        },
    )

    assert response.status_code == 200
    assert response.json()["absolute_url"].startswith("https://agent.example.com/app/api/uploads/")


def test_chat_stream_accepts_attachment_without_message(tmp_path, monkeypatch):

    def fake_stream_turn(state, message):
        assert message == ""
        assert state["attachments"][0]["url"] == "/api/uploads/upload-id/photo.png"
        assert state["attachments"][0]["absolute_url"] == "https://agent.example.com/api/uploads/upload-id/photo.png"
        yield {"type": "assistant", "text": "saw attachment", "state": state}

    monkeypatch.setattr(server, "stream_turn", fake_stream_turn)
    client = TestClient(server.app)

    response = client.post(
        "/api/chat/stream",
        json={
            "message": "",
            "attachments": [
                {
                    "path": "backend/runtime/uploads/upload-id/photo.png",
                    "filename": "photo.png",
                    "content_type": "image/png",
                    "url": "/api/uploads/upload-id/photo.png",
                    "absolute_url": "https://agent.example.com/api/uploads/upload-id/photo.png",
                    "size": 12,
                }
            ],
        },
    )

    assert response.status_code == 200
    assert "saw attachment" in response.text


def test_chat_stream_marks_backend_failure_as_terminal(tmp_path, monkeypatch):

    def failing_stream_turn(state, message):
        raise ValueError("Missing API key")
        yield  # pragma: no cover

    monkeypatch.setattr(server, "stream_turn", failing_stream_turn)
    client = TestClient(server.app)

    response = client.post("/api/chat/stream", json={"message": "hello"})
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]

    assert response.status_code == 200
    assert events[-1]["type"] == "error"
    assert events[-1]["terminal"] is True
    assert "Missing API key" in events[-1]["text"]


def test_chat_stream_saves_display_message_for_question_response(tmp_path, monkeypatch):
    saved = {}

    def fake_stream_turn(state, message):
        assert message.startswith("questionResponse:")
        yield {"type": "assistant", "text": "continuing", "state": state}

    def fake_save_turn(conversation_id, *, user_text, turn_events, state, attachments=None):
        saved["user_text"] = user_text
        return {}

    monkeypatch.setattr(server, "stream_turn", fake_stream_turn)
    monkeypatch.setattr(server.session_store, "save_turn", fake_save_turn)
    client = TestClient(server.app)

    response = client.post(
        "/api/chat/stream",
        json={
            "message": 'questionResponse:\n{"status":"answered","selected":["Development"]}',
            "display_message": "Development",
        },
    )

    assert response.status_code == 200
    assert saved["user_text"] == "Development"


def test_chat_stream_preserves_first_turn_tool_announcement(tmp_path, monkeypatch):
    from agent import graph

    prompts = []

    def fake_stream_turn(state, message):
        state["message"] = message
        state.update(graph.first_state(state))
        state.update(graph.conversation_begin(state))
        prompts.append(state["messages"][-1]["content"])
        yield {"type": "assistant", "text": "hello", "state": state}

    monkeypatch.setattr(server, "stream_turn", fake_stream_turn)
    client = TestClient(server.app)
    first = client.post("/api/chat/stream", json={"message": "first"})
    events = [json.loads(line[6:]) for line in first.text.splitlines() if line.startswith("data: ")]
    state = next(event["state"] for event in events if event["type"] == "assistant")
    second = client.post("/api/chat/stream", json={"message": "second", "state": state})

    assert second.status_code == 200
    assert "available:" in prompts[0]
    assert "available:" not in prompts[1]


def test_automation_endpoints_manage_saved_automations():
    client = TestClient(server.app)

    created = client.post(
        "/api/automations",
        json={
            "title": "Check report",
            "action": "reminder",
            "enabled": True,
            "prompt": "check the report",
            "schedule": {"kind": "once", "nextRunAt": "2026-09-03T20:00:00-07:00"},
        },
    )

    assert created.status_code == 200
    item = created.json()["item"]
    assert item["title"] == "Check report"
    assert item["schedule_kind"] == "once"
    assert item["next_run_at"] == "2026-09-03T20:00:00-07:00"

    listed = client.get("/api/automations").json()["items"]
    assert listed[0]["id"] == item["id"]
    assert client.get("/api/automation-runs").json()["items"] == []

    updated = client.put(
        f"/api/automations/{item['id']}",
        json={"title": "Updated", "action": "llm", "enabled": False, "prompt": "next model step"},
    )
    assert updated.status_code == 200

    read_back = client.get(f"/api/automations/{item['id']}").json()["content"]
    assert read_back["title"] == "Updated"
    assert read_back["action"] == "llm"
    assert read_back["enabled"] is False

    deleted = client.delete(f"/api/automations/{item['id']}")
    assert deleted.status_code == 200
    assert client.get("/api/automations").json()["items"] == []
