"""The move from JSON files and shared folders to the database and per-conversation folders."""

import json

import pytest

from agent import db, layout, session_store
from agent.db import automations as automation_store
from agent.migrate import migrate, needs_migration
from agent.migrate.startup import run_at_startup

UPLOAD = "a" * 32
LOOSE_UPLOAD = "b" * 32
RUN = "run_20260101_120000_000001"
MCP_RUN = "run_20260101_120000_000002"
OTHER_RUN = "run_20260101_120000_000003"


def write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def conversation(conversation_id, *, text, attachments=None, title="Chat"):
    user = {"type": "user", "text": text, "ts": "2026-01-01T00:00:00Z"}
    if attachments:
        user["attachments"] = attachments
    return {
        "id": conversation_id,
        "title": title,
        "title_auto": False,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "summary": "",
        "events": [user, {"type": "assistant", "text": "ok", "ts": "2026-01-01T00:00:01Z"}],
        "state": {"messages": [{"role": "user", "content": text}], "rev": 4},
        "parameters": [],
    }


@pytest.fixture
def old_runtime():
    """A runtime folder as the previous version left it."""

    runtime = layout.RUNTIME_ROOT
    upload_path = f"backend/runtime/uploads/{UPLOAD}/report.txt"
    attachment = {"path": upload_path, "url": f"/api/uploads/{UPLOAD}/report.txt", "filename": "report.txt"}
    first = conversation(
        "chat-1",
        text=f"read @file:{upload_path} and plot; workspace at /srv/app/backend/runtime/python_runs/_workspaces/chat-1",
        attachments=[attachment],
    )
    first["events"][1]["text"] = f"chart: backend/runtime/python_runs/{RUN}/chart.png, image: backend/runtime/mcp_artifacts/{MCP_RUN}/image_01.png"
    # a branch of chat-1: the same history, so it refers to the same files
    branch = conversation("chat-2", text="read the file again", attachments=[attachment], title="Branch")
    branch["events"].insert(0, first["events"][0])
    write(runtime / "conversations" / "chat-1.json", json.dumps(first))
    write(runtime / "conversations" / "chat-2.json", json.dumps(branch))
    write(runtime / "conversations" / "broken.json", "{not json")
    write(runtime / "uploads" / UPLOAD / "report.txt", "report")
    write(runtime / "uploads" / LOOSE_UPLOAD / "staged.txt", "staged")
    write(runtime / "python_runs" / RUN / "chart.png", "png")
    write(runtime / "python_runs" / OTHER_RUN / "unused.txt", "nobody refers to me")
    write(runtime / "mcp_artifacts" / MCP_RUN / "image_01.png", "img")
    write(runtime / "parameters" / "chat-1" / "index.json", '{"revision": 1, "values": {}}')
    write(runtime / "parameters" / "chat-1-a1" / "index.json", '{"revision": 1, "values": {}}')
    write(runtime / "subagents" / "chat-1" / "a1.json", '{"id": "a1"}')
    write(runtime / "python_runs" / "_workspaces" / "chat-1" / "state.txt", "state")
    write(runtime / "python_runs" / "_workspaces" / "chat-1-a1" / "note.txt", "note")
    write(runtime / "python_runs" / "_workspaces" / "someone-else" / "n.txt", "n")
    write(
        runtime / "automations" / "daily.json",
        json.dumps({"title": "Daily", "action": "reminder", "enabled": True, "schedule": {"kind": "once", "nextRunAt": "2026-09-03T10:00:00Z"}}),
    )
    write(
        runtime / "automation_runs" / "runs-20260102.jsonl",
        json.dumps({"run_id": "r1", "automation_id": "daily.json", "started_at": "2026-01-02T00:00:00Z", "status": "ok"})
        + "\nnot a record\n"
        + json.dumps({"run_id": "r2", "automation_id": "daily.json", "started_at": "2026-01-03T00:00:00Z", "status": "error"})
        + "\n",
    )
    return runtime


def test_a_fresh_runtime_needs_nothing(tmp_path):
    assert not needs_migration(tmp_path)
    assert not needs_migration(layout.RUNTIME_ROOT)


def test_a_dry_run_reports_and_changes_nothing(old_runtime):
    before = sorted(str(path) for path in old_runtime.rglob("*"))

    assert needs_migration(old_runtime)
    report = migrate(old_runtime, dry_run=True)

    assert sorted(str(path) for path in old_runtime.rglob("*") if path.name != "app.db" and "app.db" not in path.name) == [
        name for name in before if "app.db" not in name
    ]
    assert report.conversations_imported == 2 and report.automations_imported == 1 and report.runs_imported == 2
    assert session_store.list_conversations() == []


def test_conversations_and_their_files_move_to_the_new_layout(old_runtime):
    report = migrate(old_runtime)

    assert report.conversations_imported == 2
    assert any("broken.json" in warning for warning in report.warnings)
    first = session_store.read_conversation("chat-1")
    assert first["title"] == "Chat" and len(first["events"]) == 2 and first["state"]["rev"] == 4
    upload = layout.PROJECT_ROOT / f"backend/runtime/conversations/chat-1/uploads/{UPLOAD}/report.txt"
    assert upload.read_text(encoding="utf-8") == "report"
    assert first["events"][0]["attachments"][0]["path"] == f"backend/runtime/conversations/chat-1/uploads/{UPLOAD}/report.txt"
    assert first["events"][0]["attachments"][0]["url"] == f"/api/uploads/{UPLOAD}/report.txt"  # URLs keep working
    assert f"backend/runtime/conversations/chat-1/runs/{RUN}/chart.png" in first["events"][1]["text"]
    assert f"backend/runtime/conversations/chat-1/mcp/{MCP_RUN}/image_01.png" in first["events"][1]["text"]
    assert "backend/runtime/conversations/chat-1/workspace" in first["events"][0]["text"]
    assert (layout.conversation_dir("chat-1") / "runs" / RUN / "chart.png").is_file()
    assert (layout.conversation_dir("chat-1") / "mcp" / MCP_RUN / "image_01.png").is_file()
    assert (layout.conversation_dir("chat-1") / "parameters" / "index.json").is_file()
    assert (layout.conversation_dir("chat-1") / "parameters" / "agents" / "chat-1-a1" / "index.json").is_file()
    assert (layout.conversation_dir("chat-1") / "subagents" / "a1.json").is_file()
    assert (layout.conversation_dir("chat-1") / "workspace" / "state.txt").read_text(encoding="utf-8") == "state"
    assert (layout.conversation_dir("chat-1") / "workspace" / "agents" / "chat-1-a1" / "note.txt").is_file()


def test_a_branch_gets_its_own_copy_of_the_shared_files(old_runtime):
    migrate(old_runtime)

    branch_upload = layout.conversation_dir("chat-2") / "uploads" / UPLOAD / "report.txt"
    assert branch_upload.is_file() and (layout.conversation_dir("chat-1") / "uploads" / UPLOAD / "report.txt").is_file()
    assert not (old_runtime / "uploads" / UPLOAD).exists()

    session_store.delete_conversation("chat-1")

    assert branch_upload.read_text(encoding="utf-8") == "report"
    assert layout.upload_file(UPLOAD, "report.txt") == branch_upload.resolve()


def test_old_files_are_archived_not_deleted_and_the_rest_stays(old_runtime):
    report = migrate(old_runtime)

    legacy = old_runtime / "legacy"
    assert (legacy / "conversations" / "chat-1.json").is_file() and (legacy / "conversations" / "chat-2.json").is_file()
    assert (legacy / "automations" / "daily.json").is_file() and (legacy / "automation_runs" / "runs-20260102.jsonl").is_file()
    assert list(legacy.glob("migration-*.json"))
    assert (old_runtime / "conversations" / "broken.json").is_file()  # unreadable: left alone
    assert (old_runtime / "uploads" / LOOSE_UPLOAD / "staged.txt").is_file()  # nothing refers to it: still a loose upload
    assert (old_runtime / "python_runs" / OTHER_RUN / "unused.txt").is_file()
    assert (old_runtime / "python_runs" / "_workspaces" / "someone-else" / "n.txt").is_file()
    assert report.leftovers["uploads"] == 1 and report.leftovers["python_runs"] == 1
    assert layout.upload_file(LOOSE_UPLOAD, "staged.txt") is not None


def test_automations_and_runs_are_imported(old_runtime):
    report = migrate(old_runtime)

    assert report.automations_imported == 1 and report.runs_imported == 2
    assert automation_store.get("daily.json")["title"] == "Daily"
    assert [run["run_id"] for run in automation_store.list_runs(automation_id="daily.json")] == ["r2", "r1"]
    assert any("not run records" in warning for warning in report.warnings)


def test_running_again_changes_nothing(old_runtime):
    migrate(old_runtime)
    snapshot = sorted(str(path) for path in old_runtime.rglob("*") if "app.db" not in path.name and "migration-" not in path.name)

    again = migrate(old_runtime)

    assert not again.changed()
    assert sorted(str(path) for path in old_runtime.rglob("*") if "app.db" not in path.name and "migration-" not in path.name) == snapshot
    assert len(session_store.list_conversations()) == 2


def test_an_interrupted_run_is_finished_by_the_next_one(old_runtime, monkeypatch):
    from agent.migrate import run as run_module

    real = run_module.import_conversation
    calls = []

    def fail_second(item, *args, **kwargs):
        calls.append(item.id)
        if len(calls) == 2:
            raise RuntimeError("power cut")
        return real(item, *args, **kwargs)

    monkeypatch.setattr(run_module, "import_conversation", fail_second)
    with pytest.raises(RuntimeError):
        migrate(old_runtime)
    monkeypatch.setattr(run_module, "import_conversation", real)

    report = migrate(old_runtime)

    assert session_store.conversation_exists("chat-1") and session_store.conversation_exists("chat-2")
    assert (layout.conversation_dir("chat-2") / "uploads" / UPLOAD / "report.txt").is_file()
    assert report.conversations_imported + report.conversations_present >= 1
    second = session_store.read_conversation("chat-2")
    assert second["events"][1]["attachments"][0]["path"] == f"backend/runtime/conversations/chat-2/uploads/{UPLOAD}/report.txt"


def test_a_conversation_already_in_the_database_with_other_content_is_not_overwritten(old_runtime):
    session_store.write_conversation(conversation("chat-1", text="newer", title="Newer"))
    session_store.save_turn("chat-1", user_text="another turn", turn_events=[], state={})

    report = migrate(old_runtime)

    assert session_store.read_conversation("chat-1")["title"] == "Newer"
    assert (old_runtime / "conversations" / "chat-1.json").is_file()
    assert any("chat-1" in warning for warning in report.warnings)
    assert report.conversations_kept == 1


def test_deleting_a_migrated_conversation_removes_its_files_only(old_runtime, tmp_path):
    memory = write(tmp_path / "memory" / "fact.md", "kept")
    migrate(old_runtime)

    session_store.delete_conversation("chat-1")

    assert not layout.conversation_dir("chat-1").exists()
    assert layout.conversation_dir("chat-2").is_dir()
    assert memory.read_text(encoding="utf-8") == "kept"


def test_startup_migration_runs_unless_switched_off(old_runtime, monkeypatch):
    monkeypatch.setenv("AI_AGENT_AUTO_MIGRATE", "0")
    run_at_startup()
    assert needs_migration(old_runtime)

    monkeypatch.setenv("AI_AGENT_AUTO_MIGRATE", "1")
    run_at_startup()

    assert session_store.conversation_exists("chat-1")
    assert not any((old_runtime / "conversations").glob("chat-*.json"))


def test_startup_migration_never_stops_the_server(old_runtime, monkeypatch):
    from agent.migrate import startup

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(startup, "migrate", boom)
    run_at_startup()  # logs the failure and returns


def test_the_database_survives_a_restart_after_migration(old_runtime):
    migrate(old_runtime)
    db.close_all()

    assert session_store.read_conversation("chat-1")["events"][0]["type"] == "user"


def test_modules_that_moved_into_folders_still_find_the_project_root():
    from tools.files import editor, reader
    from tools.mcp import paths

    for module in (paths, reader, editor):
        assert (module.project_root() / "backend" / "agent").is_dir(), module.__name__
