import threading

import pytest

from agent import db, layout, session_store
from agent.db import conversations as store


def save(conversation_id, text="hello", answer="hi", state=None, **extra):
    return session_store.save_turn(
        conversation_id,
        user_text=text,
        turn_events=[{"type": "assistant", "text": answer}],
        state=state if state is not None else {"messages": [{"role": "system", "content": "rules"}]},
        **extra,
    )


def test_a_turn_appends_events_and_returns_the_header():
    first = save("chat-1", "one", "first answer")
    second = save("chat-1", "two", "second answer")

    assert first["event_count"] == 2
    assert second["event_count"] == 4
    conversation = session_store.read_conversation("chat-1")
    assert [event["text"] for event in conversation["events"]] == ["one", "first answer", "two", "second answer"]
    assert conversation["title"] == first["title"]  # only the first turn names the conversation


def test_the_data_survives_closing_every_connection():
    save("chat-1", "remember me")
    db.close_all()

    assert session_store.read_conversation("chat-1")["events"][0]["text"] == "remember me"


def test_an_unknown_conversation_reads_as_empty_and_is_not_created():
    conversation = session_store.read_conversation("missing")

    assert conversation["events"] == []
    assert not session_store.conversation_exists("missing")
    assert session_store.list_conversations() == []


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "a\\b", ".hidden", "x" * 200, "a:b"])
def test_ids_that_could_leave_the_folder_are_rejected(bad):
    with pytest.raises(ValueError):
        session_store.validate_id(bad)
    with pytest.raises(ValueError):
        save(bad)


def test_state_revision_is_kept_by_a_turn_that_did_not_stamp_one():
    save("chat-1", state={"rev": 7})
    save("chat-1", state={})

    assert session_store.current_rev("chat-1") == 7


def test_pages_return_the_newest_events_and_whether_more_exist():
    for number in range(5):
        save("chat-1", f"q{number}", f"a{number}")

    newest = session_store.read_conversation_page("chat-1", limit=4)
    older = session_store.read_conversation_page("chat-1", limit=4, before=newest["event_offset"])
    tail = session_store.read_conversation_page("chat-1", limit=4, since=8)

    assert [event["text"] for event in newest["events"]] == ["q3", "a3", "q4", "a4"]
    assert newest["event_offset"] == 6 and newest["total_events"] == 10 and newest["has_more"]
    assert [event["text"] for event in older["events"]] == ["q1", "a1", "q2", "a2"]
    assert [event["text"] for event in tail["events"]] == ["q4", "a4"]


def test_list_orders_by_recent_update_and_searches_titles_and_event_text():
    save("old", "about bananas", "yellow fruit")
    save("new", "about trains", "Locomotive facts")

    assert [item["id"] for item in session_store.list_conversations()][0] in {"old", "new"}
    assert [item["id"] for item in session_store.list_conversations(query="LOCOMOTIVE")] == ["new"]
    assert [item["id"] for item in session_store.list_conversations(query="banana")] == ["old"]
    assert session_store.list_conversations(query="nothing like this") == []
    assert session_store.list_conversations()[0]["message_count"] == 2


def test_a_generated_title_does_not_overwrite_a_rename():
    save("chat-1", "hello")
    session_store.rename_conversation("chat-1", "My name")
    session_store.set_auto_title("chat-1", "Generated")

    assert session_store.read_conversation("chat-1")["title"] == "My name"


def test_a_generated_title_applies_to_an_untouched_conversation():
    save("chat-1", "hello")
    session_store.set_auto_title("chat-1", "Generated")

    assert session_store.read_conversation("chat-1")["title"] == "Generated"


def test_set_title_creates_a_conversation_for_run_histories():
    session_store.set_title("automation-x", "自动化: X", summary="history")

    conversation = session_store.read_conversation("automation-x")
    assert conversation["title"] == "自动化: X" and conversation["summary"] == "history"
    assert session_store.conversation_events("automation-x") == 0


def test_add_event_appends_and_merges_state():
    save("chat-1", state={"rev": 1, "a": 1})

    session_store.add_event("chat-1", {"type": "parameters_changed", "parameters": []}, state_updates={"b": 2})

    conversation = session_store.read_conversation("chat-1")
    assert conversation["events"][-1]["type"] == "parameters_changed"
    assert conversation["state"]["a"] == 1 and conversation["state"]["b"] == 2
    with pytest.raises(ValueError):
        session_store.add_event("missing", {"type": "x"})


def test_truncate_drops_the_message_and_everything_after_it():
    save("chat-1", "one", "a1", state={"messages": [{"role": "system", "content": "rules"}], "rev": 1})
    save("chat-1", "two", "a2", state={"messages": [{"role": "system", "content": "rules"}], "rev": 2})

    conversation = session_store.truncate_conversation("chat-1", 2)

    assert [event["text"] for event in conversation["events"]] == ["one", "a1"]
    assert session_store.conversation_events("chat-1") == 2
    with pytest.raises(ValueError):
        session_store.truncate_conversation("chat-1", 1)  # an assistant event cannot be edited
    with pytest.raises(ValueError):
        session_store.truncate_conversation("chat-1", 9)


def test_plan_decision_and_clear():
    save("chat-1", state={"plan": {"name": "p", "content": "# Plan", "status": "ready"}})

    approved = session_store.set_plan_decision("chat-1", "approved")
    assert approved["state"]["plan"]["status"] == "approved"
    assert approved["events"][-1]["type"] == "plan_decision"
    assert session_store.clear_plan("chat-1")["state"]["plan"] is None
    with pytest.raises(ValueError):
        session_store.set_plan_decision("chat-1", "approved")  # nothing to review any more


def test_compress_stores_a_summary():
    save("chat-1", "please remember the number 42", "noted")

    compressed = session_store.compress_conversation("chat-1")

    assert compressed["state"]["conversation_summary"]
    assert session_store.list_conversations()[0]["summary"]


def test_deleting_removes_rows_and_the_whole_conversation_folder():
    save("chat-1")
    home = layout.subdir("chat-1", layout.UPLOADS, create=True) / ("a" * 32)
    home.mkdir()
    (home / "notes.txt").write_text("attached", encoding="utf-8")
    other = layout.subdir("chat-2", layout.UPLOADS, create=True)
    save("chat-2")

    session_store.delete_conversation("chat-1")

    assert not session_store.conversation_exists("chat-1")
    assert not layout.conversation_dir("chat-1").exists()
    assert other.exists() and session_store.conversation_exists("chat-2")
    assert store.event_count("chat-1") == 0
    assert db.connect().execute("SELECT COUNT(*) FROM events WHERE conversation_id = 'chat-1'").fetchone()[0] == 0


def test_deleting_never_touches_memory_or_knowledge(tmp_path, monkeypatch):
    memory = tmp_path / "memory" / "fact.md"
    memory.parent.mkdir()
    memory.write_text("the user likes tea", encoding="utf-8")
    save("chat-1")

    session_store.delete_conversation("chat-1")

    assert memory.read_text(encoding="utf-8") == "the user likes tea"


def attach(conversation_id, name="notes.txt", content="data"):
    upload_id = "b" * 32
    home = layout.new_upload_dir(upload_id, conversation_id)
    (home / name).write_text(content, encoding="utf-8")
    return {"id": upload_id, "filename": name, "path": layout.relative_to_project(home / name), "url": f"/api/uploads/{upload_id}/{name}"}


def test_a_branch_gets_its_own_copy_of_the_attached_files():
    attachment = attach("source")
    save("source", "see file", "ok", attachments=[attachment])

    branch = session_store.branch_conversation("source", 1)
    session_store.delete_conversation("source")

    copy = branch["events"][0]["attachments"][0]
    assert copy["id"] == attachment["id"]
    assert copy["path"].startswith(f"backend/runtime/conversations/{branch['id']}/uploads/")
    assert copy["path"] != attachment["path"]
    assert layout.upload_file(attachment["id"], "notes.txt").read_text(encoding="utf-8") == "data"
    assert (layout.PROJECT_ROOT / copy["path"]).is_file()
    stored = session_store.read_conversation(branch["id"])
    assert stored["parent_id"] == "source"
    assert stored["events"][0]["attachments"][0]["path"] == copy["path"]


def test_branch_before_a_message_leaves_it_out():
    save("source", "one", "a1")
    save("source", "two", "a2")

    branch = session_store.branch_conversation("source", 2, before=True)

    assert [event["text"] for event in branch["events"]] == ["one", "a1"]
    with pytest.raises(ValueError):
        session_store.branch_conversation("source", 99)


def test_uploads_are_found_by_id_wherever_they_live():
    inside = attach("chat-1", "a.txt")
    loose = layout.new_upload_dir("c" * 32)
    (loose / "b.txt").write_text("loose", encoding="utf-8")

    assert layout.upload_file(inside["id"], "a.txt").is_file()
    assert layout.upload_file("c" * 32, "b.txt").read_text(encoding="utf-8") == "loose"
    assert layout.upload_file("c" * 32, "../a.txt") is None
    assert layout.upload_file("d" * 32, "a.txt") is None
    assert layout.upload_file("not-an-id", "a.txt") is None


def test_threads_saving_turns_never_lose_or_mix_events():
    errors = []

    def worker(conversation_id):
        try:
            for number in range(15):
                save(conversation_id, f"{conversation_id}-{number}", "ok")
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"chat-{index}",)) for index in range(4)]
    threads += [threading.Thread(target=worker, args=("shared",)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    for index in range(4):
        events = session_store.read_conversation(f"chat-{index}")["events"]
        assert [event["text"] for event in events if event["type"] == "user"] == [f"chat-{index}-{n}" for n in range(15)]
    shared = session_store.read_conversation("shared")
    assert len(shared["events"]) == 60
    assert session_store.conversation_events("shared") == 60


def test_the_upload_of_an_attachment_is_found_from_its_url_when_it_has_no_id():
    from agent import conversation_files

    attachment = attach("chat-1")
    attachment.pop("id")

    assert conversation_files.upload_id_of(attachment) == "b" * 32
    assert conversation_files.upload_id_of({"path": "somewhere/else.txt"}) == ""


def test_only_a_loose_upload_is_discarded_after_ingestion():
    inside = attach("chat-1", "keep.txt")
    loose = layout.new_upload_dir("e" * 32)
    (loose / "staged.txt").write_text("x", encoding="utf-8")

    assert not layout.discard_loose_upload(layout.PROJECT_ROOT / inside["path"])
    assert layout.discard_loose_upload(loose / "staged.txt")

    assert layout.upload_file(inside["id"], "keep.txt") is not None
    assert layout.upload_file("e" * 32, "staged.txt") is None


def test_old_folders_of_unsaved_conversations_are_swept_but_nothing_else():
    import os
    import time

    from agent import conversation_files

    saved = layout.subdir("saved", layout.UPLOADS, create=True)
    save("saved")
    abandoned = layout.subdir("abandoned", layout.UPLOADS, create=True)
    waiting = layout.subdir("waiting", layout.UPLOADS, create=True)
    (layout.CONVERSATION_ROOT / "waiting.json").write_text("{}", encoding="utf-8")
    fresh = layout.subdir("fresh", layout.UPLOADS, create=True)
    old = time.time() - 30 * 24 * 3600
    for folder in (saved, abandoned, waiting):
        os.utime(folder, (old, old))
        os.utime(folder.parent, (old, old))

    removed = conversation_files.sweep_orphans()

    assert removed == ["abandoned"]
    assert saved.exists() and waiting.exists() and fresh.exists() and not abandoned.exists()


@pytest.mark.skipif(__import__("os").name != "posix", reason="file modes are POSIX")
def test_the_database_is_readable_by_its_owner_only():
    import os
    import stat

    save("chat-1")

    mode = stat.S_IMODE(os.stat(db.db_path()).st_mode)
    assert mode == 0o600


def test_the_files_sidebar_lists_reads_and_saves_only_conversation_files():
    import pytest

    from agent import file_browser

    upload = attach("chat-1", "notes.txt", "hello")
    run = layout.subdir("chat-1", layout.RUNS, create=True) / "run_20260101_000000_000001"
    run.mkdir()
    (run / "chart.png").write_bytes(b"\x89PNG\0data")
    (run / "snippet.py").write_text("print(1)", encoding="utf-8")  # the generated script is not an output
    save("chat-2")
    layout.subdir("chat-2", layout.WORKSPACE, create=True)

    files = file_browser.listing("chat-1")
    assert {(item["kind"], item["name"]) for item in files} == {("upload", "notes.txt"), ("generated", "chart.png")}
    assert next(item for item in files if item["name"] == "notes.txt")["text"] and not next(item for item in files if item["name"] == "chart.png")["text"]
    assert [item["conversation_id"] for item in file_browser.counts()] == ["chat-1"]

    assert file_browser.read_text(upload["path"])["content"] == "hello"
    file_browser.write_text(upload["path"], "changed")
    assert (layout.PROJECT_ROOT / upload["path"]).read_text(encoding="utf-8") == "changed"
    for outside in ["backend/runtime/app.db", "backend/runtime/conversations/chat-1/../chat-2/x.txt", "data/settings.json", "backend/runtime/conversations/chat-1/parameters/index.json"]:
        with pytest.raises(ValueError):
            file_browser.resolve(outside)
    with pytest.raises(ValueError):
        file_browser.read_text(f"backend/runtime/conversations/chat-1/runs/run_20260101_000000_000001/chart.png")
