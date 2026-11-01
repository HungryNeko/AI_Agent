from datetime import UTC, datetime

from agent import automation_runner
from agent.db import automations as store
from tools.app.automation import AutomationRequest, automation_context, execute as execute_automation
from tools.settings import make_tool_settings


def test_runner_executes_once_reminder_and_records_result():
    store.save(
        "task.json",
        {
            "title": "Ping",
            "action": "reminder",
            "enabled": True,
            "prompt": "ping me",
            "schedule": {"kind": "once", "nextRunAt": "2026-09-03T10:00:00Z"},
        },
    )

    records = automation_runner.run_due_automations(now=datetime(2026, 9, 3, 10, 0, 1, tzinfo=UTC))

    assert records[0]["status"] == "ok"
    updated = store.get("task.json")
    assert updated["enabled"] is False
    assert updated["schedule"]["nextRunAt"] == ""
    assert [run["status"] for run in store.list_runs(automation_id="task.json")] == ["ok"]


def test_runner_reschedules_interval():
    store.save(
        "interval.json",
        {
            "title": "Interval",
            "action": "reminder",
            "enabled": True,
            "prompt": "repeat",
            "schedule": {"kind": "interval", "nextRunAt": "2026-09-03T10:00:00Z", "intervalSeconds": 30},
        },
    )

    automation_runner.run_due_automations(now=datetime(2026, 9, 3, 10, 0, 1, tzinfo=UTC))

    updated = store.get("interval.json")
    assert updated["enabled"] is True
    assert updated["schedule"]["nextRunAt"] == "2026-09-03T10:00:31Z"
    assert updated["last_run"]["status"] == "ok"


def test_runner_skips_what_is_not_due_or_disabled():
    later = {"kind": "once", "nextRunAt": "2026-09-03T11:00:00Z"}
    store.save("later.json", {"title": "Later", "action": "reminder", "enabled": True, "schedule": later})
    store.save("off.json", {"title": "Off", "action": "reminder", "enabled": False, "schedule": {**later, "nextRunAt": "2026-09-03T09:00:00Z"}})

    assert automation_runner.run_due_automations(now=datetime(2026, 9, 3, 10, 0, 1, tzinfo=UTC)) == []


def test_automation_context_updates_current_automation_by_default():
    store.save("self.json", {"title": "Self", "action": "llm", "schedule": {"kind": "custom", "fibIndex": 2}})
    settings = make_tool_settings(automation_mode="auto")

    with automation_context("self.json"):
        result = execute_automation(
            AutomationRequest(
                action="llm",
                title="Self",
                prompt="continue",
                schedule={"kind": "custom", "fibIndex": 3, "nextRunAt": "2026-09-03T05:00:00Z"},
            ),
            settings,
        )

    updated = store.get("self.json")
    assert result["mode"] == "updated" and result["id"] == "self.json"
    assert [automation_id for automation_id, _ in store.list_items()] == ["self.json"]
    assert updated["schedule"]["fibIndex"] == 3
    assert updated["schedule"]["nextRunAt"] == "2026-09-03T05:00:00Z"


def test_create_new_and_target_make_or_pick_other_automations():
    settings = make_tool_settings(automation_mode="auto")
    store.save("self.json", {"title": "Self", "action": "llm", "schedule": {}})

    with automation_context("self.json"):
        created = execute_automation(AutomationRequest(action="reminder", title="Other", prompt="x", create_new=True), settings)
        targeted = execute_automation(AutomationRequest(action="reminder", title="Self2", prompt="y", target_automation="self"), settings)

    assert created["mode"] == "created" and created["id"] != "self.json"
    assert targeted["id"] == "self.json" and store.get("self.json")["title"] == "Self2"
    assert len(store.list_items()) == 2


def test_llm_runner_uses_dedicated_conversation_and_preserves_self_update(monkeypatch):
    store.save(
        "fib.json",
        {
            "title": "Fib",
            "action": "llm",
            "enabled": True,
            "prompt": "update fibonacci schedule",
            "schedule": {"kind": "custom", "fibIndex": 1, "nextRunAt": "2026-09-03T10:00:00Z"},
        },
    )

    def fake_stream_turn(state, message):
        assert "automationId: fib.json" in message
        execute_automation(
            AutomationRequest(
                action="llm",
                title="Fib",
                prompt="next run",
                schedule={"kind": "custom", "fibIndex": 2, "nextRunAt": "2026-09-03T10:01:00Z"},
            ),
            make_tool_settings(automation_mode="auto"),
        )
        yield {"type": "assistant", "text": "updated self", "state": state}

    monkeypatch.setattr("agent.graph.stream_turn", fake_stream_turn)
    monkeypatch.setattr("agent.graph.new_chat_state", lambda **kwargs: {"messages": []})

    records = automation_runner.run_due_automations(now=datetime(2026, 9, 3, 10, 0, 1, tzinfo=UTC))

    updated = store.get("fib.json")
    assert records[0]["status"] == "ok"
    assert len(store.list_items()) == 1
    assert updated["conversation_id"] == "automation-fib"
    assert updated["schedule"]["fibIndex"] == 2
    assert updated["schedule"]["nextRunAt"] == "2026-09-03T10:01:00Z"
    conversation = automation_runner.session_store.read_conversation("automation-fib")
    assert conversation["title"] == "自动化: Fib"
    assert "updated self" in str(conversation["events"])


def test_an_automation_deleted_while_it_runs_keeps_its_run_record(monkeypatch):
    store.save("gone.json", {"title": "Gone", "action": "reminder", "enabled": True, "schedule": {"kind": "once", "nextRunAt": "2026-09-03T10:00:00Z"}})
    real = automation_runner.execute_saved_automation

    def delete_then_run(automation_id, item):
        store.delete(automation_id)
        return real(automation_id, item)

    monkeypatch.setattr(automation_runner, "execute_saved_automation", delete_then_run)

    records = automation_runner.run_due_automations(now=datetime(2026, 9, 3, 10, 0, 1, tzinfo=UTC))

    assert records[0]["status"] == "ok"
    assert store.get("gone.json") is None


def test_ids_are_normalised_and_unsafe_names_rejected():
    assert store.normalize_id("daily") == "daily.json"
    assert store.normalize_id("daily.json") == "daily.json"
    assert store.normalize_id("dir/daily.JSON") == "daily.json"
    for bad in ["", "..", "x.py", ".json", "bad..name"]:
        try:
            store.normalize_id(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")


def test_run_history_keeps_only_the_latest_runs_of_each_automation(monkeypatch):
    monkeypatch.setattr(store, "RUNS_KEPT_PER_AUTOMATION", 3)
    for number in range(5):
        store.append_run({"run_id": f"r{number}", "automation_id": "a.json", "started_at": f"2026-09-03T10:00:0{number}Z", "status": "ok"})
    store.append_run({"run_id": "other", "automation_id": "b.json", "started_at": "2026-09-03T10:00:00Z", "status": "ok"})

    assert [run["run_id"] for run in store.list_runs(automation_id="a.json")] == ["r4", "r3", "r2"]
    assert len(store.list_runs()) == 4
    assert store.delete("a.json") is False  # no such automation, but its runs are gone all the same
    assert store.list_runs(automation_id="a.json") == []
