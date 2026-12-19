"""Lightweight scheduler for the saved automations (rows of the database)."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from agent import session_store
from agent.db import automations as store
from agent.debug_log import log_event, log_exception, sanitize
from tools.app.automation import AutomationRequest, automation_context, execute as execute_automation_tool
from tools.settings import make_tool_settings

DEFAULT_INTERVAL_SECONDS = 5
_RUNNER: AutomationRunner | None = None


class AutomationRunner:
    def __init__(self, *, interval_seconds: int = DEFAULT_INTERVAL_SECONDS) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="automation-runner", daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            run_due_automations()


def start_runner() -> None:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = AutomationRunner()
        _RUNNER.start()


def stop_runner() -> None:
    global _RUNNER
    if _RUNNER is not None:
        _RUNNER.stop()
        _RUNNER = None


def run_due_automations(*, now: datetime | None = None) -> list[dict[str, Any]]:
    current_time = now or datetime.now(UTC)
    records = []
    for automation_id, item in store.list_items():
        try:
            if not is_due(item, current_time):
                continue
            records.append(run_one(automation_id, item, current_time))
        except Exception as exc:  # noqa: BLE001
            log_exception("automation_runner.error", exc, automation_id=automation_id)
    return records


def run_one(automation_id: str, item: dict[str, Any], now: datetime) -> dict[str, Any]:
    original_schedule = json.dumps(item.get("schedule") or {}, ensure_ascii=False, sort_keys=True)
    started_at = now.isoformat(timespec="seconds").replace("+00:00", "Z")
    run_id = str(uuid.uuid4())
    record: dict[str, Any] = {
        "run_id": run_id,
        "automation_id": automation_id,
        "title": str(item.get("title") or stem_of(automation_id)),
        "action": str(item.get("action") or "reminder"),
        "started_at": started_at,
    }
    log_event("automation.run.start", automation_id=automation_id, title=record["title"], action=record["action"])
    try:
        result = execute_saved_automation(automation_id, item)
        finished_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        record.update({"finished_at": finished_at, "status": "ok", "result": sanitize(result)})
    except Exception as exc:  # noqa: BLE001
        finished_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        record.update({"finished_at": finished_at, "status": "error", "error": str(exc)})
        log_exception("automation.run.error", exc, automation_id=automation_id, title=record["title"])
    store.append_run(record)
    latest_item = store.get(automation_id)
    if latest_item is None:  # deleted while it ran: keep the run record, there is nothing to reschedule
        return record
    latest_schedule = json.dumps(latest_item.get("schedule") or {}, ensure_ascii=False, sort_keys=True)
    update_after_run(automation_id, latest_item, record, now, schedule_was_updated=latest_schedule != original_schedule)
    log_event("automation.run.finish", automation_id=automation_id, status=record["status"])
    return record


def execute_saved_automation(automation_id: str, item: dict[str, Any]) -> Any:
    action = str(item.get("action") or "reminder")
    if action == "llm":
        return run_llm_automation_conversation(automation_id, item)
    if action == "reminder":
        result = {"reminder": str(item.get("prompt") or item.get("title") or "automation")}
        result["conversation_id"] = append_automation_conversation_turn(automation_id, item, str(result["reminder"]), result)
        return result
    request = AutomationRequest(
        action=action,  # type: ignore[arg-type]
        title=str(item.get("title") or ""),
        prompt=str(item.get("prompt") or ""),
        code=str(item.get("code") or ""),
        mcp_server=str(item.get("mcp_server") or ""),
        mcp_tool=str(item.get("mcp_tool") or ""),
        mcp_arguments=dict(item.get("mcp_arguments") or {}),
        mcp_config=dict(item.get("mcp_config") or {}),
        schedule=dict(item.get("schedule") or {}),
    )
    with automation_context(automation_id):
        result = execute_automation_tool(
            request,
            make_tool_settings(
                automation_mode="auto",
                python_mode="auto",
                mcp_mode="auto",
                mcp_config_path="data/mcp/servers.json",
            ),
        )
    result["conversation_id"] = append_automation_conversation_turn(automation_id, item, str(item.get("prompt") or action), result)
    return result


def run_llm_automation_conversation(automation_id: str, item: dict[str, Any]) -> dict[str, Any]:
    from agent.graph import new_chat_state, stream_turn

    prompt = str(item.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("llm automation requires prompt.")
    conversation_id = ensure_automation_conversation(automation_id, item)
    store.save(automation_id, item)
    conversation = session_store.read_conversation(conversation_id)
    state = dict(conversation.get("state") or {})
    if not state:
        state = new_chat_state(
            model=optional_string(item.get("model")),
            automation_mode="auto",
            history_mode="auto",
            rag_mode="auto",
            mcp_mode="auto",
            python_mode="auto",
            curl_mode="auto",
            max_tool_rounds=10,
        )
    state["automation_mode"] = "auto"
    state["memory_readonly"] = True
    state["unattended"] = True
    state["blocked_tools"] = ["shell", "packages"]  # nobody is watching an automation: no command line
    state["conversation_id"] = conversation_id
    state["history_mode"] = "auto"
    state["mcp_mode"] = state.get("mcp_mode") or "auto"
    state["python_mode"] = state.get("python_mode") or "auto"
    if optional_string(item.get("model")):
        state["model"] = str(item["model"])

    message = build_automation_user_message(automation_id, item, prompt)
    events = []
    final_state = {}
    with automation_context(automation_id):
        for event in stream_turn(state, message):
            events.append(event)
            if event.get("type") == "assistant" and isinstance(event.get("state"), dict):
                final_state = event["state"]
    conversation = session_store.save_turn(
        conversation_id,
        user_text=message,
        turn_events=events,
        state=final_state or state,
    )
    ensure_automation_conversation_title(conversation, item, automation_id)
    return {
        "conversation_id": conversation_id,
        "events": [{key: value for key, value in event.items() if key != "state"} for event in events],
    }


AUTOMATION_RULES = (
    "Rules: to schedule the next run, update the current automationId with the automation tool. Do not create "
    "a new automation unless the user explicitly asked for one. Fibonacci, custom-interval and similar schedules "
    "update previousRunAt/currentRunAt/fibIndex/nextRunAt in the same schedule."
)


def build_automation_user_message(automation_id: str, item: dict[str, Any], prompt: str) -> str:
    schedule = json.dumps(item.get("schedule") or {}, ensure_ascii=False, indent=2)
    return (
        "Automation run.\n"
        f"automationId: {automation_id}\n"
        f"title: {item.get('title') or stem_of(automation_id)}\n"
        f"Current schedule:\n{schedule}\n\n"
        f"{AUTOMATION_RULES}\n\n"
        f"Task:\n{prompt}"
    )


def append_automation_conversation_turn(
    automation_id: str,
    item: dict[str, Any],
    user_text: str,
    result: dict[str, Any],
) -> str:
    conversation_id = ensure_automation_conversation(automation_id, item)
    conversation = session_store.save_turn(
        conversation_id,
        user_text=f"自动化任务执行：{user_text}",
        turn_events=[{"type": "assistant", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
        state={},
    )
    ensure_automation_conversation_title(conversation, item, automation_id)
    return conversation_id


def ensure_automation_conversation(automation_id: str, item: dict[str, Any]) -> str:
    existing = optional_string(item.get("conversation_id"))
    if existing:
        return existing
    conversation_id = f"automation-{safe_conversation_id(stem_of(automation_id))}"
    item["conversation_id"] = conversation_id
    if session_store.conversation_events(conversation_id) == 0:
        session_store.set_title(conversation_id, f"自动化: {item.get('title') or stem_of(automation_id)}", summary="Automation execution history")
    return conversation_id


def ensure_automation_conversation_title(conversation: dict[str, Any], item: dict[str, Any], automation_id: str) -> None:
    title = f"自动化: {item.get('title') or stem_of(automation_id)}"
    if conversation.get("title") == title:
        return
    session_store.set_title(str(conversation["id"]), title)


def is_due(item: dict[str, Any], now: datetime) -> bool:
    if not item.get("enabled", True):
        return False
    schedule = item.get("schedule")
    if not isinstance(schedule, dict):
        return False
    next_run_at = parse_time(optional_string(schedule.get("nextRunAt")))
    return bool(next_run_at and next_run_at <= now)


def update_after_run(
    automation_id: str,
    item: dict[str, Any],
    record: dict[str, Any],
    now: datetime,
    *,
    schedule_was_updated: bool = False,
) -> None:
    schedule = dict(item.get("schedule") or {})
    previous_current = optional_string(schedule.get("currentRunAt"))
    schedule["previousRunAt"] = previous_current or optional_string(schedule.get("previousRunAt")) or ""
    schedule["currentRunAt"] = record["started_at"]
    if not schedule_was_updated:
        kind = str(schedule.get("kind") or "once")
        if kind == "interval":
            interval = max(1, int(schedule.get("intervalSeconds") or 0))
            schedule["nextRunAt"] = (now + timedelta(seconds=interval)).isoformat(timespec="seconds").replace("+00:00", "Z")
        elif kind == "once":
            schedule["nextRunAt"] = ""
            item["enabled"] = False
        else:
            schedule["nextRunAt"] = ""
            schedule["needsNextRunAt"] = True
    item["schedule"] = schedule
    item["last_run"] = {key: record.get(key) for key in ["run_id", "status", "started_at", "finished_at", "error"]}
    item["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    store.save(automation_id, item)


def list_run_records(*, automation_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    return store.list_runs(automation_id=automation_id, limit=limit)


def stem_of(automation_id: str) -> str:
    return automation_id[:-5] if automation_id.lower().endswith(".json") else automation_id


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def optional_string(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def safe_conversation_id(value: str) -> str:
    clean = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in value.strip())
    clean = "-".join(part for part in clean.split("-") if part)
    return clean[:80] or uuid.uuid4().hex[:8]
