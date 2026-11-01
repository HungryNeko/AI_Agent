import json

from agent import debug_log


def test_debug_log_writes_jsonl_and_redacts_sensitive_values(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_AGENT_LOG_DIR", str(tmp_path))

    debug_log.log_event(
        "test.event",
        headers={"Authorization": "Bearer secret"},
        body_base64="abc123",
        message="hello",
    )

    [path] = list(tmp_path.glob("agent-*.jsonl"))
    [line] = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(line)

    assert record["event"] == "test.event"
    assert record["headers"]["Authorization"] == "<redacted>"
    assert record["body_base64"] == "<omitted 6 chars>"
    assert record["message"] == "hello"


def test_old_daily_logs_are_pruned_and_recent_ones_kept(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    monkeypatch.setenv("AI_AGENT_LOG_DIR", str(tmp_path))
    for name in ("agent-20260101.jsonl", "agent-20261015.jsonl", "agent-20261031.jsonl", "notes.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    now = datetime(2026, 11, 1, tzinfo=UTC)

    removed = debug_log.prune_logs(days=30, now=now)

    assert removed == ["agent-20260101.jsonl"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["agent-20261015.jsonl", "agent-20261031.jsonl", "notes.txt"]
    assert debug_log.prune_logs(days=0, now=now) == []
