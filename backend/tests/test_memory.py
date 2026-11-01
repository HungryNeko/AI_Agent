import pytest

from tools.memory import core, edges, records, searchable
from tools.memory.request import execute, parse


def test_core_memory_is_capped_versioned_and_restorable(monkeypatch):
    monkeypatch.setenv("AI_AGENT_CORE_MEMORY_CHARS", "300")
    core.write("The user is an engineer.")
    core.write("The user is an engineer who prefers short answers.")

    with pytest.raises(ValueError, match="Condense"):
        core.write("x" * 301)
    assert core.read()["version"] == 2
    assert core.restore(1)["text"] == "The user is an engineer." and core.read()["version"] == 3
    assert "engineer" in core.prompt_section()


def test_memories_are_added_without_duplicates_updated_and_forgotten():
    first, created = records.add("The user likes tea", importance=7, confidence=4)
    again, created_again = records.add("the user  likes TEA")

    assert created and not created_again and again.id == first.id
    assert records.update(first.id, importance=9).importance == 9
    with pytest.raises(ValueError):
        records.update(first.id, importance=11)
    assert records.forget(first.id) and records.get(first.id) is None


def test_the_graph_stays_acyclic_and_superseded_memories_are_not_searched():
    a, _ = records.add("fact a")
    b, _ = records.add("fact b")
    c, _ = records.add("fact c replaces a")
    edges.link(a.id, b.id, "derived_from")

    with pytest.raises(ValueError, match="cycle"):
        edges.link(b.id, a.id, "derived_from")
    records.supersede(a.id, c.id)

    assert records.get(a.id).status == "superseded" and records.get(a.id).superseded_by == c.id
    assert sorted(item.id for item in searchable.items()) == sorted([b.id, c.id])
    records.forget(a.id)
    assert edges.of(a.id) == []


def test_a_short_term_memory_expires_after_its_event():
    old, _ = records.add("meeting last year", type="short_term", event_time="2020-01-01")
    soon, _ = records.add("meeting far ahead", type="short_term", event_time="2999-01-01")

    assert records.expire_due() == 1
    assert records.get(old.id).status == "expired" and records.get(soon.id).status == "active"


def test_search_results_count_as_use():
    memory, _ = records.add("The user lives in Berlin")

    searchable.touch_paths([searchable.PATH_PREFIX + memory.id + ".md", "data/knowledge/other.md"])

    assert records.get(memory.id).use_count == 1


def test_the_memory_tool_refuses_changes_when_not_writable():
    request = parse({"action": "add", "content": "The user plays chess", "importance": 6})

    with pytest.raises(ValueError, match="turn the user started"):
        execute(request, writable=False)
    assert "saved" in execute(request, writable=True)
    assert "chess" in execute(parse({"action": "list"}), writable=False)


def test_the_model_can_call_the_memory_and_todo_tools():
    import json

    from tools.request import parse_openai_tool_calls
    from tools.settings import make_tool_settings

    settings = make_tool_settings(python_mode="off", rag_mode="off", web_search_mode="off")
    calls = [
        {"id": "m1", "type": "function", "function": {"name": "memory", "arguments": json.dumps({"action": "list"})}},
        {"id": "t1", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"items": [{"title": "step", "status": "running"}]})}},
    ]

    requests = parse_openai_tool_calls({"tool_calls": calls}, settings)

    assert [request.name for request in requests] == ["memory", "todo"]
    assert requests[1].todo_request.items[0].status == "running"


def test_the_executor_runs_the_memory_and_todo_tools():
    import json

    from tools.executor import execute_tool
    from tools.request import parse_openai_tool_calls
    from tools.settings import make_tool_settings

    settings = make_tool_settings(python_mode="off", rag_mode="off", web_search_mode="off")
    calls = [
        {"id": "t1", "type": "function", "function": {"name": "todo", "arguments": json.dumps({"items": [{"title": "a", "status": "done"}, {"title": "b"}]})}},
        {"id": "m1", "type": "function", "function": {"name": "memory", "arguments": json.dumps({"action": "coreRead"})}},
    ]

    results = [execute_tool(request, settings) for request in parse_openai_tool_calls({"tool_calls": calls}, settings)]

    assert results[0].startswith("todoResult:") and "1 done" in results[0]
    assert results[1].startswith("memoryResult:")


def test_the_checklist_can_be_read_closed_and_keeps_times():
    from datetime import UTC, datetime

    from tools.chat import todo

    first = todo.parse({"items": [{"id": "a", "title": "one", "status": "running"}, {"id": "b", "title": "two"}]})
    todos, text = todo.apply(first, [], datetime(2026, 1, 1, tzinfo=UTC))
    assert "Running: one." in text and "Next: two." in text and todos[0]["started_at"] == "2026-01-01T00:00:00Z"

    second = todo.parse({"items": [{"id": "a", "title": "one", "status": "done"}, {"id": "b", "title": "two", "status": "running"}]})
    todos, _ = todo.apply(second, todos, datetime(2026, 1, 2, tzinfo=UTC))
    assert todos[0]["started_at"] == "2026-01-01T00:00:00Z" and todos[0]["finished_at"] == "2026-01-02T00:00:00Z"

    assert "a | done | one" in todo.apply(todo.parse({"action": "get"}), todos)[1]
    assert todo.apply(todo.parse({"items": []}), todos) == ([], "todoResult: checklist closed.")
    assert todo.apply(todo.parse({"action": "clear"}), todos)[0] == []


def test_the_user_is_told_when_memory_is_read_or_changed():
    from tools.memory.request import notice

    added = execute(parse({"action": "add", "content": "The user likes tea"}), writable=True)
    again = execute(parse({"action": "add", "content": "the user likes tea"}), writable=True)
    listed = execute(parse({"action": "list"}), writable=False)

    assert notice(parse({"action": "add", "content": "x"}), added) == ("memory_changed", "Saved to memory: The user likes tea")
    assert notice(parse({"action": "add", "content": "x"}), again) is None  # nothing new was stored
    assert notice(parse({"action": "list"}), listed) == ("memory_used", "Read memory (1 items)")
