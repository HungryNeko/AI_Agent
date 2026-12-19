import json

import httpx
import pytest

from tools.mcp import catalog, pool, sessions
from tools.mcp import tool as mcp_tool
from tools.settings import McpSettings

SETTINGS = McpSettings(mode="auto")


def make_tools(count=3):
    tools = [
        {"name": "community_list", "description": "List the communities. Returns up to 50 rows. More text follows.", "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}, "city": {"type": "string"}}, "required": ["city"]}},
        {"name": "invoice_export", "description": "Export an invoice as PDF.", "inputSchema": {"type": "object", "properties": {"invoice_id": {"type": "string"}}, "required": ["invoice_id"]}},
        {"name": "db_schema", "description": "Show the database schema.", "inputSchema": {"type": "object", "properties": {}}},
    ]
    return tools[:count]


@pytest.fixture
def server(monkeypatch):
    calls = []

    def fake_run_session(server, settings, *, method, params):
        calls.append((method, params))
        return {"jsonrpc": "2.0", "id": 2, "result": {"tools": make_tools()}}

    monkeypatch.setattr(catalog, "run_session", fake_run_session)
    monkeypatch.setattr(mcp_tool, "run_session", fake_run_session)
    monkeypatch.setattr(catalog, "require_server", lambda name, settings: {"transport": "streamable_http", "url": "http://x/mcp"})
    monkeypatch.setattr(mcp_tool, "require_server", lambda name, settings: {"transport": "streamable_http", "url": "http://x/mcp"})
    return calls


def test_the_model_gets_a_short_index_not_the_whole_schemas(server):
    text = mcp_tool.list_tools("Rent", SETTINGS)["response"]

    assert "- community_list(city*, limit): List the communities." in text
    assert "More text follows" not in text and "inputSchema" not in text and '"type": "integer"' not in text
    assert "do not list again" in text


def test_a_query_narrows_the_index_and_unknown_words_say_so(server):
    text = mcp_tool.list_tools("Rent", SETTINGS, query="invoice pdf")["response"]

    assert "invoice_export" in text and "community_list" not in text
    assert "No tool of Rent matches" in mcp_tool.list_tools("Rent", SETTINGS, query="zebra")["response"]


def test_one_tool_is_described_in_full_and_a_wrong_name_gets_suggestions(server):
    full = json.loads(mcp_tool.describe_tool("Rent", "invoice_export", SETTINGS)["response"].rsplit("\n[definition", 1)[0])
    assert full["inputSchema"]["required"] == ["invoice_id"] and full["description"] == "Export an invoice as PDF."

    with pytest.raises(ValueError, match="Did you mean: invoice_export"):
        mcp_tool.describe_tool("Rent", "invoice_exprot", SETTINGS)


def test_tools_are_loaded_once_and_remembered(server):
    mcp_tool.list_tools("Rent", SETTINGS)
    mcp_tool.list_tools("Rent", SETTINGS, query="schema")
    mcp_tool.describe_tool("Rent", "db_schema", SETTINGS)

    assert len(server) == 1
    catalog.tools_of("Rent", SETTINGS, refresh=True)
    assert len(server) == 2


def test_the_raw_list_for_python_code_is_still_the_servers_whole_answer(server):
    raw = mcp_tool.list_tools("Rent", SETTINGS, raw=True)["response"]

    assert raw["result"]["tools"][0]["inputSchema"]["required"] == ["city"]


def test_a_big_server_lists_names_only_until_narrowed(monkeypatch):
    many = [{"name": f"tool_{number:03d}", "description": "x" * 100, "inputSchema": {"properties": {"a": {}}, "required": ["a"]}} for number in range(200)]

    text = catalog.index("Big", many)

    assert "Only names are shown" in text and "tool_199" in text and "x" * 20 not in text


def http_server(monkeypatch, expire_after=None):
    """A fake Streamable HTTP MCP server that counts what it is asked; `expire_after` forgets the session after that many calls."""

    seen = []
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["method"])
        if body["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}}, headers={"mcp-session-id": "s1"})
        if "id" not in body:
            return httpx.Response(202)
        state["calls"] += 1
        if expire_after and state["calls"] == expire_after + 1:
            return httpx.Response(404, json={"error": "session not found"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"n": state["calls"]}})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs))
    return seen


def test_calls_share_one_http_session(monkeypatch):
    seen = http_server(monkeypatch)
    server = {"transport": "streamable_http", "url": "http://x/mcp"}

    first = sessions.run_session(server, SETTINGS, method="tools/call", params={})
    second = sessions.run_session(server, SETTINGS, method="tools/call", params={})

    assert first["result"]["n"] == 1 and second["result"]["n"] == 2
    assert seen == ["initialize", "notifications/initialized", "tools/call", "tools/call"]  # one handshake for two calls


def test_a_session_the_server_forgot_is_replaced_once(monkeypatch):
    seen = http_server(monkeypatch, expire_after=1)
    server = {"transport": "streamable_http", "url": "http://x/mcp"}

    sessions.run_session(server, SETTINGS, method="tools/call", params={})
    again = sessions.run_session(server, SETTINGS, method="tools/call", params={})

    assert again["result"]["n"] >= 2
    assert seen.count("initialize") == 2  # the second call met a 404, opened a new session and went through
    pool.close_all()


def formatted(server_text, server="Rent"):
    from tools.executor import format_mcp_result

    return format_mcp_result({"action": "listTools", "server": server, "response": server_text})


def test_a_listing_the_model_already_has_is_not_sent_again(server):
    first = formatted(mcp_tool.list_tools("Rent", SETTINGS)["response"])
    context = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "1", "content": first}]

    again = catalog.deduplicate(formatted(mcp_tool.list_tools("Rent", SETTINGS)["response"]), context)

    assert "community_list" in first
    assert again.startswith("mcpResult:\nunchanged") and "community_list" not in again and len(again) < len(first)


def test_it_is_sent_in_full_when_it_is_not_in_the_context_or_has_changed(server, monkeypatch):
    first = formatted(mcp_tool.list_tools("Rent", SETTINGS)["response"])

    assert catalog.deduplicate(first, []) == first  # a new conversation, or the old result was compressed away
    assert catalog.deduplicate(first, [{"role": "user", "content": first}]) == first  # only tool results count
    different = formatted(mcp_tool.list_tools("Rent", SETTINGS, query="invoice")["response"])
    assert catalog.deduplicate(different, [{"role": "tool", "content": first}]) == different  # another question, another listing

    monkeypatch.setattr(catalog, "run_session", lambda *a, **k: {"result": {"tools": make_tools(2)}})
    catalog.tools_of("Rent", SETTINGS, refresh=True)  # the server now has fewer tools
    changed = formatted(mcp_tool.list_tools("Rent", SETTINGS)["response"])
    assert catalog.deduplicate(changed, [{"role": "tool", "content": first}]) == changed


def test_a_tool_definition_is_not_repeated_either(server):
    first = mcp_tool.describe_tool("Rent", "invoice_export", SETTINGS)["response"]
    context = [{"role": "tool", "content": first}]

    assert catalog.deduplicate(mcp_tool.describe_tool("Rent", "invoice_export", SETTINGS)["response"], context).startswith("mcpResult:\nunchanged")
    other = mcp_tool.describe_tool("Rent", "db_schema", SETTINGS)["response"]
    assert catalog.deduplicate(other, context) == other
