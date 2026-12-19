"""One MCP session over stdio or Streamable HTTP."""

from __future__ import annotations
import json
import os
import re
import subprocess
import time
from typing import Any
import httpx
from agent.debug_log import log_event, log_exception
from tools import security
from tools.settings import McpSettings
from tools.mcp import pool
from tools.mcp.paths import trim_json


PROTOCOL_VERSION = "2025-03-26"


ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def run_session(server: dict[str, Any], settings: McpSettings, *, method: str, params: dict[str, Any]) -> dict[str, Any]:
    security.require_tool("mcp")  # also covers the bridge and automations, which do not go through the tool executor
    if str(server.get("transport") or "stdio") == "streamable_http":
        return run_streamable_http_session(server, settings, method=method, params=params)
    return run_stdio_session(server, settings, method=method, params=params)


def test_server_config(server: dict[str, Any], settings: McpSettings) -> dict[str, Any]:
    log_event("mcp.test.request", server=server)
    if not server.get("enabled", True):
        raise ValueError("mcp server is disabled.")
    try:
        response = run_session(server, settings, method="tools/list", params={})
    except Exception as exc:
        log_exception("mcp.test.error", exc, server=server)
        raise
    result = {"action": "testConnection", "response": trim_json(response, settings.max_output_chars)}
    log_event("mcp.test.response", server=server, response=result)
    return result


def run_stdio_session(
    server: dict[str, Any],
    settings: McpSettings,
    *,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    launch = security.code_launch_options()  # a stdio server is code: L1 refuses, L2 runs it unprivileged
    process = subprocess.Popen(
        build_command(server),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        env=build_env(server, scrub=bool(launch)),
        **launch,
    )
    try:
        send_message(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "ai-agent-backend", "version": "0.1.0"},
                },
            },
        )
        initialize_response = read_response(process, 1, timeout_seconds=settings.timeout_seconds)
        if "error" in initialize_response:
            return initialize_response
        send_message(process, {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        send_message(process, {"jsonrpc": "2.0", "id": 2, "method": method, "params": params})
        return read_response(process, 2, timeout_seconds=settings.timeout_seconds)
    finally:
        terminate_process(process)


def open_http_session(server: dict[str, Any], settings: McpSettings) -> tuple[pool.PooledSession | None, dict[str, Any] | None]:
    """initialize + initialized. (the session, None), or (None, the server's error answer)."""

    client = httpx.Client(timeout=http_timeout(server, settings), follow_redirects=True)
    try:
        initialize_response = post_json_rpc(
            client,
            server,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": str(server.get("protocol_version") or PROTOCOL_VERSION),
                    "capabilities": {},
                    "clientInfo": {"name": "ai-agent-backend", "version": "0.1.0"},
                },
            },
            expected_id=1,
        )
        session_id = str(initialize_response.pop("_session_id", ""))
        if "error" in initialize_response:
            client.close()
            return None, initialize_response
        post_json_rpc(client, server, {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, session_id=session_id)
    except BaseException:
        client.close()
        raise
    return pool.PooledSession(client, session_id), None


def run_streamable_http_session(
    server: dict[str, Any],
    settings: McpSettings,
    *,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """One request on a kept session. A session the server has forgotten (404) or a broken connection is replaced once."""

    failed: dict[str, Any] = {}

    def opener() -> pool.PooledSession | None:
        session, error = open_http_session(server, settings)
        failed["error"] = error
        return session

    for attempt in (1, 2):
        session = pool.acquire(server, opener)
        if session is None:
            return failed["error"]
        request_id = session.next_id()
        try:
            return post_json_rpc(
                session.client,
                server,
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                expected_id=request_id,
                session_id=session.session_id,
            )
        except httpx.HTTPStatusError as exc:
            pool.drop(server)
            if exc.response.status_code == 413:
                raise ValueError(
                    f"the MCP server refused the request as too large (413; about {len(json.dumps(params, default=str)) // 1024} KB sent). "
                    "Send less: smaller or compressed images, fewer items per call, or several calls."
                ) from exc
            if exc.response.status_code != 404 or attempt == 2:
                raise
        except (httpx.TransportError, TimeoutError):
            pool.drop(server)
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def post_json_rpc(
    client: httpx.Client,
    server: dict[str, Any],
    message: dict[str, Any],
    *,
    expected_id: int | None = None,
    session_id: str = "",
) -> dict[str, Any]:
    with client.stream(
        "POST",
        str(server["url"]).strip(),
        headers=build_http_headers(server, session_id=session_id),
        json=message,
    ) as response:
        response.raise_for_status()
        returned_session_id = response.headers.get("mcp-session-id", "")
        if expected_id is None:
            return {"status": response.status_code}
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            parsed = read_sse_response(response, expected_id)
        else:
            parsed = read_json_response(response, expected_id)
        if returned_session_id:
            parsed["_session_id"] = returned_session_id
        return parsed


def build_http_headers(server: dict[str, Any], *, session_id: str = "") -> dict[str, str]:
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": str(server.get("protocol_version") or PROTOCOL_VERSION),
    }
    configured = server.get("headers", {})
    if configured is not None:
        if not isinstance(configured, dict):
            raise ValueError("mcp server headers must be an object.")
        for key, value in configured.items():
            if isinstance(key, str) and isinstance(value, str) and key.strip():
                headers[key.strip()] = expand_env_placeholders(value)
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    return headers


def read_json_response(response: httpx.Response, expected_id: int) -> dict[str, Any]:
    text = response.read().decode(response.encoding or "utf-8", errors="replace").strip()
    if not text:
        raise TimeoutError(f"mcp streamable_http returned an empty response for id {expected_id}.")
    for message in parse_json_messages(text):
        if message.get("id") == expected_id:
            return message
    raise TimeoutError(f"mcp streamable_http did not return response id {expected_id}. body={text[:1000]}")


def read_sse_response(response: httpx.Response, expected_id: int) -> dict[str, Any]:
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
            continue
        if line.strip():
            continue
        if not data_lines:
            continue
        parsed = parse_sse_data(data_lines)
        data_lines = []
        if parsed.get("id") == expected_id:
            return parsed
    if data_lines:
        parsed = parse_sse_data(data_lines)
        if parsed.get("id") == expected_id:
            return parsed
    raise TimeoutError(f"mcp streamable_http did not return response id {expected_id}.")


def parse_json_messages(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def parse_sse_data(data_lines: list[str]) -> dict[str, Any]:
    try:
        parsed = json.loads("\n".join(data_lines))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"mcp streamable_http returned invalid SSE JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("mcp streamable_http SSE data must be a JSON object.")
    return parsed


def http_timeout(server: dict[str, Any], settings: McpSettings) -> httpx.Timeout:
    connect_timeout = float(server.get("timeout") or settings.timeout_seconds)
    read_timeout = float(server.get("sse_read_timeout") or settings.timeout_seconds)
    return httpx.Timeout(
        connect=connect_timeout,
        read=read_timeout,
        write=connect_timeout,
        pool=connect_timeout,
    )


def build_command(server: dict[str, Any]) -> list[str]:
    command = str(server["command"]).strip()
    args = server.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("mcp server args must be a list of strings.")
    return [command, *args]


def build_env(server: dict[str, Any], *, scrub: bool = False) -> dict[str, str]:
    """Environment for a stdio server. Unprivileged servers get no copy of the backend's secrets."""

    if scrub:
        env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TZ") if key in os.environ}
        env["HOME"] = "/tmp"
    else:
        env = dict(os.environ)
    configured = server.get("env", {})
    if configured is None:
        return env
    if not isinstance(configured, dict):
        raise ValueError("mcp server env must be an object.")
    for key, value in configured.items():
        if isinstance(key, str) and isinstance(value, str):
            env[key] = expand_env_placeholders(value)
    return env


def expand_env_placeholders(value: str) -> str:
    return ENV_PLACEHOLDER_RE.sub(lambda match: os.getenv(match.group(1), ""), value)


def send_message(process: subprocess.Popen[str], message: dict[str, Any]) -> None:
    if process.stdin is None:
        raise RuntimeError("mcp process stdin is closed.")
    process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
    process.stdin.flush()


def read_response(process: subprocess.Popen[str], expected_id: int, *, timeout_seconds: float) -> dict[str, Any]:
    if process.stdout is None:
        raise RuntimeError("mcp process stdout is closed.")
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        line = process.stdout.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("id") == expected_id:
            return message
    stderr = ""
    if process.stderr is not None:
        try:
            stderr = process.stderr.read()[:1000]
        except OSError:
            stderr = ""
    raise TimeoutError(f"mcp server did not return response id {expected_id}. stderr={stderr}")


def terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
