"""The self-hosted search service (SearXNG): its on/off switch and what it is doing right now.

In the Docker deployment the switch is a file that the search container watches: "off" stops the SearXNG program
there (docker/searxng/supervisor.py). Where no such file is configured, "off" only stops the backend using it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx

CONTROL_ENV = "AI_AGENT_SEARCH_CONTROL_DIR"
SWITCH_NAME = "searxng"


def enabled() -> bool:
    """Whether the user has SearXNG switched on. Unreadable settings count as off."""

    from agent.app_settings import load_app_settings

    try:
        return load_app_settings()["searxng"]["enabled"]
    except (OSError, ValueError, KeyError):
        return False


def write_switch(on: bool) -> None:
    """Tell the search container to run or stop SearXNG. Does nothing outside the Docker deployment."""

    folder = os.getenv(CONTROL_ENV)
    if not folder:
        return
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{SWITCH_NAME}.{uuid4().hex}.tmp"
    try:
        temporary.write_text("on" if on else "off", encoding="utf-8")
        # The search container runs as another user: it must be able to read this, and only read it.
        os.chmod(directory, 0o755)
        os.chmod(temporary, 0o644)
        os.replace(temporary, directory / SWITCH_NAME)
    finally:
        temporary.unlink(missing_ok=True)


def base_url() -> str:
    """Where the instance is: taken from SEARXNG_QUERY_URL when set, as the search itself does."""

    from tools.web.search import load_tool_env

    load_tool_env()
    query_url = os.getenv("SEARXNG_QUERY_URL")
    if not query_url:
        return "http://localhost:8080"
    parts = urlsplit(query_url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path.removesuffix("/search").rstrip("/"), "", ""))


def status() -> dict[str, Any]:
    url = base_url()
    try:
        running = httpx.get(f"{url}/healthz", timeout=2.0).status_code == 200
    except (httpx.HTTPError, httpx.InvalidURL):
        running = False
    return {"enabled": enabled(), "running": running, "stops_program": bool(os.getenv(CONTROL_ENV)), "url": url}


def probe(query: str = "open source") -> dict[str, Any]:
    """One real search, to show which engines answer from where this is deployed."""

    from tools.settings import WebSearchSettings
    from tools.web.search import searxng_query

    settings = WebSearchSettings(mode="tool", provider="searxng", base_url=base_url(), timeout_seconds=15.0)
    try:
        data = searxng_query(query, settings)
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        return {"ok": False, "error": str(exc) or type(exc).__name__}
    results = data.get("results") or []
    return {
        "ok": bool(results),
        "results": len(results),
        "engines": sorted({str(item["engine"]) for item in results if isinstance(item, dict) and item.get("engine")}),
        "unresponsive": [": ".join(map(str, item)) for item in data.get("unresponsive_engines") or []],
    }
