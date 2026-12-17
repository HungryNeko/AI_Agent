import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import time

import pytest

from agent import app_settings, search_service
from tools.app import settings_tool
from tools.settings import WebSearchSettings
from tools.web import search as web_search


SUPERVISOR = Path(__file__).resolve().parents[2] / "docker" / "searxng" / "supervisor.py"

# Stands in for SearXNG: a launcher whose child process is the one that listens, like the server and its workers.
FAKE_SERVICE = """
import subprocess, sys
worker = "import socket,sys,time\\nsock=socket.socket(); sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\\nsock.bind(('127.0.0.1', int(sys.argv[1]))); sock.listen()\\ntime.sleep(60)"
subprocess.Popen([sys.executable, "-c", worker, sys.argv[1]]).wait()
"""


@pytest.fixture
def switch_dir(tmp_path, monkeypatch):
    folder = tmp_path / "control"
    monkeypatch.setenv(search_service.CONTROL_ENV, str(folder))
    return folder


def switch_off():
    app_settings.patch_app_settings({"searxng": {"enabled": False}})


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


def test_switch_is_on_by_default_and_written_for_the_search_container(switch_dir):
    assert search_service.enabled() is True

    switch_off()
    written = switch_dir / "searxng"

    assert written.read_text() == "off"
    assert search_service.enabled() is False
    if os.name == "posix":  # the container reads it as another user
        assert stat.S_IMODE(written.stat().st_mode) == 0o644
        assert stat.S_IMODE(switch_dir.stat().st_mode) == 0o755

    app_settings.patch_app_settings({"searxng": {"enabled": True}})
    assert written.read_text() == "on"
    assert [path.name for path in switch_dir.iterdir()] == ["searxng"]


def test_saving_without_a_control_folder_writes_nothing_extra(tmp_path, monkeypatch):
    monkeypatch.delenv(search_service.CONTROL_ENV, raising=False)

    switch_off()

    assert search_service.enabled() is False


@pytest.mark.parametrize("value", ["false", "off", 0, 1, None, "true"])
def test_only_a_real_true_switches_it_on(value):
    saved = app_settings.patch_app_settings({"searxng": {"enabled": value}})

    assert saved["searxng"] == {"enabled": False}


def test_the_model_cannot_switch_it():
    switch_off()

    with pytest.raises(ValueError, match="only the user"):
        settings_tool.execute(settings_tool.SettingsRequest(action="update", patch={"searxng": {"enabled": True}}))
    replaced = settings_tool.execute(
        settings_tool.SettingsRequest(action="replace", settings={"searxng": {"enabled": True}})
    )

    assert json.loads(replaced)["settings"]["searxng"] == {"enabled": False}


def test_a_switched_off_service_is_not_asked(monkeypatch):
    switch_off()
    monkeypatch.setattr(web_search.httpx, "get", lambda *args, **kwargs: pytest.fail("asked a switched-off service"))

    with pytest.raises(RuntimeError, match="switched off"):
        web_search.search("q", WebSearchSettings(mode="tool", provider="searxng"))
    assert search_service.probe()["ok"] is False


def test_switched_off_falls_back_to_another_provider(monkeypatch):
    switch_off()
    monkeypatch.setattr(web_search, "duckduckgo_search", lambda query, settings: [{"title": "elsewhere"}])

    results = web_search.search("q", WebSearchSettings(mode="tool", provider="searxng", auto_switch=True))

    assert results == [{"title": "elsewhere"}]


def test_engines_that_do_not_answer_count_as_a_failure(monkeypatch):
    answer = {"results": [], "unresponsive_engines": [["bing", "timeout"]]}
    monkeypatch.setattr(web_search.httpx, "get", lambda *args, **kwargs: FakeResponse(answer))

    with pytest.raises(RuntimeError, match="bing"):
        web_search.searxng_search("q", WebSearchSettings(mode="tool", provider="searxng"))


def test_nothing_found_is_not_a_failure(monkeypatch):
    monkeypatch.setattr(web_search.httpx, "get", lambda *args, **kwargs: FakeResponse({"results": []}))

    assert web_search.searxng_search("q", WebSearchSettings(mode="tool", provider="searxng")) == []


def test_probe_reports_which_engines_answered(monkeypatch):
    answer = {
        "results": [{"title": "a", "engine": "bing"}, {"title": "b", "engine": "baidu"}],
        "unresponsive_engines": [["sogou", "CAPTCHA"]],
    }
    monkeypatch.setattr(web_search.httpx, "get", lambda *args, **kwargs: FakeResponse(answer))

    assert search_service.probe() == {
        "ok": True,
        "results": 2,
        "engines": ["baidu", "bing"],
        "unresponsive": ["sogou: CAPTCHA"],
    }


def test_status_finds_the_instance_from_the_query_url(monkeypatch, switch_dir):
    monkeypatch.setenv("SEARXNG_QUERY_URL", "http://search:8080/search?q=<query>&format=json")
    asked = []
    monkeypatch.setattr(search_service.httpx, "get", lambda url, **kwargs: asked.append(url) or FakeResponse({}))

    state = search_service.status()

    assert asked == ["http://search:8080/healthz"]
    assert state == {"enabled": True, "running": True, "stops_program": True, "url": "http://search:8080"}


def listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def wait_for(condition, seconds: float = 8.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_supervisor_runs_the_program_only_while_switched_on(tmp_path):
    switch = tmp_path / "searxng"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {
        **os.environ,
        "SEARCH_SWITCH_FILE": str(switch),
        "SEARCH_SWITCH_POLL_SECONDS": "0.05",
        "SEARCH_STOP_GRACE_SECONDS": "1",
    }
    supervisor = subprocess.Popen([sys.executable, str(SUPERVISOR), sys.executable, "-c", FAKE_SERVICE, str(port)], env=env)
    try:
        time.sleep(0.5)
        assert not listening(port), "no switch file must mean off"

        switch.write_text("on")
        assert wait_for(lambda: listening(port))

        switch.write_text("off")
        assert wait_for(lambda: not listening(port)), "the worker process outlived the switch"

        switch.write_text("on")
        assert wait_for(lambda: listening(port))

        supervisor.send_signal(signal.SIGTERM)  # the container being stopped takes the program with it
        supervisor.wait(8)
        assert wait_for(lambda: not listening(port))
    finally:
        if supervisor.poll() is None:
            supervisor.terminate()
            supervisor.wait(8)
