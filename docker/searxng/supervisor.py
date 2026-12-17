"""Run SearXNG only while the switch file says "on"; otherwise keep its program stopped.

The backend writes the file from the Settings page; this container mounts it read-only. With the program stopped
nothing listens and nothing goes out to the internet. A missing or unreadable file counts as "off".
"""

from __future__ import annotations

import os
import secrets
import signal
import subprocess
import sys
import time

SWITCH_FILE = os.environ.get("SEARCH_SWITCH_FILE", "/control/searxng")
POLL_SECONDS = float(os.environ.get("SEARCH_SWITCH_POLL_SECONDS", "1"))
GRACE_SECONDS = float(os.environ.get("SEARCH_STOP_GRACE_SECONDS", "5"))
RESTART_DELAY_SECONDS = float(os.environ.get("SEARCH_RESTART_DELAY_SECONDS", "10"))
DEFAULT_COMMAND = ["/usr/local/searxng/entrypoint.sh"]


def wanted() -> bool:
    try:
        with open(SWITCH_FILE, encoding="utf-8") as handle:
            return handle.read(16).strip() == "on"
    except (OSError, UnicodeDecodeError):
        return False


def signal_group(group: int, number: int) -> None:
    try:
        os.killpg(group, number)
    except (ProcessLookupError, PermissionError):
        pass


def stop(child: subprocess.Popen) -> None:
    signal_group(child.pid, signal.SIGTERM)
    try:
        child.wait(GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    signal_group(child.pid, signal.SIGKILL)  # workers that outlived the process that started them, too
    child.wait()


def say(message: str) -> None:
    print(f"[search-switch] {message}", flush=True)


def main(command: list[str]) -> None:
    os.environ.setdefault("SEARXNG_SECRET", secrets.token_hex(32))  # SearXNG refuses to start on its placeholder
    leaving: list[int] = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: leaving.append(1))

    child: subprocess.Popen | None = None
    not_before = 0.0
    say("waiting for the switch")
    while not leaving:
        if child is not None and child.poll() is not None:
            say(f"search exited by itself (code {child.returncode})")
            signal_group(child.pid, signal.SIGKILL)
            child = None
            not_before = time.monotonic() + RESTART_DELAY_SECONDS
        on = wanted()
        if on and child is None and time.monotonic() >= not_before:
            child = subprocess.Popen(command, start_new_session=True)
            say("on: search started")
        elif not on and child is not None:
            stop(child)
            child = None
            say("off: search stopped")
        time.sleep(POLL_SECONDS)
    if child is not None:
        stop(child)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_COMMAND)
