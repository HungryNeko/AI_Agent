"""The `shell` tool: run one command line, like a terminal, for installing packages, git, builds and system checks.

It runs at the current security level like `python` does: not at L1, as the unprivileged user at L2, as the backend
itself at L3 (in Docker: root inside the container). Each call is a new process, so `cd` and exported variables do not
carry over, but the working directory is the conversation's persistent workspace folder.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent import layout
from tools import security
from tools.code import procs
from tools.code import python as python_tool
from tools.packages import config, envs
from tools.settings import PythonSettings

DEFAULT_TIMEOUT = 60.0
MAX_TIMEOUT = 900.0
# Commands that can only destroy the machine, never help a task. Everything else is the model's to run.
CATASTROPHIC = re.compile(
    r"(\brm\s+(-\S+\s+)*-\S*[rRfF]\S*\s+(-\S+\s+)*(/|~|\$HOME|/\*|\*)(\s|$)"
    r"|\bmkfs(\.\w+)?\b|\bdd\b[^\n]*\bof=/dev/|:\(\)\s*\{|\b(shutdown|reboot|halt|poweroff)\b"
    r"|>\s*/dev/(sd|nvme|vd|hd)|\b(chmod|chown)\s+-R\s+\S+\s+/(\s|$))",
    re.IGNORECASE,
)
PASS_THROUGH_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "LANG", "LC_ALL")


@dataclass(frozen=True)
class ShellRequest:
    command: str
    timeout: float = DEFAULT_TIMEOUT


def parse(arguments: dict[str, Any]) -> ShellRequest:
    command = str(arguments.get("command") or "").strip()
    if not command:
        raise ValueError("shell requires a command.")
    try:
        timeout = float(arguments.get("timeoutSeconds") or DEFAULT_TIMEOUT)
    except (TypeError, ValueError) as exc:
        raise ValueError("shell timeoutSeconds must be a number.") from exc
    return ShellRequest(command, min(max(timeout, 1.0), MAX_TIMEOUT))


def check(command: str) -> None:
    if CATASTROPHIC.search(command):
        raise ValueError("shell command blocked: it would wipe the system or a disk.")


def command_line(command: str) -> list[str]:
    if os.name == "nt":
        return ["cmd", "/c", command]
    return [shutil.which("bash") or "sh", "-c", command]


def build_env(run_dir: Path, workspace: Path, *, unprivileged: bool) -> dict[str, str]:
    """A small environment: the backend's secrets (API keys in its environment) are not handed to commands."""

    env = python_tool.build_child_env(run_dir, workspace, None, unprivileged=unprivileged)
    for key in PASS_THROUGH_ENV:
        if os.environ.get(key):
            env[key] = os.environ[key]
    if not unprivileged and os.environ.get("HOME"):
        env["HOME"] = os.environ["HOME"]  # git, pip and conda keep their settings there
    # The chosen Python environment comes first on PATH, so `python` and `pip` in a command are its own, and the chosen mirror.
    name = envs.active_name()
    if name != config.SYSTEM:
        env["PATH"] = str(envs.bin_dir(name)) + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = str(envs.env_dir(name))
    env.update(config.index_env())
    return env


def run(request: ShellRequest, settings: PythonSettings, *, workspace_key: str) -> dict[str, Any]:
    check(request.command)
    launch = security.code_launch_options()  # L1 refuses; L2 the unprivileged user; L3 the backend itself
    run_dir = python_tool.make_run_dir(settings)
    workspace = python_tool.make_workspace(settings, workspace_key or "shell")
    if launch:
        security.hand_over(run_dir, workspace)
    try:
        completed = procs.run_tracked(
            command_line(request.command),
            cwd=str(workspace),
            env=build_env(run_dir, workspace, unprivileged=bool(launch)),
            timeout=request.timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
            **launch,
        )
    except subprocess.TimeoutExpired:
        return {"timed_out": True, "timeout": request.timeout, "cwd": str(workspace)}
    limit = settings.max_output_chars
    return {
        "exit_code": completed.returncode,
        "stdout": python_tool.trim_output(completed.stdout, limit),
        "stderr": python_tool.trim_output(completed.stderr, limit),
        "cwd": layout.relative_to_project(workspace),
    }


def format_result(result: dict[str, Any]) -> str:
    if result.get("timed_out"):
        return f'toolError: "shell command timed out after {result["timeout"]:g} seconds (raise timeoutSeconds, up to {MAX_TIMEOUT:g}, or run it in the background)."'
    lines = ["shellResult:", f"exitCode: {result['exit_code']}", f"cwd: {result['cwd']}"]
    for name in ("stdout", "stderr"):
        text = str(result.get(name) or "").strip()
        if text:
            lines.append(f"{name}:\n{text}")
    return "\n".join(lines)
