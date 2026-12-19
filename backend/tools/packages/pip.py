"""Running pip in one environment, at the current security level (not L1; the unprivileged user at L2)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from tools import security
from tools.code import procs
from tools.packages import config, envs

REQUIREMENT_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,\- ]+\])?"
    r"(\s*(===|==|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9.*+!_-]+(\s*,\s*(===|==|~=|!=|<=|>=|<|>)\s*[A-Za-z0-9.*+!_-]+)*)?"
)
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
MAX_ITEMS = 30
INSTALL_TIMEOUT = 900
QUICK_TIMEOUT = 120


def check_requirements(items: list[str]) -> list[str]:
    """Plain requirement specifiers only (`numpy`, `pandas>=2`, `rich[jupyter]==13.7`): no URLs, paths or pip options."""

    clean = [str(item).strip() for item in items if str(item).strip()]
    if not clean:
        raise ValueError("name at least one package.")
    if len(clean) > MAX_ITEMS:
        raise ValueError(f"at most {MAX_ITEMS} packages at a time.")
    for item in clean:
        if not REQUIREMENT_RE.fullmatch(item):
            raise ValueError(f"not a package requirement (use a name with an optional version such as 'pandas>=2'): {item[:60]}")
    return clean


def check_names(items: list[str]) -> list[str]:
    clean = [str(item).strip() for item in items if str(item).strip()]
    if not clean or len(clean) > MAX_ITEMS or not all(NAME_RE.fullmatch(item) for item in clean):
        raise ValueError("give plain package names.")
    return clean


def child_env(env_name: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in ("SYSTEMROOT", "WINDIR", "PATH", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    env.update({"PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1", "PYTHONUTF8": "1"})
    if env_name != config.SYSTEM:
        env["PIP_CACHE_DIR"] = str(envs.env_dir(env_name) / ".pip-cache")
        env["HOME"] = str(envs.env_dir(env_name))
    return env


def run(env_name: str, args: list[str], *, timeout: float = QUICK_TIMEOUT, mirror: bool = False) -> dict[str, Any]:
    """`python -m pip <args>` in the environment. Returns {code, stdout, stderr}; a timeout is an error message."""

    launch = security.code_launch_options()  # L1 refuses, L2 the unprivileged user, L3 the backend itself
    if launch and env_name != config.SYSTEM:
        security.hand_over(envs.env_dir(env_name))
    command = [str(envs.interpreter(env_name)), "-m", "pip", *args, *(config.index_args() if mirror else [])]
    try:
        done = procs.run_tracked(command, timeout=timeout, env=child_env(env_name), text=True, encoding="utf-8", errors="replace", **launch)
    except Exception as exc:  # noqa: BLE001 - a timeout or a missing interpreter is reported, not raised
        return {"code": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}
    return {"code": done.returncode, "stdout": done.stdout or "", "stderr": done.stderr or ""}


def tail(text: str, limit: int = 1500) -> str:
    return text.strip()[-limit:]


def installed(env_name: str) -> list[dict[str, str]]:
    result = run(env_name, ["list", "--format=json"])
    if result["code"] != 0:
        raise ValueError(f"pip list failed: {tail(result['stderr'])}")
    return sorted(json.loads(result["stdout"] or "[]"), key=lambda item: item["name"].lower())


def outdated(env_name: str) -> list[dict[str, str]]:
    result = run(env_name, ["list", "--outdated", "--format=json"], timeout=INSTALL_TIMEOUT, mirror=True)
    if result["code"] != 0:
        raise ValueError(f"pip list --outdated failed: {tail(result['stderr'])}")
    return sorted(json.loads(result["stdout"] or "[]"), key=lambda item: item["name"].lower())


def install(env_name: str, requirements: list[str], *, upgrade: bool = False) -> dict[str, Any]:
    envs.require_writable(env_name)
    args = ["install", *(["--upgrade"] if upgrade else []), *check_requirements(requirements)]
    return run(env_name, args, timeout=INSTALL_TIMEOUT, mirror=True)


def uninstall(env_name: str, names: list[str]) -> dict[str, Any]:
    envs.require_writable(env_name)
    return run(env_name, ["uninstall", "-y", *check_names(names)], timeout=INSTALL_TIMEOUT)


def summary(result: dict[str, Any]) -> str:
    """The last lines of pip's output, or the error."""

    body = result["stdout"] if result["code"] == 0 else (result["stderr"] or result["stdout"])
    return ("ok: " if result["code"] == 0 else f"failed (exit {result['code']}): ") + tail(body, 800)
