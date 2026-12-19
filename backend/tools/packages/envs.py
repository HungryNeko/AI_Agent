"""Python environments: the backend's own (read-only here) and virtual environments created under `user_data/envs/`."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from agent import layout
from tools import security
from tools.packages import config

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
CREATE_TIMEOUT = 300


def root() -> Path:
    return layout.RUNTIME_ROOT / "user_data" / "envs"


def env_dir(name: str) -> Path:
    return root() / name


def bin_dir(name: str) -> Path:
    if name == config.SYSTEM:
        return Path(sys.executable).parent
    return env_dir(name) / ("Scripts" if os.name == "nt" else "bin")


def interpreter(name: str) -> Path:
    if name == config.SYSTEM:
        return Path(sys.executable)
    return bin_dir(name) / ("python.exe" if os.name == "nt" else "python")


def exists(name: str) -> bool:
    return name == config.SYSTEM or interpreter(name).is_file()


def check_name(name: str) -> str:
    clean = str(name or "").strip()
    if clean == config.SYSTEM or not NAME_RE.fullmatch(clean):
        raise ValueError("environment names are 1-40 letters, digits, - or _, and not 'system'.")
    return clean


def require(name: str) -> str:
    clean = str(name or "").strip() or active_name()
    if not exists(clean):
        raise ValueError(f"environment not found: {clean}")
    return clean


def require_writable(name: str) -> str:
    clean = require(name)
    if clean == config.SYSTEM:
        raise ValueError("the system environment (the one the backend runs on) cannot be changed here: create an environment first.")
    return clean


def active_name() -> str:
    name = config.load()["active_env"]
    return name if exists(name) else config.SYSTEM


def active_interpreter() -> Path:
    return interpreter(active_name())


def describe(name: str) -> dict[str, Any]:
    if name == config.SYSTEM:
        return {"name": name, "kind": "system", "python": sys.version.split()[0], "system_site_packages": False, "path": str(Path(sys.executable).parent)}
    version, shares = "", False
    try:
        for line in (env_dir(name) / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "version":
                version = value.strip()
            if key.strip() == "include-system-site-packages":
                shares = value.strip().lower() == "true"
    except OSError:
        pass
    return {"name": name, "kind": "venv", "python": version, "system_site_packages": shares, "path": str(env_dir(name))}


def list_envs() -> list[dict[str, Any]]:
    names = [config.SYSTEM]
    if root().is_dir():
        names += sorted(entry.name for entry in root().iterdir() if entry.is_dir() and exists(entry.name))
    active = active_name()
    return [{**describe(name), "active": name == active} for name in names]


def create(name: str, *, system_site_packages: bool = True) -> dict[str, Any]:
    """A new virtual environment. By default it also sees the libraries of the backend's own environment, which the
    built-in helpers (saved parameters, maps) need."""

    security.require_tool("packages")
    clean = check_name(name)
    if env_dir(clean).exists():
        raise ValueError(f"environment already exists: {clean}")
    root().mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "venv", *(["--system-site-packages"] if system_site_packages else []), str(env_dir(clean))]
    done = subprocess.run(command, capture_output=True, text=True, timeout=CREATE_TIMEOUT, check=False)
    if done.returncode != 0:
        shutil.rmtree(env_dir(clean), ignore_errors=True)
        raise ValueError(f"could not create the environment: {(done.stderr or done.stdout).strip()[-400:]}")
    security.hand_over(env_dir(clean))
    return describe(clean)


def delete(name: str) -> None:
    clean = check_name(name)
    target = env_dir(clean).resolve()
    if not target.is_dir() or root().resolve() not in target.parents:
        raise ValueError(f"environment not found: {clean}")
    shutil.rmtree(target)
    if config.load()["active_env"] == clean:
        config.set_active(config.SYSTEM)


def use(name: str) -> None:
    clean = require(name)
    config.set_active(clean)
