"""Which environment Python code runs in and which package index pip uses (one small JSON file, `user_data/packages.json`)."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlparse

from agent import layout
from agent.atomic import write_text_atomic

SYSTEM = "system"  # the interpreter the backend itself runs on
PRESETS = {
    "pypi": {"label": "PyPI (official)", "index_url": ""},
    "tsinghua": {"label": "Tsinghua", "index_url": "https://pypi.tuna.tsinghua.edu.cn/simple"},
    "aliyun": {"label": "Aliyun", "index_url": "https://mirrors.aliyun.com/pypi/simple/"},
    "ustc": {"label": "USTC", "index_url": "https://pypi.mirrors.ustc.edu.cn/simple/"},
    "tencent": {"label": "Tencent", "index_url": "https://mirrors.cloud.tencent.com/pypi/simple"},
    "huawei": {"label": "Huawei", "index_url": "https://repo.huaweicloud.com/repository/pypi/simple"},
}
HOST_RE = re.compile(r"[A-Za-z0-9.-]{1,253}(:\d{1,5})?")


def path():
    return layout.RUNTIME_ROOT / "user_data" / "packages.json"


def load() -> dict[str, Any]:
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    mirror = data.get("mirror") if isinstance(data.get("mirror"), dict) else {}
    return {
        "active_env": str(data.get("active_env") or SYSTEM),
        "mirror": {
            "preset": str(mirror.get("preset") or "pypi"),
            "index_url": str(mirror.get("index_url") or ""),
            "extra_index_url": str(mirror.get("extra_index_url") or ""),
            "trusted_host": str(mirror.get("trusted_host") or ""),
        },
    }


def save(data: dict[str, Any]) -> None:
    write_text_atomic(path(), json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def set_active(name: str) -> None:
    data = load()
    data["active_env"] = name
    save(data)


def clean_url(value: str, *, what: str) -> str:
    url = value.strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or any(char.isspace() for char in url):
        raise ValueError(f"{what} must be an http(s) URL without spaces.")
    return url


def set_mirror(preset: str = "", index_url: str = "", extra_index_url: str = "", trusted_host: str = "") -> dict[str, str]:
    """Choose a preset, or a custom index (preset "custom" or any index_url)."""

    if preset and preset != "custom" and preset not in PRESETS:
        raise ValueError(f"mirror preset must be one of: {', '.join([*PRESETS, 'custom'])}.")
    if preset in PRESETS:
        mirror = {"preset": preset, "index_url": PRESETS[preset]["index_url"], "extra_index_url": "", "trusted_host": ""}
    else:
        url = clean_url(index_url, what="index_url")
        if not url:
            raise ValueError("a custom mirror needs index_url.")
        mirror = {
            "preset": "custom",
            "index_url": url,
            "extra_index_url": clean_url(extra_index_url, what="extra_index_url"),
            "trusted_host": trusted_host.strip(),
        }
    if mirror["trusted_host"] and not HOST_RE.fullmatch(mirror["trusted_host"]):
        raise ValueError("trusted_host must be a host name.")
    data = load()
    data["mirror"] = mirror
    save(data)
    return mirror


def index_args() -> list[str]:
    """pip options for the chosen mirror (nothing for the official index: pip's own configuration applies)."""

    mirror = load()["mirror"]
    args: list[str] = []
    if mirror["index_url"]:
        args += ["--index-url", mirror["index_url"]]
    if mirror["extra_index_url"]:
        args += ["--extra-index-url", mirror["extra_index_url"]]
    if mirror["trusted_host"]:
        args += ["--trusted-host", mirror["trusted_host"]]
    return args


def index_env() -> dict[str, str]:
    """The same mirror as environment variables, for pip run from the shell tool."""

    mirror = load()["mirror"]
    env = {}
    if mirror["index_url"]:
        env["PIP_INDEX_URL"] = mirror["index_url"]
    if mirror["extra_index_url"]:
        env["PIP_EXTRA_INDEX_URL"] = mirror["extra_index_url"]
    if mirror["trusted_host"]:
        env["PIP_TRUSTED_HOST"] = mirror["trusted_host"]
    return env
