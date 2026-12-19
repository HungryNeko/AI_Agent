"""What an install would do, before it is done: the packages pip would fetch and how big the download is."""

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from tools.packages import pip

HEAD_TIMEOUT = 8.0
INSTALLED_FACTOR = 3  # an installed wheel takes roughly three times its download (unpacked, compiled files, metadata)


def size_of(url: str) -> int | None:
    """Bytes of a download from its headers (HEAD, or a one-byte range request)."""

    try:
        with httpx.Client(follow_redirects=True, timeout=HEAD_TIMEOUT) as client:
            head = client.head(url)
            if head.status_code < 400 and head.headers.get("content-length", "").isdigit():
                return int(head.headers["content-length"])
            probe = client.get(url, headers={"Range": "bytes=0-0"})
            total = probe.headers.get("content-range", "").rpartition("/")[2]
            return int(total) if total.isdigit() else None
    except (httpx.HTTPError, ValueError):
        return None


def sizes(urls: list[str]) -> dict[str, int | None]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(urls, pool.map(size_of, urls)))


def packages_of(report: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for item in report.get("install") or []:
        meta = item.get("metadata") or {}
        url = str((item.get("download_info") or {}).get("url") or "")
        found.append({"name": str(meta.get("name") or ""), "version": str(meta.get("version") or ""), "url": url, "requested": bool(item.get("requested"))})
    return found


def format_size(size: int | None) -> str:
    if size is None:
        return "unknown"
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.2f} GB"


def install_plan(env_name: str, requirements: list[str], *, upgrade: bool = False) -> dict[str, Any]:
    """Resolve the requirements without installing (pip --dry-run) and measure the downloads."""

    wanted = pip.check_requirements(requirements)
    with tempfile.TemporaryDirectory() as folder:
        report_path = Path(folder) / "report.json"
        result = pip.run(
            env_name,
            ["install", "--dry-run", "--quiet", "--report", str(report_path), *(["--upgrade"] if upgrade else []), *wanted],
            timeout=pip.INSTALL_TIMEOUT,
            mirror=True,
        )
        if result["code"] != 0:
            raise ValueError(f"pip could not resolve this: {pip.tail(result['stderr'] or result['stdout'])}")
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("pip did not produce an install report (pip 22.2 or newer is needed).") from exc
    packages = packages_of(report)
    measured = sizes([item["url"] for item in packages if item["url"]])
    for item in packages:
        item["size"] = measured.get(item["url"])
        item["host"] = urlparse(item["url"]).hostname or ""
        item.pop("url")
    known = [item["size"] for item in packages if item["size"] is not None]
    total = sum(known)
    return {
        "env": env_name,
        "requirements": wanted,
        "upgrade": upgrade,
        "packages": packages,
        "total_bytes": total,
        "installed_bytes": total * INSTALLED_FACTOR,
        "unknown": len(packages) - len(known),
        "nothing_to_do": not packages,
    }


def describe(plan: dict[str, Any]) -> str:
    """The plan as Markdown for an approval dialog or a tool result."""

    if plan["nothing_to_do"]:
        return "Everything requested is already installed."
    rows = "\n".join(
        f"| {item['name']} {item['version']}{'' if item['requested'] else ' (dependency)'} | {format_size(item['size'])} |" for item in plan["packages"]
    )
    unknown = f", {plan['unknown']} of unknown size" if plan["unknown"] else ""
    return (
        f"| Package | Download |\n| --- | --- |\n{rows}\n\n"
        f"**Estimated download {format_size(plan['total_bytes'])}{unknown}; about {format_size(plan['installed_bytes'])} on disk once installed.**"
    )
