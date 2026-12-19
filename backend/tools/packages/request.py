"""The `packages` tool: look at Python environments and libraries (at once) and change them (after the user approves)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tools.packages import ops

ACTIONS = tuple(sorted(ops.READS | ops.WRITES))
PAUSE_NOTE = (
    "packagesPending: the user is asked to approve this change (they see what would be installed and how big it is). "
    "If they approve, the system makes the change exactly as shown and reports the result in the approvalResponse; "
    "do not repeat the call."
)


@dataclass(frozen=True)
class PackagesRequest:
    action: str
    env: str = ""
    requirements: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    name: str = ""
    system_site_packages: bool = True
    preset: str = ""
    index_url: str = ""
    extra_index_url: str = ""
    trusted_host: str = ""

    @property
    def writes(self) -> bool:
        return self.action in ops.WRITES


def strings(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [part for part in value.replace(",", "\n").splitlines()]
    return tuple(str(item).strip() for item in (value or []) if str(item).strip())


def parse(arguments: dict[str, Any]) -> PackagesRequest:
    action = str(arguments.get("action") or "").strip()
    if action not in ACTIONS:
        raise ValueError(f"packages action must be one of: {', '.join(ACTIONS)}.")
    return PackagesRequest(
        action=action,
        env=str(arguments.get("env") or "").strip(),
        requirements=strings(arguments.get("packages")),
        names=strings(arguments.get("packages")),
        name=str(arguments.get("name") or "").strip(),
        system_site_packages=bool(arguments.get("systemSitePackages", True)),
        preset=str(arguments.get("preset") or "").strip(),
        index_url=str(arguments.get("indexUrl") or "").strip(),
        extra_index_url=str(arguments.get("extraIndexUrl") or "").strip(),
        trusted_host=str(arguments.get("trustedHost") or "").strip(),
    )


def handle(request: PackagesRequest, *, allow_all: bool, writable: bool) -> tuple[str, dict[str, Any] | None]:
    """(text for the model, the operation waiting for approval or None)."""

    if not request.writes:
        return "packagesResult:\n" + ops.read(request.action, env=request.env, requirements=list(request.requirements)), None
    if not writable:
        raise ValueError("libraries can only be changed in a turn the user started, not by sub-agents, automations or wake-ups.")
    op = ops.prepare(
        request.action,
        env=request.env,
        requirements=list(request.requirements),
        names=list(request.names),
        name=request.name,
        system_site_packages=request.system_site_packages,
        preset=request.preset,
        index_url=request.index_url,
        extra_index_url=request.extra_index_url,
        trusted_host=request.trusted_host,
    )
    if op.get("nothing_to_do"):
        return "packagesResult: everything requested is already installed.", None
    if allow_all and op["kind"] not in ops.ALWAYS_ASK:
        return ops.run(op), None  # the user allowed library changes for this conversation
    return PAUSE_NOTE, op


def schema_properties() -> dict[str, Any]:
    return {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "env": {"type": "string", "description": "Environment name (default: the active one). 'system' is the backend's own and cannot be changed."},
        "packages": {"type": "array", "items": {"type": "string"}, "description": "install/upgrade/uninstall/plan: package names, install and plan accept versions such as 'pandas>=2'."},
        "name": {"type": "string", "description": "createEnv / deleteEnv / useEnv: environment name."},
        "systemSitePackages": {"type": "boolean", "description": "createEnv: also see the backend's own libraries (default true; needed by built-in numpy/pandas helpers)."},
        "preset": {"type": "string", "description": "setMirror: pypi, tsinghua, aliyun, ustc, tencent or huawei."},
        "indexUrl": {"type": "string", "description": "setMirror: a custom index URL instead of a preset."},
        "extraIndexUrl": {"type": "string"},
        "trustedHost": {"type": "string"},
    }
