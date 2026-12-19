"""The changes the packages tool can make, each as a small dict (an "operation") that is shown to the user first and run
only after approval. `prepare` builds the operation (for installs it measures the download), `run` does it."""

from __future__ import annotations

import json
from typing import Any

from tools.packages import config, envs, pip, plan

READS = {"envs", "list", "outdated", "mirror", "plan"}
WRITES = {"install", "upgrade", "uninstall", "createEnv", "deleteEnv", "useEnv", "setMirror"}
ALWAYS_ASK = {"deleteEnv", "setMirror"}  # even after "allow for this conversation": they destroy data or redirect every install


def read(action: str, *, env: str = "", requirements: list[str] | None = None) -> str:
    if action == "envs":
        return json.dumps({"active": envs.active_name(), "environments": envs.list_envs()}, ensure_ascii=False, indent=2)
    if action == "mirror":
        return json.dumps({**config.load()["mirror"], "presets": {key: value["index_url"] or "(official)" for key, value in config.PRESETS.items()}}, ensure_ascii=False, indent=2)
    name = envs.require(env)
    if action == "list":
        items = pip.installed(name)
        return json.dumps({"env": name, "count": len(items), "packages": [f"{item['name']}=={item['version']}" for item in items]}, ensure_ascii=False)
    if action == "outdated":
        return json.dumps({"env": name, "outdated": [f"{item['name']} {item['version']} -> {item['latest_version']}" for item in pip.outdated(name)]}, ensure_ascii=False)
    return plan.describe(plan.install_plan(name, requirements or []))  # "plan": what an install would fetch, nothing changes


def prepare(action: str, *, env: str = "", requirements: list[str] | None = None, names: list[str] | None = None, name: str = "",
            system_site_packages: bool = True, preset: str = "", index_url: str = "", extra_index_url: str = "", trusted_host: str = "") -> dict[str, Any]:
    """Validate a change and describe it. Nothing is changed yet."""

    if action in {"install", "upgrade"}:
        target = envs.require_writable(env)
        wanted = list(requirements or names or [])
        measured = plan.install_plan(target, wanted, upgrade=action == "upgrade")
        verb = "Upgrade" if action == "upgrade" else "Install"
        listing = ", ".join(f"{item['name']} {item['version']}" for item in measured["packages"][:6]) + ("…" if len(measured["packages"]) > 6 else "")
        return {"kind": action, "env": target, "requirements": measured["requirements"], "nothing_to_do": measured["nothing_to_do"], "total_bytes": measured["total_bytes"],
                "summary": f"{verb} {len(measured['packages'])} package(s) in '{target}': {listing}", "details": plan.describe(measured), "risk": "medium"}
    if action == "uninstall":
        target = envs.require_writable(env)
        listed = pip.check_names(list(names or requirements or []))
        return {"kind": "uninstall", "env": target, "names": listed, "summary": f"Uninstall from '{target}': {', '.join(listed)}", "details": "Removes these packages from the environment.", "risk": "medium"}
    if action == "createEnv":
        clean = envs.check_name(name)
        shared = "it also sees the libraries of the backend's own environment" if system_site_packages else "it starts empty (built-in helpers that need numpy or pandas will not work in it)"
        return {"kind": "createEnv", "name": clean, "system_site_packages": system_site_packages, "summary": f"Create the virtual environment '{clean}'", "details": f"A new Python environment under user_data/envs/{clean}; {shared}.", "risk": "low"}
    if action == "deleteEnv":
        clean = envs.check_name(name)
        return {"kind": "deleteEnv", "name": clean, "summary": f"Delete the environment '{clean}'", "details": "Removes the environment folder and every package installed in it.", "risk": "high"}
    if action == "useEnv":
        clean = envs.require(name)
        return {"kind": "useEnv", "name": clean, "summary": f"Run python and shell in the environment '{clean}'", "details": "Python code and shell commands use this environment from now on (for every conversation).", "risk": "low"}
    if action == "setMirror":
        chosen = preset or "custom"
        url = config.PRESETS[preset]["index_url"] if preset in config.PRESETS else config.clean_url(index_url, what="index_url")
        return {"kind": "setMirror", "preset": preset, "index_url": index_url, "extra_index_url": extra_index_url, "trusted_host": trusted_host,
                "summary": f"Use the package mirror '{chosen}'", "details": f"All installs will come from `{url or 'the official PyPI'}`. Whoever runs the index decides what code is installed.", "risk": "high"}
    raise ValueError(f"unknown packages action: {action}")


def run(op: dict[str, Any]) -> str:
    """Do an approved operation; returns the text the model reads."""

    kind = op["kind"]
    if kind in {"install", "upgrade"}:
        return "packagesResult: " + pip.summary(pip.install(op["env"], op["requirements"], upgrade=kind == "upgrade"))
    if kind == "uninstall":
        return "packagesResult: " + pip.summary(pip.uninstall(op["env"], op["names"]))
    if kind == "createEnv":
        info = envs.create(op["name"], system_site_packages=bool(op.get("system_site_packages", True)))
        return f"packagesResult: created environment {info['name']} (Python {info['python']})."
    if kind == "deleteEnv":
        envs.delete(op["name"])
        return f"packagesResult: deleted environment {op['name']}."
    if kind == "useEnv":
        envs.use(op["name"])
        return f"packagesResult: python and shell now run in {op['name']}."
    if kind == "setMirror":
        mirror = config.set_mirror(op.get("preset", ""), op.get("index_url", ""), op.get("extra_index_url", ""), op.get("trusted_host", ""))
        return f"packagesResult: package mirror is now {mirror['preset']} ({mirror['index_url'] or 'official PyPI'})."
    raise ValueError(f"unknown operation: {kind}")
