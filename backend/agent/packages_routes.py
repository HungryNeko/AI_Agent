"""HTTP endpoints of the Libraries page: environments, installed libraries, installs (with a size preview) and the mirror.

These are the user's own actions, so they run at once; the agent's changes go through the approval dialog instead."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from tools.packages import config, envs, ops, pip, plan

router = APIRouter(prefix="/api/packages")


class EnvPayload(BaseModel):
    name: str
    system_site_packages: bool = True


class NamePayload(BaseModel):
    name: str


class RequirementsPayload(BaseModel):
    requirements: list[str] = []
    upgrade: bool = False


class NamesPayload(BaseModel):
    names: list[str] = []


class MirrorPayload(BaseModel):
    preset: str = ""
    index_url: str = ""
    extra_index_url: str = ""
    trusted_host: str = ""


def guarded(action):
    try:
        return action()
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def state() -> dict[str, Any]:
    return {
        "active": envs.active_name(),
        "environments": envs.list_envs(),
        "mirror": config.load()["mirror"],
        "presets": {key: value for key, value in config.PRESETS.items()},
    }


@router.get("")
def overview() -> dict[str, Any]:
    return state()


@router.post("/envs")
def create_env(payload: EnvPayload) -> dict[str, Any]:
    guarded(lambda: envs.create(payload.name, system_site_packages=payload.system_site_packages))
    return state()


@router.delete("/envs/{name}")
def delete_env(name: str) -> dict[str, Any]:
    guarded(lambda: envs.delete(name))
    return state()


@router.put("/active")
def use_env(payload: NamePayload) -> dict[str, Any]:
    guarded(lambda: envs.use(payload.name))
    return state()


@router.get("/envs/{name}/packages")
def installed(name: str) -> dict[str, Any]:
    target = guarded(lambda: envs.require(name))
    return {"env": target, "packages": guarded(lambda: pip.installed(target))}


@router.get("/envs/{name}/outdated")
def outdated(name: str) -> dict[str, Any]:
    target = guarded(lambda: envs.require(name))
    return {"env": target, "outdated": guarded(lambda: pip.outdated(target))}


@router.post("/envs/{name}/plan")
def preview(name: str, payload: RequirementsPayload) -> dict[str, Any]:
    target = guarded(lambda: envs.require_writable(name))
    return guarded(lambda: plan.install_plan(target, payload.requirements, upgrade=payload.upgrade))


@router.post("/envs/{name}/install")
def install(name: str, payload: RequirementsPayload) -> dict[str, Any]:
    target = guarded(lambda: envs.require_writable(name))
    result = guarded(lambda: pip.install(target, payload.requirements, upgrade=payload.upgrade))
    return {"ok": result["code"] == 0, "output": pip.summary(result)}


@router.post("/envs/{name}/uninstall")
def uninstall(name: str, payload: NamesPayload) -> dict[str, Any]:
    target = guarded(lambda: envs.require_writable(name))
    result = guarded(lambda: pip.uninstall(target, payload.names))
    return {"ok": result["code"] == 0, "output": pip.summary(result)}


@router.put("/mirror")
def set_mirror(payload: MirrorPayload) -> dict[str, Any]:
    guarded(lambda: ops.run({"kind": "setMirror", **payload.model_dump()}))
    return state()
