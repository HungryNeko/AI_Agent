"""HTTP endpoints for looking at and editing the agent's memory (the Memory part of the Data page)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from tools.memory import core, maintain, records

router = APIRouter(prefix="/api/memory")


class CorePayload(BaseModel):
    text: str


class RestorePayload(BaseModel):
    version: int


class MemoryPayload(BaseModel):
    content: str | None = None
    description: str | None = None
    type: str | None = None
    importance: int | None = None
    confidence: int | None = None
    status: str | None = None
    event_time: str | None = None


def fields_of(payload: MemoryPayload) -> dict[str, Any]:
    return {key: value for key, value in payload.model_dump().items() if value is not None}


def failing(action):
    try:
        return action()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("")
def overview(status: str = Query("active"), type: str = Query(""), limit: int = Query(200, ge=1, le=1000)) -> dict[str, Any]:
    found = records.listing(status=status, type=type or None, limit=limit)
    return {"core": core.read(), "memories": [memory.public() for memory in found], "since_maintenance": records.counter()}


@router.put("/core")
def write_core(payload: CorePayload) -> dict[str, Any]:
    return failing(lambda: core.write(payload.text, by="user"))


@router.get("/core/history")
def core_history() -> dict[str, Any]:
    return {"versions": core.history()}


@router.post("/core/restore")
def restore_core(payload: RestorePayload) -> dict[str, Any]:
    return failing(lambda: core.restore(payload.version, by="user"))


@router.post("/items")
def create_item(payload: MemoryPayload) -> dict[str, Any]:
    fields = fields_of(payload)
    content = fields.pop("content", "")
    memory, created = failing(lambda: records.add(content, source="user", **fields))
    return {"created": created, "memory": memory.public()}


@router.put("/items/{memory_id}")
def update_item(memory_id: str, payload: MemoryPayload) -> dict[str, Any]:
    return {"memory": failing(lambda: records.update(memory_id, **fields_of(payload))).public()}


@router.delete("/items/{memory_id}")
def delete_item(memory_id: str) -> dict[str, str]:
    if not records.forget(memory_id):
        raise HTTPException(status_code=404, detail="memory not found")
    return {"status": "deleted"}


@router.post("/maintain")
def run_maintenance(model: str = Query("")) -> dict[str, Any]:
    return failing(lambda: maintain.run(model))
