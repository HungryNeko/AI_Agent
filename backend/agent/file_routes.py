"""HTTP endpoints of the Files sidebar."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from agent import file_browser, session_store

router = APIRouter(prefix="/api/files")


class ContentPayload(BaseModel):
    path: str
    content: str


def guarded(action):
    try:
        return action()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="file not found") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/conversations")
def conversations_with_files() -> dict[str, Any]:
    """Which conversations have files, newest conversation first, with their titles."""

    titles = {item["id"]: item["title"] for item in session_store.list_conversations(limit=1000)}
    order = {conversation_id: index for index, conversation_id in enumerate(titles)}
    items = [{**item, "title": titles.get(item["conversation_id"], "")} for item in file_browser.counts()]
    items.sort(key=lambda item: order.get(item["conversation_id"], len(order)))
    return {"conversations": items}


@router.get("/conversation/{conversation_id}")
def conversation_files(conversation_id: str) -> dict[str, Any]:
    clean = guarded(lambda: session_store.validate_id(conversation_id))
    return {"conversation_id": clean, "files": file_browser.listing(clean)}


@router.get("/content")
def read_content(path: str = Query(...)) -> dict[str, Any]:
    return guarded(lambda: file_browser.read_text(path))


@router.put("/content")
def write_content(payload: ContentPayload) -> dict[str, Any]:
    return guarded(lambda: file_browser.write_text(payload.path, payload.content))
