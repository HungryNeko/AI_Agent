"""Approval of library changes: the turn pauses with what would change and how big it is; the server makes the change itself
after the user approves (the model does not redo it), and can remember "allow for this conversation"."""

from __future__ import annotations

import json
from typing import Any

from tools.packages import ops

PENDING_KEY = "pending_ops"
ALLOW_KEY = "packages_allow_all"


def approval_request(operations: list[dict[str, Any]]) -> dict[str, Any]:
    names = "; ".join(op["summary"] for op in operations)
    details = "\n\n".join(f"**{op['summary']}**\n\n{op.get('details', '')}" for op in operations)
    risks = {op.get("risk", "medium") for op in operations}
    return {
        "kind": "approval",
        "source": "packages",
        "action": names[:400],
        "title": "",
        "details": details,
        "risk": "high" if "high" in risks else "medium" if "medium" in risks else "low",
        "total_bytes": sum(int(op.get("total_bytes") or 0) for op in operations),
        "can_allow_all": all(op["kind"] not in ops.ALWAYS_ASK for op in operations),
        PENDING_KEY: operations,
    }


def resolve_response(message: str, saved_state: dict[str, Any], conversation_id: str) -> str:
    """Make the stored changes when this message approves them; returns the message the model should see."""

    if not message.startswith("approvalResponse:"):
        return message
    pending = saved_state.get("question_pending") or {}
    operations = pending.get(PENDING_KEY) if isinstance(pending, dict) else None
    if pending.get("kind") != "approval" or not isinstance(operations, list) or not operations:
        return message
    try:
        response = json.loads(message.split(":", 1)[1])
    except ValueError:
        return message
    if not isinstance(response, dict) or response.get("action") != pending.get("action"):
        return message
    if response.get("status") != "approved":
        return f"{message}\n\nThe changes were not made."
    if response.get("scope") == "conversation" and pending.get("can_allow_all"):
        from agent import session_store

        session_store.merge_state(conversation_id, {ALLOW_KEY: True})
    results = []
    for operation in operations:
        try:
            results.append(ops.run(operation))
        except Exception as exc:  # noqa: BLE001 - a failed install is a result for the model, not a crash
            results.append(f"packagesResult: failed: {exc}")
    return f"{message}\n\nappliedChanges (the system made the approved changes; do not repeat them):\n" + "\n\n".join(results)
