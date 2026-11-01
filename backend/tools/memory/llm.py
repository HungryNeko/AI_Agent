"""One forced tool call to the helper model, for the memory parts that need judgement (extract.py, maintain.py)."""

from __future__ import annotations

import json
from typing import Any

from agent.llm import complete_chat_once
from tools.rag.aux_llm import forced_tool_call

MAX_TOKENS = 1500


def ask(system: str, user: str, *, name: str, description: str, parameters: dict[str, Any], model: str = "") -> dict[str, Any]:
    """The arguments of the call the model made (or the JSON in its text), or {} when it gave nothing usable."""

    tool = {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}
    message = forced_tool_call(
        complete_chat_once,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model or None,
        tool=tool,
        max_tokens=MAX_TOKENS,
    )
    raws = [call.get("function", {}).get("arguments") for call in message.get("tool_calls") or [] if isinstance(call, dict)]
    content = str(message.get("content") or "")
    start, end = content.find("{"), content.rfind("}")
    if 0 <= start < end:
        raws.append(content[start : end + 1])
    for raw in raws:
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}
