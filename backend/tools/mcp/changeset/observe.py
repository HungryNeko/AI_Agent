"""Call one MCP tool, and read what a step's check currently says."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from tools.mcp.changeset.plan import Call, Step
from tools.mcp.changeset.values import MISSING, lookup, meets, resolve
from tools.mcp.results import ToolFailed, reported_failure, tool_data
from tools.mcp.tool import call_tool
from tools.settings import McpSettings

Known = dict[tuple[str, str], Any]


@dataclass(frozen=True)
class Observation:
    holds: bool
    data: Any  # what the check returned, None when the server reported an error
    state: tuple  # the part that must be the same again after an undo


def invoke(call: Call, known: Known, settings: McpSettings) -> Any:
    """The tool's data. ToolFailed: the server refused. Anything else: nobody knows whether it happened."""

    try:
        arguments = resolve(call.arguments, known)
    except ValueError as exc:
        raise ToolFailed(f"not sent: {exc}") from exc
    result = call_tool(call.server, call.tool, arguments, replace(settings, guard_writes=False), raw=True)
    data = tool_data(result["response"])
    failure = reported_failure(data)
    if failure:
        raise ToolFailed(failure)
    return data


def observe(step: Step, known: Known, settings: McpSettings) -> Observation:
    expect = resolve(step.expect, known)
    try:
        data = invoke(step.check, known, settings)
    except ToolFailed as exc:
        holds = bool(step.expect_error) and step.expect_error.lower() in str(exc).lower()
        return Observation(holds, None, ("error",))
    if step.expect_error:
        return Observation(False, data, ("ok",))
    actual = {path: lookup(data, path) for path in expect}
    holds = all(meets(actual[path], wanted) for path, wanted in expect.items())
    state = tuple((path, "missing" if value is MISSING else repr(value)) for path, value in actual.items())
    return Observation(holds, data, ("ok", *state))
