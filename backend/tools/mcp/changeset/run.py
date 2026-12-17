"""Run the steps: check each one as soon as it is done, and undo in reverse order when one fails."""

from __future__ import annotations

import json
from typing import Any

from tools.mcp.changeset.observe import Known, Observation, invoke, observe
from tools.mcp.changeset.plan import ChangeSetRequest, Step
from tools.mcp.changeset.values import resolve
from tools.mcp.config import require_server
from tools.mcp.guard import is_read_only
from tools.mcp.results import ToolFailed
from tools.settings import McpSettings

DATA_LIMIT_CHARS = 1_500
ADVICE = {
    "committed": "Every step was done and its check passed.",
    "rolled_back": "A step failed. Every change that could be detected was undone and verified.",
    "needs_attention": (
        "Some changes are still applied or their state is unknown. Do not repair by guessing: read the current state, "
        "tell the user exactly which steps remain, and ask before changing anything else."
    ),
}


def execute(request: ChangeSetRequest, settings: McpSettings) -> dict[str, Any]:
    if not settings.can_model_call:
        raise ValueError("mcp is disabled for the model.")
    validate_tools(request, settings)
    known: Known = {}
    report = {step.id: {"id": step.id, "state": "not_run"} for step in request.steps}
    applied: list[tuple[Step, Observation | None]] = []
    status = "committed"
    for step in request.steps:
        before, clean = run_step(step, known, settings, report[step.id])
        if report[step.id]["state"] == "applied":
            applied.append((step, before))
            continue
        if not clean:
            leave_applied(applied, known, report, "not undone: the state of a later step is unknown, and it may depend on this.")
        status = "rolled_back" if clean and roll_back(applied, known, settings, report) else "needs_attention"
        break
    return {"status": status, "goal": request.goal, "advice": ADVICE[status], "steps": list(report.values())}


def validate_tools(request: ChangeSetRequest, settings: McpSettings) -> None:
    for step in request.steps:
        for call in (step.do, step.check, step.undo):
            if call:
                require_server(call.server, settings)
        if not is_read_only(step.check.server, step.check.tool, settings):
            raise ValueError(
                f"step {step.id}: {step.check.server}.{step.check.tool} is not a known read-only tool, so it cannot be a "
                "check. The user can add it to change_set.read_only_tools (System settings)."
            )


def run_step(
    step: Step, known: Known, settings: McpSettings, entry: dict[str, Any]
) -> tuple[Observation | None, bool]:
    """Do and check one step. On failure also undo it. Returns (state before, whether nothing is left of a failed step)."""

    before = None
    if step.can_check_before:
        try:
            before = observe(step, known, settings)
        except Exception as exc:  # noqa: BLE001 - nothing was changed yet
            entry.update(state="unchanged", note=f"not run: the check failed before the change: {exc}")
            return None, True
        if before.holds:
            entry.update(state="unchanged", note=(
                "not run: the check already passes before the change, so it could not show that the change happened. "
                "Drop the step if nothing needs changing, or make the expectation specific."
            ))
            return before, True
        if before.data is not None:
            known[(step.id, "before")] = before.data
            entry["before"] = clip(before.data)

    refused, problem = False, ""
    try:
        known[(step.id, "result")] = invoke(step.do, known, settings)
        entry["result"] = clip(known[(step.id, "result")])
    except ToolFailed as exc:
        refused, problem = True, str(exc)
    except Exception as exc:  # noqa: BLE001 - a timeout or a dropped connection: it may or may not have happened
        problem = f"{type(exc).__name__}: {exc}"

    # The state decides, not the answer to `do`: a call that timed out may well have worked.
    after = None
    try:
        after = observe(step, known, settings)
    except Exception as exc:  # noqa: BLE001
        problem = f"{problem}; the check failed: {exc}".lstrip("; ")
    if after and after.holds:
        entry["state"] = "applied"
        if problem:
            entry["note"] = f"do reported a problem, but the check passes: {problem}"
        return before, True

    entry["note"] = problem or "do succeeded but the check does not pass."
    did_answer = (step.id, "result") in known
    # Two identical errors prove nothing when `do` said it worked: the check itself may be what is wrong.
    if before and after and after.state == before.state and not (before.data is None and did_answer):
        entry["state"] = "unchanged"
        return before, True
    if refused and not before:
        entry["state"] = "unchanged"
        entry["note"] += " The server refused, so nothing is assumed to have changed."
        return before, True
    if step.undo and (did_answer or (before and after)):
        return before, undo_step(step, before, after, known, settings, entry)
    entry["state"] = "unknown"
    return before, False


def roll_back(
    applied: list[tuple[Step, Observation | None]], known: Known, settings: McpSettings, report: dict[str, dict[str, Any]]
) -> bool:
    """Undo the applied steps, newest first. Stops at the first one that cannot be undone safely."""

    for index in range(len(applied) - 1, -1, -1):
        step, before = applied[index]
        entry = report[step.id]
        try:
            current = observe(step, known, settings)
        except Exception as exc:  # noqa: BLE001
            entry.update(state="still_applied", note=f"not undone: its current state cannot be read: {exc}")
            describe_undo(step, known, entry)
            clean = False
        else:
            if not current.holds:
                entry.update(state="unknown", note="not undone: it was changed again after this step, by someone else.")
                clean = False
            else:
                clean = undo_step(step, before, current, known, settings, entry)
        if not clean:
            leave_applied(applied[:index], known, report, "not undone: a later step could not be undone first.")
            return False
    return True


def leave_applied(
    applied: list[tuple[Step, Observation | None]], known: Known, report: dict[str, dict[str, Any]], note: str
) -> None:
    for step, _ in applied:
        report[step.id].update(state="still_applied", note=note)
        describe_undo(step, known, report[step.id])


def undo_step(
    step: Step,
    before: Observation | None,
    seen: Observation | None,
    known: Known,
    settings: McpSettings,
    entry: dict[str, Any],
) -> bool:
    """Run the undo and verify it: the checked values are back as they were before the step.

    Without a `before` (the check needs what `do` returned), what `seen` showed just before the undo must be gone.
    A check that never read anything proves nothing by failing.
    """

    if step.undo is None:
        entry.update(state="still_applied")
        return False
    problem = ""
    try:
        invoke(step.undo, known, settings)
    except Exception as exc:  # noqa: BLE001 - verified below either way
        problem = f"undo reported a problem: {exc}"
    try:
        current = observe(step, known, settings)
        if before:
            restored = current.state == before.state
        else:
            restored = not problem and seen is not None and (
                (seen.holds and not current.holds) or (seen.data is not None and current.data is None)
            )
    except Exception as exc:  # noqa: BLE001
        restored, problem = False, f"{problem}; the undo could not be verified: {exc}".lstrip("; ")
    if restored:
        entry["state"] = "undone"
    else:
        entry["state"] = "still_applied"
        describe_undo(step, known, entry)
    if problem or not restored:
        entry["note"] = "; ".join(filter(None, [entry.get("note"), problem or "the undo did not restore the state."]))
    return restored


def describe_undo(step: Step, known: Known, entry: dict[str, Any]) -> None:
    """Keep the undo call in the report, so it can be done by hand."""

    if step.undo is None:
        return
    try:
        arguments = resolve(step.undo.arguments, known)
    except ValueError:
        arguments = step.undo.arguments
    entry["undo"] = {"server": step.undo.server, "tool": step.undo.tool, "arguments": arguments}


def clip(data: Any) -> Any:
    text = json.dumps(data, ensure_ascii=False, default=str)
    return data if len(text) <= DATA_LIMIT_CHARS else text[:DATA_LIMIT_CHARS] + "...(truncated)"


def format_result(report: dict[str, Any]) -> str:
    body = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if report["status"] == "committed":
        return "changeSetResult:\n" + body
    return f"toolError: changeSet {report['status']}.\n{body}"
