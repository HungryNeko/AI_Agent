"""Parse a changeSet call and refuse a plan that could not be checked or undone, before anything runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tools.mcp.changeset.values import references

MAX_STEPS = 20


@dataclass(frozen=True)
class Call:
    server: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    id: str
    do: Call
    check: Call
    expect: dict[str, Any] = field(default_factory=dict)
    expect_error: str = ""
    undo: Call | None = None
    irreversible: bool = False

    @property
    def can_check_before(self) -> bool:
        """The check can run before `do` unless it needs something `do` returns."""

        return (self.id, "result") not in references([self.check.arguments, self.expect])


@dataclass(frozen=True)
class ChangeSetRequest:
    goal: str
    steps: tuple[Step, ...]


def parse_change_set(arguments: dict[str, Any]) -> ChangeSetRequest:
    raw_steps = arguments.get("steps")
    if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= MAX_STEPS:
        raise ValueError(f"changeSet needs steps: a list of 1 to {MAX_STEPS}.")
    default_server = str(arguments.get("server") or "").strip()
    steps: list[Step] = []
    for index, raw in enumerate(raw_steps):
        step = parse_step(raw, f"s{index + 1}", default_server)
        if any(step.id == other.id for other in steps):
            raise ValueError(f"changeSet step id is used twice: {step.id}")
        if step.irreversible and index != len(raw_steps) - 1:
            raise ValueError(f"step {step.id} is irreversible, so it must be the last step.")
        check_references(step, {other.id: other for other in steps})
        steps.append(step)
    return ChangeSetRequest(goal=str(arguments.get("goal") or "").strip(), steps=tuple(steps))


def parse_step(raw: Any, default_id: str, default_server: str) -> Step:
    if not isinstance(raw, dict):
        raise ValueError("every changeSet step must be an object.")
    step_id = str(raw.get("id") or default_id)
    irreversible = bool(raw.get("irreversible"))
    check = raw.get("check")
    if not isinstance(check, dict):
        raise ValueError(f"step {step_id} needs a check: a read call with what to expect.")
    expect = check.get("expect") or {}
    expect_error = str(check.get("expectError") or "").strip()
    if not isinstance(expect, dict) or bool(expect) == bool(expect_error):
        raise ValueError(f"step {step_id} check needs exactly one of expect (path: value) or expectError (text).")
    undo = raw.get("undo")
    if irreversible and undo:
        raise ValueError(f"step {step_id} is marked irreversible, so it cannot have an undo.")
    if not irreversible and not undo:
        raise ValueError(
            f"step {step_id} needs an undo call (the call that reverses the write, e.g. the same update with the old value "
            f"\"$%s.before.item.price\"), or irreversible=true if it cannot be undone." % step_id
        )
    return Step(
        id=step_id,
        do=parse_call(raw.get("do"), default_server, f"step {step_id} do"),
        check=parse_call(check, default_server, f"step {step_id} check"),
        expect=expect,
        expect_error=expect_error,
        undo=parse_call(undo, default_server, f"step {step_id} undo") if undo else None,
        irreversible=irreversible,
    )


def parse_call(raw: Any, default_server: str, where: str) -> Call:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be an object with tool and arguments.")
    server = str(raw.get("server") or default_server).strip()
    tool = str(raw.get("tool") or "").strip()
    arguments = raw.get("arguments") or {}
    if not server or not tool or not isinstance(arguments, dict):
        raise ValueError(f"{where} needs server, tool and an arguments object.")
    return Call(server, tool, arguments)


def check_references(step: Step, earlier: dict[str, Step]) -> None:
    known = {**earlier, step.id: step}
    parts = {
        "do": step.do.arguments,
        "check": [step.check.arguments, step.expect],
        "undo": step.undo.arguments if step.undo else {},
    }
    for part, value in parts.items():
        for source, kind in references(value):
            if source not in known:
                raise ValueError(f"step {step.id} {part} refers to {source}, which is not an earlier step.")
            if kind == "before" and not known[source].can_check_before:
                raise ValueError(f"step {source} has no `before` value: its check needs the result of its own do.")
            if source == step.id and (part == "do" or (part == "check" and kind == "before")):
                raise ValueError(f"step {step.id} {part} cannot refer to its own {kind}.")
