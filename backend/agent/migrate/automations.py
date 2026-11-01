"""Old `automations/*.json` and `automation_runs/runs-*.jsonl` files into the database."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.db import automations as store
from agent.migrate.archive import archive
from agent.migrate.report import Report


def migrate(runtime: Path, legacy_root: Path, report: Report, *, dry_run: bool) -> None:
    definitions = sorted((runtime / "automations").glob("*.json")) if (runtime / "automations").is_dir() else []
    for path in definitions:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise TypeError("not a JSON object")
            automation_id = store.normalize_id(path.name)
        except (OSError, ValueError, TypeError) as exc:
            report.warnings.append(f"automation {path.name} was left as it is: {exc}")
            continue
        if store.get(automation_id) is None:
            report.automations_imported += 1
            if dry_run:
                continue
            store.save(automation_id, data)
            if store.get(automation_id) != json.loads(json.dumps(data, ensure_ascii=False, default=str)):
                report.warnings.append(f"automation {path.name} did not read back the same and was left as it is")
                continue
        if not dry_run:
            archive(path, legacy_root, "automations")
            report.files_archived += 1

    run_root = runtime / "automation_runs"
    logs = sorted(run_root.glob("runs-*.jsonl")) if run_root.is_dir() else []
    for path in logs:
        records = read_records(path, report)
        report.runs_imported += len(records)
        if dry_run:
            continue
        for record in records:
            store.append_run(record)
        archive(path, legacy_root, "automation_runs")
        report.files_archived += 1


def read_records(path: Path, report: Report) -> list[dict[str, Any]]:
    records = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        report.warnings.append(f"{path.name} could not be read: {exc}")
        return records
    skipped = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(record, dict) and record.get("run_id"):
            record.pop("path", None)
            records.append(record)
        else:
            skipped += 1
    if skipped:
        report.warnings.append(f"{path.name}: {skipped} line(s) were not run records and were not imported")
    return records
