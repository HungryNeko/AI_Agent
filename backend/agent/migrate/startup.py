"""Housekeeping when the server starts: migrate old data (so that updating a server needs no manual step), sweep abandoned folders, prune old logs."""

from __future__ import annotations

import os

from agent import conversation_files, layout
from agent.debug_log import log_event, log_exception, prune_logs
from agent.migrate.run import migrate, needs_migration


def run_at_startup() -> None:
    """Never stops the server from starting: a failure is logged and `scripts/migrate_storage.py` can be run by hand.
    `AI_AGENT_AUTO_MIGRATE=0` switches it off."""

    if os.environ.get("AI_AGENT_AUTO_MIGRATE", "1").strip() != "0":
        try:
            if needs_migration(layout.RUNTIME_ROOT):
                report = migrate(layout.RUNTIME_ROOT)
                if report.changed() or report.warnings:
                    log_event("storage.migration", summary=report.lines())
        except Exception as exc:  # noqa: BLE001
            log_exception("storage.migration.error", exc)
    try:
        removed = conversation_files.sweep_orphans()
        if removed:
            log_event("storage.orphans_removed", conversations=removed)
    except Exception as exc:  # noqa: BLE001
        log_exception("storage.orphans.error", exc)
    try:
        removed_logs = prune_logs()
        if removed_logs:
            log_event("storage.logs_pruned", files=removed_logs)
    except Exception as exc:  # noqa: BLE001
        log_exception("storage.logs.error", exc)
