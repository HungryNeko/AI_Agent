"""Moving data from the old layout (JSON files, shared folders) to the database and per-conversation folders.

`run.migrate` does it, `startup.run_at_startup` runs it when the server starts, `scripts/migrate_storage.py` runs it by hand.
"""

from agent.migrate.report import Report
from agent.migrate.run import migrate, needs_migration

__all__ = ["Report", "migrate", "needs_migration"]
