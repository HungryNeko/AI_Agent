"""Move an old runtime folder to the current storage layout (database + per-conversation folders).

    python backend/scripts/migrate_storage.py --dry-run     # show what would happen
    python backend/scripts/migrate_storage.py               # do it

The server runs this by itself at startup; use the script to see the report, to migrate before the first start, or to
retry after a warning. It is safe to run any number of times and deletes nothing: imported JSON files move to
`runtime/legacy/`, folders move into the conversation that owns them. Stop the server first.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-dir", type=Path, help="the runtime folder (default: backend/runtime)")
    parser.add_argument("--db", type=Path, help="the database file (default: <runtime-dir>/app.db)")
    parser.add_argument("--dry-run", action="store_true", help="only report what would be done")
    arguments = parser.parse_args()

    from agent import layout

    runtime = (arguments.runtime_dir or layout.RUNTIME_ROOT).resolve()
    os.environ.setdefault("AI_AGENT_DB", str(arguments.db or runtime / "app.db"))

    from agent import db
    from agent.migrate import migrate, needs_migration

    if not runtime.is_dir():
        print(f"{runtime} does not exist", file=sys.stderr)
        return 2
    print(f"runtime folder: {runtime}\ndatabase: {db.db_path()}")
    if not needs_migration(runtime):
        print("nothing to migrate: no data in the old layout")
        return 0
    report = migrate(runtime, dry_run=arguments.dry_run)
    print("\n".join(report.lines()))
    db.close_all()
    return 1 if report.warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
