"""The application's SQLite database (`backend/runtime/app.db`).

`connection` opens it, `schema` versions it, `conversations` and `automations` are the repositories the rest of the
application goes through. Nothing outside this package writes SQL.
"""

from agent.db.connection import close_all, connect, db_path, reading, transaction

__all__ = ["close_all", "connect", "db_path", "reading", "transaction"]
