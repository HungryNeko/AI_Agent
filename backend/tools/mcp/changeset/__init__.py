"""changeSet: MCP writes that are checked after each step and undone in reverse order when one fails.

This is compensation, not a transaction: others can see the steps while they happen, and an undo can fail. Nothing is
written to disk; the result that goes into the conversation is the record.
"""

from tools.mcp.changeset.plan import ChangeSetRequest, parse_change_set
from tools.mcp.changeset.run import execute, format_result

__all__ = ["ChangeSetRequest", "parse_change_set", "execute", "format_result"]
