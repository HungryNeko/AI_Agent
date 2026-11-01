"""Which files a saved conversation refers to, found in its text.

Before the move to per-conversation folders, files lived in shared folders and a conversation only knew them by
path (`backend/runtime/uploads/<id>/<file>`, `.../python_runs/run_x/chart.png`) or by `/api/uploads/<id>/<file>` URL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

UPLOAD_PATH = re.compile(r"backend/runtime/uploads/([a-f0-9]{32})/")
UPLOAD_URL = re.compile(r"/api/uploads/([a-fA-F0-9]{32})/")
PYTHON_RUN = re.compile(r"backend/runtime/python_runs/(run_\d{8}_\d{6}_\d+)")
MCP_RUN = re.compile(r"backend/runtime/mcp_artifacts/(run_\d{8}_\d{6}_\d+)")
WORKSPACE = re.compile(r"backend/runtime/python_runs/_workspaces/")


@dataclass
class References:
    uploads: set[str] = field(default_factory=set)
    python_runs: set[str] = field(default_factory=set)
    mcp_runs: set[str] = field(default_factory=set)


def references(text: str) -> References:
    found = References()
    found.uploads.update(UPLOAD_PATH.findall(text))
    found.uploads.update(match.lower() for match in UPLOAD_URL.findall(text))
    found.python_runs.update(PYTHON_RUN.findall(text))
    found.mcp_runs.update(MCP_RUN.findall(text))
    return found
