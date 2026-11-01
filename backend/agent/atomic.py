"""Write a file so a concurrent reader sees the old content or the new content, never half of it.

Plain `write_text` truncates the file first. A reader (another request, a sub-agent, the automation runner) that
opens it in that moment gets a torn JSON document, and for settings that is not harmless: an unreadable security
level falls back to the strictest one. Every file the application rewrites goes through here instead.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from uuid import uuid4

REPLACE_ATTEMPTS = 60


def write_text_atomic(path: Path | str, text: str, *, encoding: str = "utf-8") -> None:
    write_bytes_atomic(path, text.encode(encoding))


def write_bytes_atomic(path: Path | str, data: bytes) -> None:
    """Write `data` to a temporary file in the same folder, then rename it over `path`.

    A symlink is followed (the Docker image links settings and instruction files into a mounted volume, and
    replacing the link itself would silently detach them), and the mode of an existing file is kept.
    """

    target = Path(path)
    if target.is_symlink():
        target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            shutil.copymode(target, temporary)  # keep the mode of the file being replaced
        except OSError:
            pass  # a new file, or another writer is replacing it this very moment (some mounts show a gap): not worth failing for
        replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def replace(source: Path, target: Path) -> None:
    """`os.replace`, retried: on Windows it fails while another process has the target open for a moment."""

    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(min(0.002 * (attempt + 1), 0.05))
