"""Old files that were imported are kept, not deleted: they move to `runtime/legacy/` (a way back, and a backup)."""

from __future__ import annotations

import shutil
from pathlib import Path


def archive(path: Path, legacy_root: Path, folder: str) -> Path:
    """Move `path` to `legacy/<folder>/`; a name that is already taken there gets a numeric suffix."""

    target_dir = legacy_root / folder
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / path.name
    number = 1
    while target.exists():
        target = target_dir / f"{path.stem}.{number}{path.suffix}"
        number += 1
    shutil.move(str(path), str(target))
    return target
