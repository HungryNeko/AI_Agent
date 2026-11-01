"""What a migration did (or, in a dry run, would do), in a form that is printed and logged."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Report:
    dry_run: bool = False
    conversations_imported: int = 0
    conversations_present: int = 0  # already in the database (an earlier run, or the app wrote them)
    conversations_kept: int = 0  # left as files: unreadable, invalid id, or not verified
    folders_moved: int = 0
    folders_copied: int = 0  # a folder shared by several conversations (branches) is copied for the others
    automations_imported: int = 0
    runs_imported: int = 0
    files_archived: int = 0  # old JSON files moved to runtime/legacy/
    warnings: list[str] = field(default_factory=list)
    leftovers: dict[str, int] = field(default_factory=dict)

    def changed(self) -> bool:
        return bool(
            self.conversations_imported
            or self.folders_moved
            or self.folders_copied
            or self.automations_imported
            or self.runs_imported
            or self.files_archived
        )

    def lines(self) -> list[str]:
        prefix = "would " if self.dry_run else ""
        lines = [
            f"conversations {prefix}imported: {self.conversations_imported} (already in the database: {self.conversations_present}, left as files: {self.conversations_kept})",
            f"folders {prefix}moved into their conversation: {self.folders_moved}, copied for branches: {self.folders_copied}",
            f"automations {prefix}imported: {self.automations_imported}, run records: {self.runs_imported}",
            f"old files {prefix}archived to runtime/legacy: {self.files_archived}",
        ]
        for name, count in sorted(self.leftovers.items()):
            lines.append(f"left in place (no conversation refers to them): {name}: {count}")
        lines += [f"warning: {warning}" for warning in self.warnings]
        return lines
