"""Workspace memory using filesystem as external context.

- archive/        -> Offloaded long tool results (auto, cold storage)

NOTE: Task plans are now managed in-memory by TodoTool and persisted
via session metadata. This module is kept for archive directory management.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class WorkspaceMemory:
    """Manages persistent workspace memory via the filesystem."""

    def __init__(self, base_dir: str | Path = ".agent_memory") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "archive").mkdir(exist_ok=True)

    def get_status_text(self) -> str:
        lines = ["Workspace memory is active. Key files:"]
        archive_dir = self.base_dir / "archive"
        if archive_dir.exists():
            count = len(list(archive_dir.glob("*.md")))
            if count:
                lines.append(f"  - archive/ ({count} offloaded results)")
        return "\n".join(lines)
