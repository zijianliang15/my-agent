"""Workspace memory using filesystem as external context.

- task_plan.md    -> Goal + Steps + Blockers (maintained by LLM)
- notes.md        -> Research notes & insights (maintained by LLM)
- archive/        -> Offloaded long tool results (auto, cold storage)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .tools.file_write import FileWriteTool


_PLAN_TEMPLATE = """# Task Plan

## Goal
(No active goal yet)

## Steps
- [ ] (waiting for first task)

## Blockers
None

## Completed
(None yet)
"""


class WorkspaceMemory:
    """Manages persistent workspace memory via the filesystem."""

    def __init__(self, base_dir: str | Path = ".agent_memory") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "archive").mkdir(exist_ok=True)

        self.plan_file = self.base_dir / "task_plan.md"
        self.notes_file = self.base_dir / "notes.md"
        self._file_write = FileWriteTool()

    def _ensure_plan(self) -> None:
        if not self.plan_file.exists():
            self.plan_file.write_text(_PLAN_TEMPLATE, encoding="utf-8")

    def read_plan(self) -> str:
        """Return the current plan file content."""
        self._ensure_plan()
        return self.plan_file.read_text(encoding="utf-8")

    @staticmethod
    def is_workspace_memory_msg(msg: dict[str, Any]) -> bool:
        """Check if a message was injected by load_context_for_prompt()."""
        content = msg.get("content", "") or ""
        return (
            msg.get("role") == "system"
            and (
                content.startswith("[Task Plan]\n")
                or content.startswith("[Notes – knowledge base]\n")
            )
        )

    @staticmethod
    def extract_plan_text_from_msg(msg: dict[str, Any]) -> str | None:
        """Extract raw plan file content from a workspace memory plan message."""
        content = msg.get("content", "") or ""
        if not content.startswith("[Task Plan]\n"):
            return None
        parts = content.split("\n---\n", 1)
        if parts:
            plan_part = parts[0]
            if plan_part.startswith("[Task Plan]\n"):
                return plan_part[len("[Task Plan]\n"):]
        return None

    def _relative_path(self, p: Path) -> str:
        """Return a path string relative to CWD for LLM file operations."""
        try:
            return str(p.relative_to(Path.cwd()))
        except ValueError:
            return str(p)

    def load_context_for_prompt(self) -> list[dict[str, Any]]:
        """Load persistent memory files as system context messages."""
        self._ensure_plan()
        messages: list[dict[str, Any]] = []

        plan_path = self._relative_path(self.plan_file)
        notes_path = self._relative_path(self.notes_file)

        # 1. Task Plan
        plan_text = self.plan_file.read_text(encoding="utf-8")
        messages.append({
            "role": "system",
            "content": (
                "[Task Plan]\n"
                f"{plan_text}\n"
                "---\n"
                "RULES FOR PLAN:\n"
                "1. When you receive a complex/multi-step task: rewrite the plan with concrete, checkable steps.\n"
                "2. When you finish a step: update the plan to check it off (move to Completed).\n"
                "3. When you hit a blocker: document it in the plan immediately.\n"
                f"4. Use path '{plan_path}' when reading/writing this file."
            ),
        })

        # 2. Notes (knowledge base)
        if self.notes_file.exists():
            notes_text = self.notes_file.read_text(encoding="utf-8")
            notes_preview = notes_text[-2000:] if len(notes_text) > 2000 else notes_text
        else:
            notes_preview = "(notes.md does not exist yet – create it when you gather useful information.)"
        messages.append({
            "role": "system",
            "content": (
                "[Notes – knowledge base]\n"
                f"{notes_preview}\n"
                "---\n"
                f"RULES FOR NOTES (path: {notes_path}):\n"
                "1. After research (web_search, file_read, etc.), ALWAYS write key findings here.\n"
                "2. Write INSIGHTS, not raw data. One bullet per finding.\n"
                "3. If you read a large file/archive, summarize the important parts into notes.\n"
                "4. Prefer appending to rewriting. Keep it scannable."
            ),
        })

        return messages

    def get_status_text(self) -> str:
        self._ensure_plan()
        lines = ["Workspace memory is active. Key files:"]
        lines.append(f"  - {self._relative_path(self.plan_file)}")
        if self.notes_file.exists():
            lines.append(f"  - {self._relative_path(self.notes_file)} ({self.notes_file.stat().st_size} bytes)")
        archive_dir = self.base_dir / "archive"
        if archive_dir.exists():
            count = len(list(archive_dir.glob("*.md")))
            if count:
                lines.append(f"  - archive/ ({count} offloaded results)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Plan history archiving
    # ------------------------------------------------------------------

    def _summarize_plan_changes(self, old_plan: str, new_plan: str) -> str:
        """Generate a human-readable summary of plan changes."""
        import difflib

        old_lines = old_plan.strip().splitlines()
        new_lines = new_plan.strip().splitlines()
        diff = list(difflib.unified_diff(old_lines, new_lines, lineterm=""))

        added = [l[1:] for l in diff if l.startswith("+") and not l.startswith("+++")]
        removed = [l[1:] for l in diff if l.startswith("-") and not l.startswith("---")]

        parts: list[str] = []
        if added:
            parts.append(f"{len(added)} lines added")
        if removed:
            parts.append(f"{len(removed)} lines removed")

        if not parts:
            return "Minor formatting changes"
        return "; ".join(parts)

    async def archive_plan_history(self, old_plan: str, new_plan: str) -> None:
        """Archive old plan version and record change summary to notes.

        The old plan is written to archive/ so the full history remains
        recoverable. A change summary is appended to notes.md.
        """
        if old_plan.strip() == new_plan.strip():
            return

        # 1. Archive the complete old version
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        archive_path = self.base_dir / "archive" / f"plan_{ts}.md"
        header = f"# Plan version at {ts}\n\n"
        await self._file_write.execute(
            path=str(archive_path), content=header + old_plan
        )

        # 2. Generate change summary
        change_summary = self._summarize_plan_changes(old_plan, new_plan)

        # 3. Append to notes
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        entry = (
            f"\n## Plan update ({timestamp})\n"
            f"- {change_summary}\n"
            f"- Previous version: file_read path='{self._relative_path(archive_path)}'\n"
        )

        current = (
            self.notes_file.read_text(encoding="utf-8")
            if self.notes_file.exists()
            else "# Notes\n\n"
        )
        await self._file_write.execute(
            path=str(self.notes_file), content=current + entry
        )
