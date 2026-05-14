"""Todo tool for task plan management.

Allows the LLM to create, update, and track task plans via tool calls.
Plans are persisted to task_plan.md in the workspace memory directory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .base import Tool
from .file_write import FileWriteTool


PLAN_TEMPLATE = """# Task Plan

## Goal
{goal}

## Steps
{steps}

## Blockers
{blockers}

## Completed
{completed}
"""


class TodoToolInput(BaseModel):
    """Input schema for the todo tool."""

    operation: Literal[
        "set_plan", "update_step", "add_blocker", "remove_blocker", "get_plan"
    ] = Field(
        ...,
        description=(
            "set_plan: overwrite the entire plan. "
            "update_step: update step status by index. "
            "add_blocker: add a blocker. "
            "remove_blocker: remove a blocker by index. "
            "get_plan: return the current plan without changes."
        ),
    )
    goal: str | None = Field(None, description="Task goal (used with set_plan).")
    steps: list[str] | None = Field(
        None,
        description=(
            "List of steps for set_plan or update_step. "
            "Use '[x] step text' for completed steps, '[ ] step text' for pending."
        ),
    )
    step_index: int | None = Field(
        None,
        description="0-based index of the step to update (used with update_step).",
    )
    step_status: Literal["pending", "in_progress", "completed"] | None = Field(
        None,
        description="New status for the step (used with update_step).",
    )
    blocker: str | None = Field(None, description="Blocker text to add or remove.")
    blockers: list[str] | None = Field(None, description="List of blockers (used with set_plan).")
    completed: list[str] | None = Field(None, description="List of completed items (used with set_plan).")


class TodoTool(Tool):
    """Tool for managing task plans."""

    name = "todo"
    description = (
        "Manage the task plan. Use this tool to create, update, or track task plans. "
        "IMPORTANT: Whenever you encounter a task that requires 3 or more steps, "
        "or involves multiple different tools (e.g., file read/write, search, code execution, bash), "
        "you MUST use this todo tool to create or update a plan before proceeding. "
        "Operations: set_plan (overwrite entire plan), update_step (mark step status), "
        "add_blocker, remove_blocker, get_plan (read current plan). "
        "When creating a plan, break complex tasks into concrete, checkable steps. "
        "Mark steps as completed when done. Document blockers immediately."
    )
    Input = TodoToolInput

    def __init__(self, base_dir: str | Path = ".agent_memory") -> None:
        self.plan_file = Path(base_dir).resolve() / "task_plan.md"
        self.plan_file.parent.mkdir(parents=True, exist_ok=True)
        self._file_write = FileWriteTool()
        self._ensure_plan()

    def _ensure_plan(self) -> None:
        if not self.plan_file.exists():
            self.plan_file.write_text(
                PLAN_TEMPLATE.format(
                    goal="(No active goal yet)",
                    steps="- [ ] (waiting for first task)",
                    blockers="None",
                    completed="(None yet)",
                ),
                encoding="utf-8",
            )

    def read_plan(self) -> str:
        self._ensure_plan()
        return self.plan_file.read_text(encoding="utf-8")

    def _parse_plan(self, text: str) -> dict[str, str]:
        """Parse a plan markdown into components."""
        lines = text.splitlines()
        sections: dict[str, list[str]] = {
            "Goal": [],
            "Steps": [],
            "Blockers": [],
            "Completed": [],
        }
        current = None
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("## Goal"):
                current = "Goal"
                continue
            elif stripped.startswith("## Steps"):
                current = "Steps"
                continue
            elif stripped.startswith("## Blockers"):
                current = "Blockers"
                continue
            elif stripped.startswith("## Completed"):
                current = "Completed"
                continue
            if current and stripped:
                sections[current].append(stripped)

        return {
            "goal": "\n".join(sections["Goal"]).strip() or "(No active goal yet)",
            "steps": "\n".join(sections["Steps"]).strip() or "- [ ] (waiting for first task)",
            "blockers": "\n".join(sections["Blockers"]).strip() or "None",
            "completed": "\n".join(sections["Completed"]).strip() or "(None yet)",
        }

    def _render_plan(
        self,
        goal: str,
        steps: str,
        blockers: str,
        completed: str,
    ) -> str:
        return PLAN_TEMPLATE.format(
            goal=goal,
            steps=steps,
            blockers=blockers,
            completed=completed,
        )

    async def execute(
        self,
        operation: str,
        goal: str | None = None,
        steps: list[str] | None = None,
        step_index: int | None = None,
        step_status: str | None = None,
        blocker: str | None = None,
        blockers: list[str] | None = None,
        completed: list[str] | None = None,
    ) -> str:
        self._ensure_plan()
        current_text = self.read_plan()
        parsed = self._parse_plan(current_text)

        if operation == "get_plan":
            return current_text

        if operation == "set_plan":
            new_goal = goal if goal is not None else parsed["goal"]
            new_steps = "\n".join(f"- {s}" for s in steps) if steps else parsed["steps"]
            new_blockers = "\n".join(f"- {b}" for b in blockers) if blockers else parsed["blockers"]
            new_completed = "\n".join(f"- {c}" for c in completed) if completed else parsed["completed"]
            new_text = self._render_plan(new_goal, new_steps, new_blockers, new_completed)
            await self._file_write.execute(path=str(self.plan_file), content=new_text)
            return "Plan updated successfully."

        if operation == "update_step":
            step_lines = [line for line in parsed["steps"].splitlines() if line.strip()]
            if step_index is None or step_index < 0 or step_index >= len(step_lines):
                return f"Error: invalid step_index {step_index}. Plan has {len(step_lines)} steps."

            # Parse current step line, preserving checkbox prefix
            line = step_lines[step_index]
            prefix = ""
            content = line
            if line.startswith("- [ ] "):
                prefix = "- [ ] "
                content = line[len("- [ ] "):]
            elif line.startswith("- [x] "):
                prefix = "- [x] "
                content = line[len("- [x] "):]
            elif line.startswith("- "):
                prefix = "- "
                content = line[len("- "):]

            if step_status == "completed":
                prefix = "- [x] "
            elif step_status == "pending":
                prefix = "- [ ] "
            elif step_status == "in_progress":
                prefix = "- [ ] "
                content = f"[IN PROGRESS] {content}"

            step_lines[step_index] = prefix + content
            new_steps = "\n".join(step_lines)
            new_text = self._render_plan(
                parsed["goal"], new_steps, parsed["blockers"], parsed["completed"]
            )
            await self._file_write.execute(path=str(self.plan_file), content=new_text)
            return f"Step {step_index + 1} updated to '{step_status}'."

        if operation == "add_blocker":
            if not blocker:
                return "Error: blocker text is required."
            blocker_lines = [line for line in parsed["blockers"].splitlines() if line.strip() and line.strip() != "-" and line.strip() != "None"]
            blocker_lines.append(f"- {blocker}")
            new_blockers = "\n".join(blocker_lines) if blocker_lines else "None"
            new_text = self._render_plan(
                parsed["goal"], parsed["steps"], new_blockers, parsed["completed"]
            )
            await self._file_write.execute(path=str(self.plan_file), content=new_text)
            return f"Blocker added: {blocker}"

        if operation == "remove_blocker":
            blocker_lines = [line for line in parsed["blockers"].splitlines() if line.strip() and line.strip() != "-" and line.strip() != "None"]
            if blocker:
                # Remove by exact text match (ignoring leading '- ')
                target = blocker.lstrip("- ").strip()
                blocker_lines = [
                    line for line in blocker_lines
                    if line.lstrip("- ").strip() != target
                ]
            elif blockers and len(blockers) > 0:
                # Remove first matching blocker from list
                target = blockers[0].lstrip("- ").strip()
                blocker_lines = [
                    line for line in blocker_lines
                    if line.lstrip("- ").strip() != target
                ]
            else:
                return "Error: blocker text or blockers list is required for removal."
            new_blockers = "\n".join(blocker_lines) if blocker_lines else "None"
            new_text = self._render_plan(
                parsed["goal"], parsed["steps"], new_blockers, parsed["completed"]
            )
            await self._file_write.execute(path=str(self.plan_file), content=new_text)
            return "Blocker removed."

        return f"Error: unknown operation '{operation}'"
