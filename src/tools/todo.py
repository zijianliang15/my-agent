"""Todo tool for in-memory task management.

Each session has its own todo list maintained by this tool.
Todos are injected into the conversation context as user messages.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .base import Tool


class TodoToolInput(BaseModel):
    """Input schema for the todo tool."""

    operation: Literal[
        "add", "update", "delete", "list", "set_plan"
    ] = Field(
        ...,
        description=(
            "add: create a new todo item. "
            "update: change status or content of an existing todo by id. "
            "delete: remove a todo by id. "
            "list: show all todos. "
            "set_plan: replace entire list with new items (backward-compatible)."
        ),
    )
    content: str | None = Field(
        None, description="Content text for add or update operations."
    )
    todo_id: int | None = Field(
        None, description="Todo ID (for update or delete)."
    )
    status: Literal["pending", "in_progress", "completed"] | None = Field(
        None, description="Status for update operation."
    )
    # Backward-compatible fields for set_plan
    goal: str | None = None
    steps: list[str] | None = None
    blockers: list[str] | None = None
    completed: list[str] | None = None


class TodoTool(Tool):
    """In-memory todo list manager."""

    name = "todo"
    description = (
        "Manage the session's todo list. Use this tool to create, update, or track tasks. "
        "IMPORTANT: Whenever you encounter a task that requires 3 or more steps, "
        "or involves multiple different tools, you MUST use this todo tool first. "
        "Operations: add, update, delete, list, set_plan. "
        "The todo list is automatically shown in your context before every reply."
    )
    Input = TodoToolInput
    can_parallel = False

    def __init__(self) -> None:
        self.todos: list[dict[str, Any]] = []
        self._next_id = 1

    def _format_todos(self) -> str:
        lines = ["Current TODOs:"]
        for todo in self.todos:
            icon = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}.get(
                todo["status"], "[ ]"
            )
            lines.append(f"  {icon} #{todo['id']}: {todo['content']}")
        if not self.todos:
            lines.append("  (empty)")
        return "\n".join(lines)

    async def execute(
        self,
        operation: str,
        content: str | None = None,
        todo_id: int | None = None,
        status: str | None = None,
        goal: str | None = None,
        steps: list[str] | None = None,
        blockers: list[str] | None = None,
        completed: list[str] | None = None,
    ) -> str:
        if operation == "list":
            return self._format_todos()

        if operation == "add":
            if not content:
                return "Error: content is required for add."
            todo = {
                "id": self._next_id,
                "content": content,
                "status": status or "pending",
            }
            self._next_id += 1
            self.todos.append(todo)
            return f"Added TODO #{todo['id']}: {content}\n{self._format_todos()}"

        if operation == "update":
            if todo_id is None:
                return "Error: todo_id is required for update."
            for todo in self.todos:
                if todo["id"] == todo_id:
                    if status:
                        todo["status"] = status
                    if content:
                        todo["content"] = content
                    return f"Updated TODO #{todo_id}.\n{self._format_todos()}"
            return f"Error: TODO #{todo_id} not found."

        if operation == "delete":
            if todo_id is None:
                return "Error: todo_id is required for delete."
            for i, todo in enumerate(self.todos):
                if todo["id"] == todo_id:
                    removed = self.todos.pop(i)
                    return f"Deleted TODO #{todo_id}: {removed['content']}\n{self._format_todos()}"
            return f"Error: TODO #{todo_id} not found."

        if operation == "set_plan":
            self.todos = []
            self._next_id = 1
            items = []
            if steps:
                for step in steps:
                    s = step.strip()
                    if s.startswith("[x] "):
                        items.append({"content": s[4:], "status": "completed"})
                    elif s.startswith("[ ] "):
                        items.append({"content": s[4:], "status": "pending"})
                    else:
                        items.append({"content": s, "status": "pending"})
            # Also include completed items if provided
            if completed:
                for c in completed:
                    s = c.strip()
                    if s.startswith("[x] "):
                        items.append({"content": s[4:], "status": "completed"})
                    elif s.startswith("[ ] "):
                        items.append({"content": s[4:], "status": "pending"})
                    else:
                        items.append({"content": s, "status": "completed"})
            for item in items:
                self.todos.append({"id": self._next_id, **item})
                self._next_id += 1
            return f"Plan set with {len(self.todos)} todos.\n{self._format_todos()}"

        return f"Error: unknown operation '{operation}'"
