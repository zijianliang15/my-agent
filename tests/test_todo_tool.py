"""Tests for in-memory todo tool."""

from __future__ import annotations

import pytest

from src.tools.todo import TodoTool


@pytest.mark.asyncio
async def test_todo_list_empty() -> None:
    tool = TodoTool()
    result = await tool.execute(operation="list")
    assert "empty" in result.lower() or "Current TODOs" in result


@pytest.mark.asyncio
async def test_todo_add_and_list() -> None:
    tool = TodoTool()
    result = await tool.execute(operation="add", content="First task")
    assert "Added TODO #1" in result
    assert "First task" in result

    result = await tool.execute(operation="add", content="Second task")
    assert "Added TODO #2" in result

    result = await tool.execute(operation="list")
    assert "First task" in result
    assert "Second task" in result


@pytest.mark.asyncio
async def test_todo_update() -> None:
    tool = TodoTool()
    await tool.execute(operation="add", content="Task to update")
    result = await tool.execute(operation="update", todo_id=1, status="completed")
    assert "Updated TODO #1" in result
    assert "[x]" in result


@pytest.mark.asyncio
async def test_todo_delete() -> None:
    tool = TodoTool()
    await tool.execute(operation="add", content="Task to delete")
    result = await tool.execute(operation="delete", todo_id=1)
    assert "Deleted TODO #1" in result

    result = await tool.execute(operation="list")
    assert "empty" in result.lower()


@pytest.mark.asyncio
async def test_todo_set_plan() -> None:
    tool = TodoTool()
    result = await tool.execute(
        operation="set_plan",
        steps=["[ ] Step 1", "[x] Step 2", "[ ] Step 3"],
    )
    assert "Plan set with 3 todos" in result
    assert "Step 1" in result
    assert "Step 2" in result
    assert "Step 3" in result
    # Step 2 was [x] so it should be completed
    assert "[x]" in result


@pytest.mark.asyncio
async def test_todo_update_not_found() -> None:
    tool = TodoTool()
    result = await tool.execute(operation="update", todo_id=99, status="completed")
    assert "not found" in result.lower()


@pytest.mark.asyncio
async def test_todo_delete_not_found() -> None:
    tool = TodoTool()
    result = await tool.execute(operation="delete", todo_id=99)
    assert "not found" in result.lower()
