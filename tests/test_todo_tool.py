"""Tests for todo tool."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.tools.todo import TodoTool


@pytest.mark.asyncio
async def test_todo_get_plan() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = TodoTool(base_dir=tmpdir)
        result = await tool.execute(operation="get_plan")
        assert "Task Plan" in result


@pytest.mark.asyncio
async def test_todo_set_plan() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = TodoTool(base_dir=tmpdir)
        result = await tool.execute(
            operation="set_plan",
            goal="Build a web app",
            steps=["[ ] Setup project", "[ ] Write code"],
            blockers=["Need API key"],
            completed=["Research done"],
        )
        assert "updated" in result.lower() or "success" in result.lower()

        plan = tool.read_plan()
        assert "Build a web app" in plan
        assert "Setup project" in plan
        assert "Need API key" in plan
        assert "Research done" in plan


@pytest.mark.asyncio
async def test_todo_update_step() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = TodoTool(base_dir=tmpdir)
        await tool.execute(
            operation="set_plan",
            goal="Test goal",
            steps=["[ ] Step 1", "[ ] Step 2"],
        )
        result = await tool.execute(
            operation="update_step",
            step_index=0,
            step_status="completed",
        )
        assert "updated" in result.lower()

        plan = tool.read_plan()
        assert "[x] Step 1" in plan or "[x]" in plan


@pytest.mark.asyncio
async def test_todo_add_and_remove_blocker() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = TodoTool(base_dir=tmpdir)
        await tool.execute(
            operation="set_plan",
            goal="Test",
            steps=["[ ] Step 1"],
        )

        add_result = await tool.execute(
            operation="add_blocker",
            blocker="No internet",
        )
        assert "added" in add_result.lower()

        plan = tool.read_plan()
        assert "No internet" in plan

        remove_result = await tool.execute(
            operation="remove_blocker",
            blocker="No internet",
        )
        assert "removed" in remove_result.lower()

        plan = tool.read_plan()
        # After removal, blocker should not be in plan (or plan shows None)
        # Note: the remove logic checks exact match, so it should be gone
