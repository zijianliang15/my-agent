"""Tests for tool implementations."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.tools import BashTool, FileEditTool, FileReadTool, FileWriteTool, GrepTool


@pytest.mark.asyncio
async def test_bash_tool() -> None:
    tool = BashTool()
    result = await tool.execute(command="echo hello")
    assert "hello" in result


@pytest.mark.asyncio
async def test_file_read_write() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.txt"
        write_tool = FileWriteTool()
        read_tool = FileReadTool()

        result = await write_tool.execute(path=str(path), content="line1\nline2\nline3")
        assert "Successfully wrote" in result

        result = await read_tool.execute(path=str(path), offset=1, limit=2)
        assert "line1" in result
        assert "line2" in result
        assert "line3" not in result


@pytest.mark.asyncio
async def test_file_edit() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.txt"
        path.write_text("hello world")

        tool = FileEditTool()
        result = await tool.execute(path=str(path), old_string="world", new_string="universe")
        assert "Successfully edited" in result
        assert path.read_text() == "hello universe"


@pytest.mark.asyncio
async def test_grep_tool() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.txt"
        path.write_text("foo bar\nbaz qux\nfoo again")

        tool = GrepTool()
        result = await tool.execute(pattern="foo", path=str(tmpdir))
        assert "foo" in result
