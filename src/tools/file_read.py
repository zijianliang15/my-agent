"""FileReadTool - read file contents."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from .base import Tool


class FileReadInput(BaseModel):
    """Input schema for FileReadTool."""

    path: str = Field(..., description="Absolute or relative path to the file.")
    offset: int = Field(1, description="Start line number (1-based).")
    limit: int = Field(100, description="Maximum number of lines to read.")


class FileReadTool(Tool):
    """Read the contents of a file (text or image)."""

    name = "file_read"
    description = "Read a file from disk. For text files, returns contents. For images, returns base64 (if supported by LLM)."
    Input = FileReadInput
    can_parallel = True

    async def execute(self, *, path: str, offset: int = 1, limit: int = 100) -> str:
        try:
            file_path = Path(path).expanduser().resolve()
            if not file_path.exists():
                return f"Error: file not found: {path}"
            if not file_path.is_file():
                return f"Error: not a file: {path}"

            # Simple text read
            text = file_path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            start = max(0, offset - 1)
            end = start + limit
            selected = lines[start:end]
            result = "\n".join(selected)
            if end < len(lines):
                result += f"\n\n... ({len(lines) - end} more lines)"
            return result
        except Exception as e:
            return f"Error reading file: {e}"
