"""FileWriteTool - create or overwrite files."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from .base import Tool


class FileWriteInput(BaseModel):
    """Input schema for FileWriteTool."""

    path: str = Field(..., description="Absolute or relative path to the file.")
    content: str = Field(..., description="Full content to write.")


class FileWriteTool(Tool):
    """Create a new file or overwrite an existing file."""

    name = "file_write"
    description = "Write content to a file. Creates parent directories if needed. Overwrites existing files."
    Input = FileWriteInput
    can_parallel = False

    async def execute(self, *, path: str, content: str) -> str:
        try:
            file_path = Path(path).expanduser().resolve()
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            return f"Successfully wrote {len(content)} characters to {file_path}"
        except Exception as e:
            return f"Error writing file: {e}"
