"""FileEditTool - partial file modification via string replacement."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from .base import Tool


class FileEditInput(BaseModel):
    """Input schema for FileEditTool."""

    path: str = Field(..., description="Absolute or relative path to the file.")
    old_string: str = Field(..., description="The exact string to replace.")
    new_string: str = Field(..., description="The replacement string.")


class FileEditTool(Tool):
    """Edit a file by replacing a specific string. The old_string must appear exactly once."""

    name = "file_edit"
    description = "Replace a unique occurrence of old_string with new_string in a file."
    Input = FileEditInput
    can_parallel = False

    async def execute(self, *, path: str, old_string: str, new_string: str) -> str:
        try:
            file_path = Path(path).expanduser().resolve()
            if not file_path.exists():
                return f"Error: file not found: {path}"
            text = file_path.read_text(encoding="utf-8")
            count = text.count(old_string)
            if count == 0:
                return "Error: old_string not found in file."
            if count > 1:
                return f"Error: old_string appears {count} times in file. Must be unique."
            new_text = text.replace(old_string, new_string, 1)
            file_path.write_text(new_text, encoding="utf-8")
            return f"Successfully edited {file_path}"
        except Exception as e:
            return f"Error editing file: {e}"
