"""GrepTool - search file contents using grep/ripgrep."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from .base import Tool


class GrepInput(BaseModel):
    """Input schema for GrepTool."""

    pattern: str = Field(..., description="Regular expression or literal string to search.")
    path: str = Field(".", description="Directory or file to search in.")
    case_sensitive: bool = Field(True, description="Case sensitive search.")
    max_results: int = Field(50, description="Maximum number of results to return.")


class GrepTool(Tool):
    """Search file contents using ripgrep (rg) or grep."""

    name = "grep"
    description = "Search for a pattern in files. Uses ripgrep if available, otherwise grep."
    Input = GrepInput
    can_parallel = True

    async def execute(
        self,
        *,
        pattern: str,
        path: str = ".",
        case_sensitive: bool = True,
        max_results: int = 50,
    ) -> str:
        try:
            search_path = Path(path).expanduser().resolve()
            use_rg = shutil.which("rg") is not None

            cmd_parts: list[str] = []
            if use_rg:
                cmd_parts.append("rg")
                cmd_parts.extend(["--line-number", "--with-filename", "--no-heading"])
                if not case_sensitive:
                    cmd_parts.append("-i")
                cmd_parts.extend(["--max-count", str(max_results)])
                cmd_parts.extend(["-e", pattern, str(search_path)])
            else:
                cmd_parts.extend(["grep", "-r", "-n"])
                if not case_sensitive:
                    cmd_parts.append("-i")
                cmd_parts.extend(["--include=*"])
                cmd_parts.extend(["-e", pattern, str(search_path)])

            proc = await asyncio.create_subprocess_exec(
                *cmd_parts,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
            out = stdout.decode("utf-8", errors="replace").strip()
            err = stderr.decode("utf-8", errors="replace").strip()

            lines = out.splitlines()
            if len(lines) > max_results:
                lines = lines[:max_results]
                lines.append(f"\n... (truncated to {max_results} results)")
            result = "\n".join(lines)
            if not result:
                return f"No matches found for '{pattern}' in {search_path}"
            return result
        except asyncio.TimeoutError:
            return "Search timed out after 30 seconds."
        except Exception as e:
            return f"Error searching: {e}"
