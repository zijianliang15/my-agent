"""BashTool - execute shell commands."""

from __future__ import annotations

import asyncio
import shlex

from pydantic import BaseModel, Field

from .base import Tool


class BashInput(BaseModel):
    """Input schema for BashTool."""

    command: str = Field(..., description="The shell command to execute.")
    timeout: int = Field(60, description="Timeout in seconds.")


class BashTool(Tool):
    """Execute shell commands and return stdout/stderr."""

    name = "bash"
    description = "Execute a shell command in the current working directory."
    Input = BashInput
    can_parallel = True

    async def execute(self, *, command: str, timeout: int = 60) -> str:
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            out = stdout.decode("utf-8", errors="replace").strip()
            err = stderr.decode("utf-8", errors="replace").strip()
            result = ""
            if out:
                result += f"STDOUT:\n{out}\n"
            if err:
                result += f"STDERR:\n{err}\n"
            if proc.returncode != 0:
                result += f"Exit code: {proc.returncode}\n"
            return result.strip() or "(no output)"
        except asyncio.TimeoutError:
            proc.kill()
            return f"Command timed out after {timeout} seconds."
        except Exception as e:
            return f"Error: {e}"
