"""Result offloading - manage long tool results by archiving to filesystem.

Rules:
- Only tools in ALLOWLIST may have their results offloaded.
- file_read is explicitly excluded to avoid infinite read loops.
- file_write, file_edit, and todo are excluded because their results are
  typically short status messages; even if long, offloading them is rarely useful.
- For non-allowlisted tools, results are still truncated to TRUNCATE_LIMIT
  to prevent context overflow, but they are NOT written to files.

Flow:
1. Truncate content to TRUNCATE_LIMIT (preserving head + tail).
2. If tool is in ALLOWLIST and truncated length still exceeds OFFLOAD_THRESHOLD,
   save the FULL original content to a file and return a reference + preview.
3. Otherwise, return the truncated content directly.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .tools.file_write import FileWriteTool

# Content is truncated to this length first.
TRUNCATE_LIMIT = 10_000

# After truncation, if length still exceeds this, the FULL original content
# is offloaded to a file (for allowlisted tools only).
OFFLOAD_THRESHOLD = 6_000

# Tools whose results MAY be offloaded to filesystem.
ALLOWLIST = {
    "bash",
    "grep",
    "web_extract",
}


def truncate_content(content: str, limit: int = TRUNCATE_LIMIT) -> str:
    """Truncate content, preserving head and tail with a marker in between."""
    if len(content) <= limit:
        return content
    head = limit // 2
    tail = limit // 4
    return (
        content[:head]
        + f"\n\n... [{len(content) - head - tail} chars truncated] ...\n\n"
        + content[-tail:]
    )


def should_offload(content: str, tool_name: str) -> bool:
    """Determine whether a tool result should be offloaded to filesystem.

    1. Tool must be in ALLOWLIST.
    2. After truncating to TRUNCATE_LIMIT, content must still exceed OFFLOAD_THRESHOLD.
    """
    if tool_name not in ALLOWLIST:
        return False
    truncated = truncate_content(content, TRUNCATE_LIMIT)
    return len(truncated) > OFFLOAD_THRESHOLD


async def offload_result(tool_name: str, content: str) -> str:
    """Save full original content to archive and return a file reference with preview."""
    archive_dir = Path(".agent_memory/archive")
    archive_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{tool_name}_{ts}.md"
    filepath = archive_dir / filename

    file_write = FileWriteTool()
    header = f"# {tool_name} result ({ts})\n\n"
    await file_write.execute(path=str(filepath), content=header + content)

    try:
        rel_path = str(filepath.relative_to(Path.cwd()))
    except ValueError:
        rel_path = str(filepath)

    preview = truncate_content(content, OFFLOAD_THRESHOLD)

    return (
        f"[Result offloaded to file due to length ({len(content)} chars). "
        f"Read with: file_read path='{rel_path}']\n\n"
        f"Preview:\n{preview}"
    )
