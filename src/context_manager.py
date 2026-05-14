"""Context compression with semantic summarization.

When token usage exceeds 85% of the model's max context window, the middle
portion of non-system messages is summarized by the LLM. System messages are
never compressed. The most recent messages (up to ~15% of the context window)
are always preserved intact.

Original messages are archived to the filesystem before being replaced.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .llm.base import LLMClient
from .tools.file_write import FileWriteTool


def _approximate_tokens(text: str) -> int:
    """Fallback token estimator when tiktoken is unavailable or model is non-OpenAI.
    CJK chars ≈ 1.5 tokens, ASCII ≈ 0.3 tokens.
    """
    total = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            total += 15  # scaled integer to avoid float
        elif ch.isascii():
            total += 3
        else:
            total += 10
    return total // 10


def _extract_message_info(msg: dict[str, Any]) -> tuple[str, str, list[str]]:
    """Extract (role, content, tool_names) from a message dict."""
    role = msg.get("role", "unknown")
    content = msg.get("content", "") or ""
    tool_names: list[str] = []

    if role == "assistant" and msg.get("tool_calls"):
        tool_names = [
            tc.get("function", {}).get("name", "?")
            for tc in msg["tool_calls"]
            if tc.get("function", {}).get("name")
        ]

    if role == "tool":
        name = msg.get("name")
        if name:
            tool_names = [name]

    return role, content, tool_names


def _split_system_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split messages into (system_messages, non_system_messages)."""
    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]
    return system_msgs, other_msgs


def _format_messages_as_markdown(messages: list[dict[str, Any]]) -> str:
    """Convert a list of messages to a human-readable Markdown archive."""
    lines = [f"# Archived Conversation – {datetime.now(timezone.utc).isoformat()}\n"]
    for idx, m in enumerate(messages, 1):
        role, content, tool_names = _extract_message_info(m)
        lines.append(f"## Message {idx}")
        lines.append(f"**Role**: {role}")

        if tool_names and role == "assistant":
            lines.append(f"**Tool Calls**: {', '.join(tool_names)}")

        lines.append(f"**Content**:")
        lines.append("```")
        lines.append(content)
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


class ContextManager:
    """Manages message history compression with filesystem archiving."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        max_context_window: int = 8000,
        archive_dir: str | Path | None = None,
        notes_file: str | Path | None = None,
    ) -> None:
        self.llm = llm
        self.max_context_window = max_context_window
        self.compress_threshold = int(max_context_window * 0.85)
        self.preserve_threshold = int(max_context_window * 0.15)
        self.last_compress_round = 0
        self._encoding = None

        # Directory for archived conversation slices
        if archive_dir is None:
            archive_dir = Path(".agent_memory/archive/conversations")
        self._archive_dir = Path(archive_dir)
        self._archive_dir.mkdir(parents=True, exist_ok=True)
        self._file_write = FileWriteTool()

        self.notes_file = Path(notes_file) if notes_file else None

    # ------------------------------------------------------------------
    # Token estimation
    # ------------------------------------------------------------------

    def _get_encoding(self):
        if self._encoding is None:
            self._encoding = False  # default to unavailable
            try:
                import concurrent.futures
                import tiktoken

                def _load():
                    for enc_name in ("o200k_base", "cl100k_base"):
                        try:
                            return tiktoken.get_encoding(enc_name)
                        except KeyError:
                            continue
                    return tiktoken.encoding_for_model("gpt-4o")

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(_load)
                    self._encoding = future.result(timeout=3)
            except Exception:
                self._encoding = False  # sentinel: unavailable
        return self._encoding

    def estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Estimate total tokens for a message list."""
        enc = self._get_encoding()
        if enc is False:
            # tiktoken unavailable → char-based fallback
            total = 0
            for msg in messages:
                for key, value in msg.items():
                    total += _approximate_tokens(str(value))
                total += 4  # per-message overhead
            total += 2  # reply overhead
            return total

        total = 0
        for msg in messages:
            total += 4  # per-message overhead
            for key, value in msg.items():
                total += len(enc.encode(str(key)))
                total += len(enc.encode(str(value)))
        total += 2  # reply overhead
        return total

    def estimate_tokens_for_message(self, msg: dict[str, Any]) -> int:
        """Estimate tokens for a single message."""
        enc = self._get_encoding()
        if enc is False:
            total = 0
            for key, value in msg.items():
                total += _approximate_tokens(str(value))
            total += 4
            return total

        total = 4
        for key, value in msg.items():
            total += len(enc.encode(str(key)))
            total += len(enc.encode(str(value)))
        return total

    # ------------------------------------------------------------------
    # Archiving
    # ------------------------------------------------------------------

    async def _archive_messages(self, messages: list[dict[str, Any]]) -> str:
        """Write messages to the filesystem and return the file path.

        The returned path is relative so the LLM can file_read it.
        """
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_{ts}.md"
        filepath = self._archive_dir / filename

        md = _format_messages_as_markdown(messages)
        await self._file_write.execute(path=str(filepath), content=md)
        return str(filepath)

    # ------------------------------------------------------------------
    # Compression logic
    # ------------------------------------------------------------------

    def _should_compress(self, messages: list[dict[str, Any]], actual_total_tokens: int | None = None) -> bool:
        """Check if summarization should be triggered."""
        if actual_total_tokens is not None:
            return actual_total_tokens > self.compress_threshold
        current_tokens = self.estimate_tokens(messages)
        return current_tokens > self.compress_threshold

    def _format_for_summary(self, messages: list[dict[str, Any]]) -> str:
        lines = []
        for m in messages:
            role, content, tool_names = _extract_message_info(m)
            if tool_names and role == "assistant":
                content += f" [called: {', '.join(tool_names)}]"
            if role == "tool":
                content = content[:500] + ("..." if len(content) > 500 else "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    async def _generate_summary(self, messages: list[dict[str, Any]]) -> str:
        """Ask LLM to summarize a slice of messages along 5 dimensions."""
        if self.llm is None:
            return "(earlier context omitted)"

        text = self._format_for_summary(messages)
        summary_prompt = [
            {
                "role": "system",
                "content": (
                    "请对以下对话内容进行总结。这段对话因为上下文长度限制需要被压缩为摘要，"
                    "以便后续继续参考。请按照以下维度进行总结：\n\n"
                    "(1) 用户意图：用户想要agent做什么\n"
                    "(2) 关键设计：大模型给出的建设性回答和重要决策\n"
                    "(3) 工具结果简介：用了什么工具做了什么事情（可以省略中间步骤），"
                    "工具调用的结果保存到了哪个文件中\n"
                    "(4) 错误处理：中间过程遇到什么错误，最后是怎么解决的\n"
                    "(5) 当前计划：有哪些计划，完成进展怎么样，下一步计划做什么\n\n"
                    "请用简洁的 bullet points 输出，保留关键事实、文件路径和未决问题。"
                ),
            },
            {"role": "user", "content": text},
        ]

        summary = ""
        async for chunk in self.llm.stream_chat(
            messages=summary_prompt,
            tools=None,
            system=None,
        ):
            if chunk.type == "content":
                summary += chunk.content
            # Ignore any unexpected tool_calls during summarization
        return summary.strip() or "(earlier context omitted)"

    def _select_messages_to_compress(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Split messages into (system, to_compress, preserved).

        - system: all system messages (never compressed).
        - preserved: recent non-system messages whose token sum <= ~15% of max context.
        - to_compress: everything in between.
        """
        system_msgs, other_msgs = _split_system_messages(messages)

        if not other_msgs:
            return system_msgs, [], []

        # Walk backwards from the end of non-system messages,
        # accumulating tokens until we hit the preserve threshold.
        preserved: list[dict[str, Any]] = []
        preserved_tokens = 0
        for i in range(len(other_msgs) - 1, -1, -1):
            msg_tokens = self.estimate_tokens_for_message(other_msgs[i])
            # If adding this message would exceed the preserve threshold,
            # and we already have at least one message preserved, stop.
            # But we always preserve the very last message to avoid empty tail.
            if preserved_tokens + msg_tokens > self.preserve_threshold and preserved:
                break
            preserved.insert(0, other_msgs[i])
            preserved_tokens += msg_tokens

        to_compress = other_msgs[: len(other_msgs) - len(preserved)]
        return system_msgs, to_compress, preserved

    async def _compress_by_summary(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Replace old messages with a summary, keeping recent messages intact.

        Returns (removed_original_messages, new_messages_list).
        """
        system_msgs, to_compress, preserved = self._select_messages_to_compress(messages)

        if not to_compress:
            return [], messages  # nothing old enough to compress

        summary = await self._generate_summary(to_compress)
        # Persist summary to notes so knowledge survives compression
        await self._append_summary_to_notes(summary)
        # Record total rounds at the moment of compression for interval check
        self.last_compress_round = sum(
            1 for m in messages if m.get("role") == "user"
        )

        new_messages = system_msgs + [
            {
                "role": "user",
                "content": f"[Context Summary]\n{summary}",
            },
            *preserved,
        ]
        return to_compress, new_messages

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def _append_summary_to_notes(self, summary: str) -> None:
        """Append a conversation summary to the persistent notes file."""
        if not self.notes_file:
            return

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        entry = (
            f"\n## Conversation summary ({timestamp})\n"
            f"{summary}\n"
        )

        current = ""
        if self.notes_file.exists():
            current = self.notes_file.read_text(encoding="utf-8")
        else:
            current = "# Notes\n\n"

        await self._file_write.execute(
            path=str(self.notes_file), content=current + entry
        )

    async def compress(
        self, messages: list[dict[str, Any]], force: bool = False, actual_total_tokens: int | None = None
    ) -> list[dict[str, Any]]:
        """Run context compression with filesystem archiving.

        Before any message is dropped from context, it is written to
        the archive directory so the full history remains recoverable.

        Args:
            messages: Current conversation messages.
            force: If True, always trigger summarization regardless
                   of token thresholds (useful for manual /compact).
            actual_total_tokens: If provided, use the actual token count
                   from the LLM API instead of estimation.
        """
        if not force and not self._should_compress(messages, actual_total_tokens):
            return messages

        removed, messages = await self._compress_by_summary(messages)
        if removed:
            path = await self._archive_messages(removed)
            # Embed the archive reference directly into the summary message
            # so the LLM sees the summary and the pointer together.
            for i, m in enumerate(messages):
                content = m.get("content", "") or ""
                if m.get("role") == "user" and "[Context Summary]" in content:
                    messages[i] = {
                        **m,
                        "content": (
                            content
                            + f"\n\n[Full conversation history archived to '{path}'. "
                            + f"Read with: file_read path='{path}']"
                        ),
                    }
                    break

        return messages
