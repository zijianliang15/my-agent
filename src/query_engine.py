"""Query Engine - LLM interaction loop with tool calling."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from .context import build_system_prompt
from .context_manager import ContextManager
from .llm.base import LLMClient, ToolCallChunk, UsageInfo
from .llm.model_config import get_model_context_window
from .permissions import PermissionManager
from .session_manager import SessionManager
from .tools.base import ToolRegistry
from .ui.console import ConsoleUI
from .workspace_memory import WorkspaceMemory


class QueryEngine:
    """Orchestrates the conversation loop with an LLM and tools."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        permissions: PermissionManager,
        ui: ConsoleUI,
        workspace_memory: WorkspaceMemory | None = None,
        session_manager: SessionManager | None = None,
        session_id: str | None = None,
        max_context_window: int | None = None,
        provider: str = "openai",
        max_tool_rounds: int = 10,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.permissions = permissions
        self.ui = ui
        self.messages: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.session_manager = session_manager
        self.session_id = session_id
        self._total_usage = UsageInfo()
        self.max_tool_rounds = max_tool_rounds

        if max_context_window is None:
            max_context_window = get_model_context_window(provider, llm.model)

        self.max_context_window = max_context_window

        if session_manager is not None and session_id is not None:
            self._init_session_memory()
        else:
            # Legacy path (e.g. tests) without session persistence
            self.workspace_memory = workspace_memory
            memory_status = workspace_memory.get_status_text() if workspace_memory else None
            self.system_prompt = build_system_prompt(memory_status=memory_status)
            archive_dir = (
                workspace_memory.base_dir / "archive" / "conversations"
                if workspace_memory
                else None
            )
            notes_file = workspace_memory.notes_file if workspace_memory else None
            self.context_manager = ContextManager(
                llm=llm,
                max_context_window=max_context_window,
                archive_dir=archive_dir,
                notes_file=notes_file,
            )

    def _init_session_memory(self) -> None:
        """Initialise workspace memory and context manager for the current session."""
        session_dir = self.session_manager.get_session_dir(self.session_id)
        self.workspace_memory = WorkspaceMemory(base_dir=session_dir)
        memory_status = self.workspace_memory.get_status_text()
        self.system_prompt = build_system_prompt(memory_status=memory_status)
        archive_dir = self.workspace_memory.base_dir / "archive" / "conversations"
        notes_file = self.workspace_memory.notes_file
        self.context_manager = ContextManager(
            llm=self.llm,
            max_context_window=self.max_context_window,
            archive_dir=archive_dir,
            notes_file=notes_file,
        )

    def load_session(self, session_id: str) -> None:
        """Switch to a different session, loading its context."""
        if self.session_manager is None:
            self.ui.print_error("Session manager not available.")
            return
        # Only save current session if we are actually switching to a different session
        if self.session_id is not None and self.session_id != session_id:
            self._save_session()
        self.session_id = session_id
        messages, history, metadata = self.session_manager.load_session(session_id)
        self.messages = messages
        self.history = history
        # Restore total usage if available
        usage_meta = metadata.get("usage", {})
        if usage_meta:
            self._total_usage = UsageInfo(
                prompt_tokens=usage_meta.get("prompt_tokens", 0),
                completion_tokens=usage_meta.get("completion_tokens", 0),
                total_tokens=usage_meta.get("total_tokens", 0),
            )
        self._init_session_memory()
        self._save_session()

    def _save_session(self) -> None:
        if self.session_manager is not None and self.session_id is not None:
            extra_metadata = {
                "usage": {
                    "prompt_tokens": self._total_usage.prompt_tokens,
                    "completion_tokens": self._total_usage.completion_tokens,
                    "total_tokens": self._total_usage.total_tokens,
                }
            }
            self.session_manager.save_session(
                self.session_id, self.messages, history=self.history, extra_metadata=extra_metadata
            )

    def _record_round(
        self, user_input: str, assistant_reply: str, tools: list[str]
    ) -> None:
        """Append a round summary to history, keeping only the last 50."""
        self.history.append(
            {
                "user": user_input,
                "assistant": assistant_reply,
                "tools": tools,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if len(self.history) > 50:
            self.history = self.history[-50:]

    def _accumulate_usage(self) -> None:
        """Accumulate the last LLM call's usage into session totals."""
        if self.llm.last_usage:
            self._total_usage.prompt_tokens += self.llm.last_usage.prompt_tokens
            self._total_usage.completion_tokens += self.llm.last_usage.completion_tokens
            self._total_usage.total_tokens += self.llm.last_usage.total_tokens

    async def run(self, user_input: str) -> None:
        """Process a single user turn, handling any tool calls."""
        self.messages.append({"role": "user", "content": user_input})

        # Inject workspace memory context (plan, notes) before compression
        if self.workspace_memory is not None:
            wm = self.workspace_memory

            # 1. Extract old plan content from existing messages
            old_plan_content: str | None = None
            for m in self.messages:
                if wm.is_workspace_memory_msg(m) and m.get("content", "").startswith("[Task Plan]\n"):
                    old_plan_content = wm.extract_plan_text_from_msg(m)
                    break

            # 2. Read latest plan file
            new_plan_content = wm.read_plan()

            # 3. If plan changed, archive old version + record changes to notes
            if old_plan_content is not None and old_plan_content.strip() != new_plan_content.strip():
                await wm.archive_plan_history(old_plan_content, new_plan_content)

            # 4. Remove stale workspace memory system messages to prevent accumulation
            self.messages = [m for m in self.messages if not wm.is_workspace_memory_msg(m)]

            # 5. Inject latest plan + notes
            mem_context = wm.load_context_for_prompt()
            sys_count = sum(1 for m in self.messages if m.get("role") == "system")
            for idx, msg in enumerate(mem_context):
                self.messages.insert(sys_count + idx, msg)

        # Context compression (semantic summarization when over 85% threshold)
        self.messages = await self.context_manager.compress(self.messages)

        tools_used: list[str] = []
        assistant_reply = ""
        tool_rounds = 0

        while True:
            tool_calls: list[ToolCallChunk] = []
            current_call: dict[str, Any] | None = None

            assistant_content = ""
            async for chunk in self.llm.stream_chat(
                messages=self.messages,
                tools=self.tools.definitions(),
                system=self.system_prompt,
            ):
                await asyncio.sleep(0)  # yield control to allow cancellation
                if chunk.type == "content":
                    assistant_content += chunk.content
                    self.ui.print_stream(chunk.content)
                elif chunk.type == "tool_call":
                    # Accumulate partial tool calls
                    if chunk.id and chunk.name:
                        if current_call:
                            tool_calls.append(
                                ToolCallChunk(
                                    id=current_call["id"],
                                    name=current_call["name"],
                                    arguments=current_call.get("arguments", ""),
                                )
                            )
                        current_call = {"id": chunk.id, "name": chunk.name, "arguments": chunk.arguments or ""}
                    elif current_call and chunk.arguments:
                        current_call["arguments"] += chunk.arguments

            if current_call:
                tool_calls.append(
                    ToolCallChunk(
                        id=current_call["id"],
                        name=current_call["name"],
                        arguments=current_call.get("arguments", ""),
                    )
                )

            # Accumulate actual token usage from this LLM call
            self._accumulate_usage()

            if not tool_calls:
                self.ui.print_stream("\n")
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_content}
                if self.llm.reasoning_content:
                    assistant_msg["reasoning_content"] = self.llm.reasoning_content
                    self.llm.reasoning_content = None
                self.messages.append(assistant_msg)
                assistant_reply = assistant_content
                break

            tool_rounds += 1
            if tool_rounds >= self.max_tool_rounds:
                self.ui.print_error(
                    f"\n[Tool loop limit reached] The agent has already used tools {tool_rounds} times. "
                    f"Stopping further tool calls to prevent an infinite loop."
                )
                # Force the LLM to answer without tools by injecting a system reminder
                self.messages.append({
                    "role": "system",
                    "content": (
                        "You have already used many tool calls. Stop calling tools now. "
                        "Answer the user directly based on the information you already have. "
                        "If you still cannot answer, honestly tell the user what you tried and why you cannot complete the request."
                    ),
                })
                # Re-run ONE final time without tools to force a text answer
                assistant_content = ""
                async for chunk in self.llm.stream_chat(
                    messages=self.messages,
                    tools=None,
                    system=self.system_prompt,
                ):
                    await asyncio.sleep(0)
                    if chunk.type == "content":
                        assistant_content += chunk.content
                        self.ui.print_stream(chunk.content)
                self.ui.print_stream("\n")
                assistant_msg = {"role": "assistant", "content": assistant_content}
                if self.llm.reasoning_content:
                    assistant_msg["reasoning_content"] = self.llm.reasoning_content
                    self.llm.reasoning_content = None
                self.messages.append(assistant_msg)
                assistant_reply = assistant_content
                break

            # Execute tools
            self.ui.print_tool_calls(tool_calls)
            tool_results: list[dict[str, Any]] = []
            todo_plan_changed = False
            todo_change_summary = ""

            for call in tool_calls:
                tools_used.append(call.name)
                tool = self.tools.get(call.name)
                if tool is None:
                    result = f"Error: unknown tool '{call.name}'"
                else:
                    try:
                        args = json.loads(call.arguments) if call.arguments else {}
                    except json.JSONDecodeError:
                        result = f"Error: invalid JSON arguments for {call.name}"
                        args = {}
                        tool = None

                if tool is not None:
                    approved = await self.permissions.check(call.name, args)
                    if not approved:
                        result = f"Tool '{call.name}' was denied by user."
                    else:
                        try:
                            result = await tool.execute(**args)
                        except Exception as e:
                            result = f"Error executing {call.name}: {e}"

                # Detect todo tool plan changes
                if call.name == "todo":
                    op = args.get("operation", "")
                    if op in ("set_plan", "update_step", "add_blocker", "remove_blocker"):
                        todo_plan_changed = True
                        todo_change_summary = str(result)[:500]

                # Offload long results to filesystem instead of stuffing context
                from .result_offload import (
                    ALLOWLIST,
                    TRUNCATE_LIMIT,
                    offload_result,
                    should_offload,
                    truncate_content,
                )

                if should_offload(result, call.name):
                    result = await offload_result(call.name, result)
                elif call.name not in ALLOWLIST and len(result) > TRUNCATE_LIMIT:
                    # Truncate without offloading for non-allowlisted tools
                    result = truncate_content(result) + (
                        "\n\n[Content truncated due to length. "
                        "Use file_read to read the full file if applicable.]"
                    )

                self.ui.print_tool_result(call.name, result)
                tool_results.append(
                    {
                        "tool_call_id": call.id,
                        "role": "tool",
                        "name": call.name,
                        "content": result,
                    }
                )

            # Append assistant's tool_calls placeholder and results
            # OpenAI format expects assistant message with tool_calls
            assistant_tool_calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }
                for call in tool_calls
            ]
            assistant_msg = {"role": "assistant", "content": None, "tool_calls": assistant_tool_calls}
            if self.llm.reasoning_content:
                assistant_msg["reasoning_content"] = self.llm.reasoning_content
                self.llm.reasoning_content = None
            self.messages.append(assistant_msg)
            self.messages.extend(tool_results)

            # If todo plan changed, inject a user message so the LLM is aware
            if todo_plan_changed:
                self.messages.append({
                    "role": "user",
                    "content": (
                        f"[Plan Update] 任务计划已更新。\n"
                        f"{todo_change_summary}\n"
                        f"请根据最新计划继续执行任务。"
                    ),
                })

        self._record_round(user_input, assistant_reply, tools_used)
        self._save_session()
