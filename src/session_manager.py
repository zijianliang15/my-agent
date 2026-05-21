"""Session management for the agent.

Each run creates a new session with a unique ID and its own memory directory.
Recent sessions are tracked in an index file for quick resumption.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MAX_SESSIONS = 50


class SessionManager:
    """Manages conversation sessions: creation, persistence, listing, loading."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(".agent_memory").resolve()
        self.sessions_dir = self.base_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.base_dir / "sessions_index.json"

    @staticmethod
    def _new_session_id() -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:6]
        return f"{ts}_{uid}"

    @staticmethod
    def _to_disk_order(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert in-memory order to on-disk append order.

        Memory order : system → boundary → summary → preserved → new.
        Disk order   : system → preserved → boundary → summary → new.
        """
        system_msgs: list[dict[str, Any]] = []
        boundary_msgs: list[dict[str, Any]] = []
        summary_msgs: list[dict[str, Any]] = []
        other_msgs: list[dict[str, Any]] = []
        for m in messages:
            content = m.get("content", "") or ""
            is_boundary = content.startswith("[Context Boundary]")
            is_summary = content.startswith("[Context Summary]")
            if m.get("role") == "system" and not is_boundary:
                system_msgs.append(m)
            elif is_boundary:
                boundary_msgs.append(m)
            elif is_summary:
                summary_msgs.append(m)
            else:
                other_msgs.append(m)
        return system_msgs + other_msgs + boundary_msgs + summary_msgs

    @staticmethod
    def _wrap_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Wrap raw messages into the chain format stored in messages.json.

        Each entry contains uuid, timestamp, parentUuid, isBoundary and the
        original message payload.  Boundary messages break the parent chain
        (parentUuid is set to "").  Boundary items also receive a compactMeta
        block describing the preserved range and the trigger method.
        """
        wrapped: list[dict[str, Any]] = []
        prev_uuid = ""
        for msg in messages:
            is_boundary = (msg.get("content") or "").startswith("[Context Boundary]")
            msg_uuid = str(uuid.uuid4())
            parent_uuid = "" if is_boundary else prev_uuid
            wrapped.append(
                {
                    "uuid": msg_uuid,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "parentUuid": parent_uuid,
                    "isBoundary": is_boundary,
                    "message": msg,
                }
            )
            prev_uuid = msg_uuid

        # Second pass: fill compactMeta for boundaries
        for i, item in enumerate(wrapped):
            if not item["isBoundary"]:
                continue
            compact_meta = item["message"].pop("_compact_meta", None)
            # Determine preserved range: messages immediately BEFORE the boundary,
            # stopping at system, another boundary, or a summary.
            first_idx: int | None = None
            for j in range(i - 1, -1, -1):
                if wrapped[j]["message"].get("role") == "system":
                    break
                if wrapped[j]["isBoundary"]:
                    break
                content = wrapped[j]["message"].get("content", "") or ""
                if content.startswith("[Context Summary]"):
                    break
                first_idx = j
            if first_idx is not None:
                item["compactMeta"] = {
                    "firstPreservedUuid": wrapped[first_idx]["uuid"],
                    "lastPreservedUuid": wrapped[i - 1]["uuid"],
                    "method": compact_meta.get("method", "auto") if isinstance(compact_meta, dict) else "auto",
                }
            else:
                item["compactMeta"] = {
                    "firstPreservedUuid": None,
                    "lastPreservedUuid": None,
                    "method": compact_meta.get("method", "auto") if isinstance(compact_meta, dict) else "auto",
                }
        return wrapped

    @staticmethod
    def _unwrap_messages(wrapped: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Restore raw message list from the wrapped chain format."""
        return [item["message"] for item in wrapped]

    @staticmethod
    def _rebuild_memory_view(wrapped: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rebuild the in-memory message order from the on-disk wrapped chain.

        On disk the order is append-only: old messages → preserved → boundary →
        summary → new messages.  In memory we need:
        system → boundary → summary → preserved → new.
        """
        # Find last boundary
        last_boundary_idx = -1
        for i, item in enumerate(wrapped):
            if item["isBoundary"]:
                last_boundary_idx = i

        if last_boundary_idx < 0:
            # No boundary yet – return everything as-is
            return [dict(item) for item in wrapped]

        # Summary should sit right after the boundary
        summary_idx = last_boundary_idx + 1
        if summary_idx >= len(wrapped) or not (
            (wrapped[summary_idx]["message"].get("content") or "").startswith("[Context Summary]")
        ):
            summary_idx = -1

        # Collect preserved range via compactMeta (preserved lives BEFORE boundary on disk)
        boundary_item = wrapped[last_boundary_idx]
        compact_meta = boundary_item.get("compactMeta", {})
        first_uuid = compact_meta.get("firstPreservedUuid")
        last_uuid = compact_meta.get("lastPreservedUuid")

        uuid_map = {item["uuid"]: item for item in wrapped}
        preserved_items: list[dict[str, Any]] = []
        if first_uuid and last_uuid and first_uuid in uuid_map and last_uuid in uuid_map:
            current_uuid = last_uuid
            preserved_items.append(dict(uuid_map[current_uuid]))
            while current_uuid != first_uuid:
                item = uuid_map.get(current_uuid)
                if not item or not item.get("parentUuid"):
                    break
                current_uuid = item["parentUuid"]
                if current_uuid not in uuid_map:
                    break
                preserved_items.append(dict(uuid_map[current_uuid]))
            preserved_items.reverse()

        # Messages that come after summary/boundary on disk are truly new
        new_items: list[dict[str, Any]] = []
        start_idx = summary_idx + 1 if summary_idx >= 0 else last_boundary_idx + 1
        for j in range(start_idx, len(wrapped)):
            new_items.append(dict(wrapped[j]))

        # Assemble memory order (exclude boundary from system_items to avoid duplication)
        system_items = [
            dict(item)
            for item in wrapped
            if item["message"].get("role") == "system" and not item["isBoundary"]
        ]
        memory_wrapped = system_items
        memory_wrapped.append(dict(boundary_item))
        if summary_idx >= 0:
            memory_wrapped.append(dict(wrapped[summary_idx]))
        memory_wrapped.extend(preserved_items)
        memory_wrapped.extend(new_items)

        # Recalculate parentUuid so the chain reflects the new order
        prev_uuid = ""
        for item in memory_wrapped:
            if item["message"].get("role") == "system":
                item["parentUuid"] = ""
            else:
                item["parentUuid"] = prev_uuid
            prev_uuid = item["uuid"]

        return memory_wrapped

    def create_session(self) -> str:
        """Create a new session directory and return its ID."""
        session_id = self._new_session_id()
        session_dir = self.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "archive").mkdir(exist_ok=True)

        metadata = {
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_active_at": datetime.now(timezone.utc).isoformat(),
            "message_count": 0,
            "token_count": 0,
            "description": "(new session)",
        }
        self._write_metadata(session_id, metadata)
        self._update_index(metadata)
        return session_id

    def get_session_dir(self, session_id: str) -> Path:
        return self.sessions_dir / session_id

    def overwrite_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Overwrite messages.json with a fresh wrapped list.

        Used after context compression so that boundary compactMeta can be
        computed against the full message list.
        """
        session_dir = self.get_session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        messages_file = session_dir / "messages.json"
        disk_order = self._to_disk_order(messages)
        wrapped = self._wrap_messages(disk_order)
        messages_file.write_text(
            json.dumps(wrapped, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def append_messages(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
    ) -> None:
        """Append raw messages to the on-disk messages.json chain.

        Existing entries are preserved; new entries are wrapped and linked
        via parentUuid to the tail of the existing chain.
        """
        if not messages:
            return

        session_dir = self.get_session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        messages_file = session_dir / "messages.json"

        if messages_file.exists():
            raw_data = json.loads(messages_file.read_text(encoding="utf-8"))
            if raw_data and isinstance(raw_data, list) and isinstance(raw_data[0], dict) and "message" in raw_data[0]:
                existing = raw_data
            else:
                existing = self._wrap_messages(raw_data)
        else:
            existing = []

        new_wrapped = self._wrap_messages(messages)

        # Re-link parentUuid so the new chain connects to the existing tail
        if existing:
            last_uuid = existing[-1]["uuid"]
            for item in new_wrapped:
                if item["message"].get("role") == "system":
                    item["parentUuid"] = ""
                    last_uuid = item["uuid"]
                else:
                    item["parentUuid"] = last_uuid
                    last_uuid = item["uuid"]

        combined = existing + new_wrapped
        messages_file.write_text(
            json.dumps(combined, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def save_session(
        self,
        session_id: str,
        conversation: list[dict[str, Any]] | None = None,
        extra_metadata: dict[str, Any] | None = None,
        message_count: int = 0,
    ) -> None:
        """Persist conversation and update metadata for a session.

        Messages are maintained separately via append_messages().
        """
        session_dir = self.get_session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)

        if conversation is not None:
            conversation_file = session_dir / "conversation.json"
            conversation_file.write_text(
                json.dumps(conversation, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        metadata = self._read_metadata(session_id)
        metadata["last_active_at"] = datetime.now(timezone.utc).isoformat()
        metadata["message_count"] = message_count
        if extra_metadata:
            metadata.update(extra_metadata)
        # Sync usage.total_tokens to token_count for index consistency
        usage = metadata.get("usage", {})
        if isinstance(usage, dict) and usage.get("total_tokens"):
            metadata["token_count"] = usage["total_tokens"]
        self._write_metadata(session_id, metadata)
        self._update_index(metadata)

    def load_session(
        self, session_id: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Load memory messages, conversation and metadata for a session.

        Returns:
            memory_messages: Reconstructed in-memory view (system + last boundary +
                summary + preserved + new messages).
            conversation: Conversation log.
            metadata: Session metadata.
        """
        session_dir = self.get_session_dir(session_id)
        messages_file = session_dir / "messages.json"
        conversation_file = session_dir / "conversation.json"
        metadata = self._read_metadata(session_id)

        if messages_file.exists():
            raw_data = json.loads(messages_file.read_text(encoding="utf-8"))
            # Detect new wrapped chain format vs legacy flat format
            if raw_data and isinstance(raw_data, list) and isinstance(raw_data[0], dict) and "message" in raw_data[0]:
                wrapped = raw_data
                memory_wrapped = self._rebuild_memory_view(wrapped)
                memory_messages = self._unwrap_messages(memory_wrapped)
            else:
                memory_messages = raw_data  # backward compatibility
        else:
            memory_messages = []

        if conversation_file.exists():
            conversation = json.loads(conversation_file.read_text(encoding="utf-8"))
        else:
            conversation = []
        return memory_messages, conversation, metadata

    def list_sessions(self, limit: int = MAX_SESSIONS) -> list[dict[str, Any]]:
        """Return recent sessions sorted by last_active_at desc."""
        index = self._read_index()
        index.sort(key=lambda x: x.get("last_active_at", ""), reverse=True)
        return index[:limit]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session directory and remove it from the index.

        Returns True if the session was found and deleted, False otherwise.
        """
        session_dir = self.get_session_dir(session_id)
        if not session_dir.exists():
            return False

        import shutil

        shutil.rmtree(session_dir)

        index = self._read_index()
        index = [e for e in index if e.get("session_id") != session_id]
        self._write_index(index)
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_metadata(self, session_id: str) -> dict[str, Any]:
        path = self.get_session_dir(session_id) / "metadata.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _write_metadata(self, session_id: str, metadata: dict[str, Any]) -> None:
        path = self.get_session_dir(session_id) / "metadata.json"
        path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _read_index(self) -> list[dict[str, Any]]:
        if self.index_file.exists():
            return json.loads(self.index_file.read_text(encoding="utf-8"))
        return []

    def _write_index(self, index: list[dict[str, Any]]) -> None:
        self.index_file.write_text(
            json.dumps(index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _update_index(self, metadata: dict[str, Any]) -> None:
        index = self._read_index()
        # Remove existing entry with same session_id
        index = [e for e in index if e.get("session_id") != metadata["session_id"]]
        # Add new entry (keep only key fields to keep index small)
        index_entry = {
            "session_id": metadata["session_id"],
            "created_at": metadata.get("created_at", ""),
            "last_active_at": metadata.get("last_active_at", ""),
            "message_count": metadata.get("message_count", 0),
            "description": metadata.get("description", ""),
        }
        index.append(index_entry)
        # Sort by last_active_at desc and keep MAX_SESSIONS
        index.sort(key=lambda x: x.get("last_active_at", ""), reverse=True)
        index = index[:MAX_SESSIONS]
        self._write_index(index)

    @staticmethod
    def _extract_description(messages: list[dict[str, Any]]) -> str:
        for m in messages:
            if m.get("role") == "user" and m.get("content"):
                content = str(m["content"]).strip()
                if content:
                    return content[:60] + "..." if len(content) > 60 else content
        return "(empty session)"
