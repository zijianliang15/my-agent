"""Tests for session manager message wrapping and chain format."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.session_manager import SessionManager


def test_wrap_messages_creates_chain() -> None:
    sm = SessionManager(base_dir=".agent_memory_test")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    wrapped = sm._wrap_messages(messages)

    assert len(wrapped) == 3
    # Each item has the required fields
    for item in wrapped:
        assert "uuid" in item
        assert "timestamp" in item
        assert "parentUuid" in item
        assert "isBoundary" in item
        assert "message" in item

    # Parent chain: first item has empty parent, others point to previous
    assert wrapped[0]["parentUuid"] == ""
    assert wrapped[1]["parentUuid"] == wrapped[0]["uuid"]
    assert wrapped[2]["parentUuid"] == wrapped[1]["uuid"]

    # No boundaries here
    assert all(item["isBoundary"] is False for item in wrapped)

    # Original messages preserved
    assert wrapped[0]["message"] == messages[0]
    assert wrapped[1]["message"] == messages[1]
    assert wrapped[2]["message"] == messages[2]


def test_wrap_messages_boundary_breaks_chain() -> None:
    sm = SessionManager(base_dir=".agent_memory_test")
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "[Context Boundary]"},
        {"role": "assistant", "content": "hi"},
    ]
    wrapped = sm._wrap_messages(messages)

    assert len(wrapped) == 3
    assert wrapped[0]["parentUuid"] == ""
    assert wrapped[0]["isBoundary"] is False

    # Boundary message breaks the chain
    assert wrapped[1]["isBoundary"] is True
    assert wrapped[1]["parentUuid"] == ""

    # Message after boundary points to boundary uuid
    assert wrapped[2]["isBoundary"] is False
    assert wrapped[2]["parentUuid"] == wrapped[1]["uuid"]

    # Boundary gets compactMeta describing the preserved range
    assert "compactMeta" in wrapped[1]
    # Preserved before boundary = [user "hello"] at index 0
    assert wrapped[1]["compactMeta"]["firstPreservedUuid"] == wrapped[0]["uuid"]
    assert wrapped[1]["compactMeta"]["lastPreservedUuid"] == wrapped[0]["uuid"]
    assert wrapped[1]["compactMeta"]["method"] == "auto"


def test_unwrap_messages_restores_original() -> None:
    sm = SessionManager(base_dir=".agent_memory_test")
    original = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    wrapped = sm._wrap_messages(original)
    restored = sm._unwrap_messages(wrapped)
    assert restored == original


def test_save_and_load_roundtrip(tmp_path: Any) -> None:
    sm = SessionManager(base_dir=tmp_path)
    session_id = sm.create_session()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    sm.append_messages(session_id, messages)

    loaded_messages, _, _ = sm.load_session(session_id)
    assert loaded_messages == messages


def test_save_and_load_with_boundary(tmp_path: Any) -> None:
    sm = SessionManager(base_dir=tmp_path)
    session_id = sm.create_session()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "[Context Boundary]"},
        {"role": "user", "content": "new"},
    ]
    sm.append_messages(session_id, messages)

    # load_session rebuilds memory view: system + last boundary + preserved + new
    loaded_messages, _, _ = sm.load_session(session_id)
    # Memory view: system + boundary + old (preserved) + new
    assert loaded_messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "[Context Boundary]"},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]


def test_messages_json_contains_wrapped_format(tmp_path: Any) -> None:
    sm = SessionManager(base_dir=tmp_path)
    session_id = sm.create_session()
    messages = [
        {"role": "user", "content": "hello"},
    ]
    sm.append_messages(session_id, messages)

    raw_file = sm.get_session_dir(session_id) / "messages.json"
    raw_data = json.loads(raw_file.read_text(encoding="utf-8"))

    assert isinstance(raw_data, list)
    assert len(raw_data) == 1
    item = raw_data[0]
    assert "uuid" in item
    assert "timestamp" in item
    assert "parentUuid" in item
    assert "isBoundary" in item
    assert item["message"] == {"role": "user", "content": "hello"}


def test_wrap_messages_boundary_with_compact_meta() -> None:
    sm = SessionManager(base_dir=".agent_memory_test")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old1"},
        {"role": "assistant", "content": "old2"},
        {"role": "user", "content": "[Context Boundary]", "_compact_meta": {"method": "manual"}},
        {"role": "user", "content": "new"},
    ]
    wrapped = sm._wrap_messages(messages)

    boundary = wrapped[3]
    assert boundary["isBoundary"] is True
    assert "compactMeta" in boundary
    # Preserved before boundary = [user "old1", assistant "old2"] at indices 1, 2
    assert boundary["compactMeta"]["firstPreservedUuid"] == wrapped[1]["uuid"]
    assert boundary["compactMeta"]["lastPreservedUuid"] == wrapped[2]["uuid"]
    assert boundary["compactMeta"]["method"] == "manual"

    # The internal _compact_meta should be popped from the raw message
    assert "_compact_meta" not in boundary["message"]


def test_wrap_messages_multiple_boundaries() -> None:
    sm = SessionManager(base_dir=".agent_memory_test")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "m1"},
        {"role": "user", "content": "[Context Boundary]"},
        {"role": "assistant", "content": "m2"},
        {"role": "user", "content": "[Context Boundary]"},
        {"role": "user", "content": "m3"},
    ]
    wrapped = sm._wrap_messages(messages)

    # First boundary: preserved before it = [user "m1"] at index 1
    assert wrapped[2]["isBoundary"] is True
    assert wrapped[2]["compactMeta"]["firstPreservedUuid"] == wrapped[1]["uuid"]
    assert wrapped[2]["compactMeta"]["lastPreservedUuid"] == wrapped[1]["uuid"]

    # Second boundary: preserved before it = [assistant "m2"] at index 3
    assert wrapped[4]["isBoundary"] is True
    assert wrapped[4]["compactMeta"]["firstPreservedUuid"] == wrapped[3]["uuid"]
    assert wrapped[4]["compactMeta"]["lastPreservedUuid"] == wrapped[3]["uuid"]


def test_messages_json_has_compactMeta(tmp_path: Any) -> None:
    sm = SessionManager(base_dir=tmp_path)
    session_id = sm.create_session()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old"},
        {"role": "user", "content": "[Context Boundary]", "_compact_meta": {"method": "auto"}},
        {"role": "user", "content": "new"},
    ]
    sm.append_messages(session_id, messages)

    raw_file = sm.get_session_dir(session_id) / "messages.json"
    raw_data = json.loads(raw_file.read_text(encoding="utf-8"))

    boundary_item = next(item for item in raw_data if item["isBoundary"])
    assert "compactMeta" in boundary_item
    assert boundary_item["compactMeta"]["method"] == "auto"
    assert "firstPreservedUuid" in boundary_item["compactMeta"]
    assert "lastPreservedUuid" in boundary_item["compactMeta"]


def test_append_messages_incremental(tmp_path: Any) -> None:
    sm = SessionManager(base_dir=tmp_path)
    session_id = sm.create_session()

    # First batch
    sm.append_messages(session_id, [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ])

    # Second batch
    sm.append_messages(session_id, [
        {"role": "assistant", "content": "hi"},
    ])

    raw_file = sm.get_session_dir(session_id) / "messages.json"
    raw_data = json.loads(raw_file.read_text(encoding="utf-8"))

    assert len(raw_data) == 3
    assert raw_data[0]["message"]["role"] == "system"
    assert raw_data[1]["message"]["role"] == "user"
    assert raw_data[2]["message"]["role"] == "assistant"
    # parentUuid chain should connect across batches
    assert raw_data[1]["parentUuid"] == raw_data[0]["uuid"]
    assert raw_data[2]["parentUuid"] == raw_data[1]["uuid"]
