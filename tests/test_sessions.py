"""Tests for session persistence, tool-call pairing repair and redaction."""

from pathlib import Path

from bu_agent_sdk.llm.messages import (
    AssistantMessage,
    Function,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from bu_agent_sdk.sessions.store import (
    SessionStore,
    _redact_text,
    deserialize_messages,
    serialize_messages,
)


def _assistant_call(call_id: str) -> AssistantMessage:
    return AssistantMessage(
        content=None,
        tool_calls=[
            ToolCall(
                id=call_id,
                function=Function(name="read", arguments='{"file_path": "a.txt"}'),
            )
        ],
    )


def _tool_result(call_id: str, content: str = "ok") -> ToolMessage:
    return ToolMessage(tool_call_id=call_id, tool_name="read", content=content)


def test_serialize_skips_system_and_roundtrips():
    messages = [
        SystemMessage(content="system prompt"),
        UserMessage(content="hello"),
        AssistantMessage(content="hi"),
    ]
    payload = serialize_messages(messages)
    assert [m["role"] for m in payload] == ["user", "assistant"]

    restored, warnings = deserialize_messages(payload)
    assert warnings == []
    assert [m.role for m in restored] == ["user", "assistant"]
    assert restored[0].content == "hello"


def test_repair_keeps_complete_tool_roundtrip():
    messages = [UserMessage(content="read it"), _assistant_call("call-1"), _tool_result("call-1")]
    restored, warnings = deserialize_messages(serialize_messages(messages))
    assert warnings == []
    assert [m.role for m in restored] == ["user", "assistant", "tool"]


def test_repair_drops_incomplete_tool_call_block():
    messages = [UserMessage(content="read it"), _assistant_call("call-1")]
    restored, _ = deserialize_messages(serialize_messages(messages))
    assert [m.role for m in restored] == ["user"]


def test_repair_drops_orphan_tool_result():
    messages = [
        UserMessage(content="read it"),
        _tool_result("call-missing"),
        AssistantMessage(content="done"),
    ]
    restored, _ = deserialize_messages(serialize_messages(messages))
    assert [m.role for m in restored] == ["user", "assistant"]


def test_repair_drops_earlier_block_when_next_turn_starts():
    messages = [
        UserMessage(content="first"),
        _assistant_call("call-1"),
        UserMessage(content="second"),
    ]
    restored, _ = deserialize_messages(serialize_messages(messages))
    assert [m.role for m in restored] == ["user", "user"]


def test_redact_text_masks_secrets():
    text = "API_KEY=sk-abcdefghijklmnopqrstuvwxyz and token=supersecret123"
    redacted = _redact_text(text)
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in redacted
    assert "supersecret123" not in redacted
    assert "[REDACTED]" in redacted
    assert _redact_text("Bearer abcdefgh12345678") == "Bearer [REDACTED]"


def test_serialized_user_secret_is_redacted():
    payload = serialize_messages([UserMessage(content="password: mysecretpassword")])
    assert "mysecretpassword" not in payload[0]["content"]


def test_store_create_save_load_and_reject_bad_id(tmp_path: Path):
    store = SessionStore(tmp_path)
    record = store.create("demo")
    store.append(record.id, [UserMessage(content="hello")])
    loaded = store.load(record.id)
    assert loaded is not None
    assert loaded.name == "demo"
    assert len(loaded.messages) == 1

    assert store.load("../escape") is None
    assert any("Invalid session id" in w for w in store.warnings)
