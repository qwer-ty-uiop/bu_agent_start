"""JSON-backed session persistence for resuming conversations.

Each session is stored as one file ``<root>/<id>.json`` containing metadata,
the conversation messages (serialized Pydantic models), and the todo list.
Sensitive values in free text are redacted before writing, system prompts are
not stored (they are regenerated from the current configuration on load), and
dangling tool calls are repaired so restored histories stay valid for the LLM.
"""

from __future__ import annotations

import base64
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from bu_agent_sdk.llm.messages import (
    AssistantMessage,
    BaseMessage,
    DeveloperMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)

SCHEMA_VERSION = 1
_NAME_MAX_LEN = 40

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MESSAGE_CLASSES: dict[str, type[BaseMessage]] = {
    "user": UserMessage,
    "system": SystemMessage,
    "assistant": AssistantMessage,
    "tool": ToolMessage,
    "developer": DeveloperMessage,
}

# Text-bearing keys that may contain user data / tool output.
_TEXT_KEYS = frozenset({"content", "text", "arguments", "refusal", "thinking", "data", "message"})
_SECRET_PATTERNS = (
    re.compile(
        r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)"
        r"\s*[:=]\s*[\"']?)([A-Za-z0-9._~+/=-]{8,})"
    ),
    re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._~+/=-]{8,})"),
    re.compile(r"(?i)(sk-[A-Za-z0-9_-]{16,})"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _redact_text(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            text = pattern.sub(lambda m: m.group(1) + "[REDACTED]", text)
        else:
            text = pattern.sub("[REDACTED]", text)
    return text


def _redact_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact secrets in free-text fields only."""
    if isinstance(value, dict):
        return {k: _redact_value(v, key=k) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(v, key=key) for v in value]
    if isinstance(value, str) and (key is None or key in _TEXT_KEYS):
        return _redact_text(value)
    return value


def _to_jsonable(obj: Any) -> Any:
    """Convert Pydantic models and bytes into JSON-safe structures."""
    if isinstance(obj, BaseModel):
        return _to_jsonable(obj.model_dump())
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes_b64__": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _from_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        if set(obj) == {"__bytes_b64__"} and isinstance(obj["__bytes_b64__"], str):
            return base64.b64decode(obj["__bytes_b64__"])
        return {k: _from_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_jsonable(v) for v in obj]
    return obj


def _message_to_dict(message: BaseMessage) -> dict[str, Any]:
    """Serialize one message; destroyed tool results keep only their placeholder."""
    if isinstance(message, ToolMessage) and message.destroyed:
        message = message.model_copy(
            update={
                "content": message.placeholder or "<removed to save context>",
                "placeholder": None,
            }
        )
    data = _to_jsonable(message)
    assert isinstance(data, dict)
    return _redact_value(data)


def serialize_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Serialize conversation messages, excluding the regenerated SystemMessage."""
    return [_message_to_dict(m) for m in messages if not isinstance(m, SystemMessage)]


def deserialize_messages(items: list[Any]) -> tuple[list[BaseMessage], list[str]]:
    """Rebuild messages by role; skip malformed entries without aborting."""
    restored: list[BaseMessage] = []
    warnings: list[str] = []
    for index, raw in enumerate(items, 1):
        try:
            if not isinstance(raw, dict):
                raise ValueError("entry is not an object")
            role = raw.get("role")
            cls = _MESSAGE_CLASSES.get(role) if isinstance(role, str) else None
            if cls is None:
                raise ValueError(f"unknown role {role!r}")
            data = _from_jsonable(raw)
            assert isinstance(data, dict)
            restored.append(cls.model_validate(data))
        except (ValueError, ValidationError, TypeError, KeyError) as exc:
            warnings.append(f"Skipped malformed message #{index}: {exc}")
    return _repair_tool_pairs(restored), warnings


def _repair_tool_pairs(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drop orphan tool results and incomplete assistant tool-call blocks.

    OpenAI-compatible APIs require every ``tool_calls`` entry to be answered by
    a matching ``ToolMessage`` before any new user/assistant turn. If the
    process stopped mid-turn, truncate the unfinished block so the restored
    history is accepted and no completed tool call is executed twice.
    """
    result: list[BaseMessage] = []
    pending: set[str] = set()
    assistant_idx = 0

    def drop_incomplete() -> None:
        nonlocal pending
        if pending:
            del result[assistant_idx:]
            pending = set()

    for msg in messages:
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            drop_incomplete()
            assistant_idx = len(result)
            result.append(msg)
            pending = {tc.id for tc in msg.tool_calls}
        elif isinstance(msg, ToolMessage):
            if msg.tool_call_id in pending:
                pending.discard(msg.tool_call_id)
                result.append(msg)
            # else: orphan tool result, skip
        else:
            drop_incomplete()
            result.append(msg)
    drop_incomplete()
    return result


@dataclass
class SessionRecord:
    """In-memory representation of one persisted session."""

    id: str
    name: str
    created_at: str
    updated_at: str
    messages: list[BaseMessage] = field(default_factory=list)
    todos: list[dict[str, Any]] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": serialize_messages(self.messages),
            "todos": self.todos,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> tuple["SessionRecord", list[str]]:
        if not isinstance(payload, dict):
            raise ValueError("session payload is not an object")
        session_id = payload.get("id")
        if not isinstance(session_id, str) or not _SAFE_ID.match(session_id):
            raise ValueError("invalid session id in payload")
        messages, warnings = deserialize_messages(payload.get("messages") or [])
        raw_todos = payload.get("todos") or []
        todos = [dict(t) for t in raw_todos if isinstance(t, dict)]
        if len(todos) != len(raw_todos):
            warnings.append("Skipped malformed todo entries.")
        return (
            cls(
                id=session_id,
                name=str(payload.get("name") or "Untitled session"),
                created_at=str(payload.get("created_at") or _utc_now()),
                updated_at=str(payload.get("updated_at") or _utc_now()),
                messages=messages,
                todos=todos,
            ),
            warnings,
        )


def derive_name(messages: list[BaseMessage], fallback: str = "New session") -> str:
    """Build a short session name from the first user message."""
    for msg in messages:
        if isinstance(msg, UserMessage):
            text = " ".join(msg.text.split())
            if text:
                return text[:_NAME_MAX_LEN] + ("..." if len(text) > _NAME_MAX_LEN else "")
    return fallback


class SessionStore:
    """Manages JSON session files under one directory."""

    def __init__(self, directory: Path | str):
        self.root = Path(directory).resolve()
        self.warnings: list[str] = []

    def _path(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not _SAFE_ID.match(session_id):
            raise ValueError(f"Invalid session id: {session_id!r}")
        path = (self.root / f"{session_id}.json").resolve()
        if path.parent != self.root:
            raise ValueError(f"Invalid session id: {session_id!r}")
        return path

    def _atomic_write(self, path: Path, payload: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, path)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def create(self, name: str | None = None) -> SessionRecord:
        now = _utc_now()
        record = SessionRecord(
            id="s-" + uuid.uuid4().hex[:12],
            name=name or "New session",
            created_at=now,
            updated_at=now,
        )
        self.save(record)
        return record

    def save(self, record: SessionRecord) -> None:
        record.updated_at = _utc_now()
        self._atomic_write(self._path(record.id), record.to_payload())

    def load(self, session_id: str) -> SessionRecord | None:
        try:
            path = self._path(session_id)
        except ValueError as exc:
            self.warnings.append(str(exc))
            return None
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            record, warnings = SessionRecord.from_payload(payload)
            self.warnings.extend(warnings)
            return record
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            self.warnings.append(f"Cannot load session '{session_id}': {exc}")
            return None

    def append(
        self,
        session_id: str,
        new_messages: list[BaseMessage],
        *,
        name: str | None = None,
        todos: list[dict[str, Any]] | None = None,
    ) -> SessionRecord | None:
        record = self.load(session_id)
        if record is None:
            return None
        record.messages.extend(
            m for m in new_messages if not isinstance(m, SystemMessage)
        )
        if name is not None:
            record.name = name
        elif record.name == "New session":
            record.name = derive_name(record.messages)
        if todos is not None:
            record.todos = todos
        self.save(record)
        return record

    def list_sessions(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return summaries
        for path in sorted(self.root.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                record, warnings = SessionRecord.from_payload(payload)
                self.warnings.extend(warnings)
                summaries.append(
                    {
                        "id": record.id,
                        "name": record.name,
                        "created_at": record.created_at,
                        "updated_at": record.updated_at,
                        "message_count": len(record.messages),
                    }
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
                self.warnings.append(f"Skipped unreadable session file '{path.name}': {exc}")
        summaries.sort(key=lambda s: s["updated_at"], reverse=True)
        return summaries

    def rename(self, session_id: str, name: str) -> SessionRecord | None:
        record = self.load(session_id)
        if record is None:
            return None
        record.name = name
        self.save(record)
        return record

    def delete(self, session_id: str) -> bool:
        try:
            path = self._path(session_id)
        except ValueError as exc:
            self.warnings.append(str(exc))
            return False
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            self.warnings.append(f"Cannot delete session '{session_id}': {exc}")
            return False
