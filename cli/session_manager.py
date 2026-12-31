"""Temporary (forked) session management for the CLI.

A temporary session is an in-memory copy of the active agent: it inherits the
conversation context (deep-copied messages, todos and transcript blocks) but
owns its agent instance, workspace context and UI state. Temporary sessions are
never persisted and are discarded on ``/close`` or when the CLI exits.
"""

from __future__ import annotations

import asyncio
import copy
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from cli.tui import TranscriptView
from tools import SandboxContext, get_sandbox_context
from tools.bash import close_sessions
from tools.todos import clear_todos, export_todos, import_todos


class SessionError(Exception):
    """Raised when a session operation cannot be performed."""


@dataclass
class SessionRuntime:
    """Everything needed to run and display one session."""

    id: str
    kind: str  # "main" | "temp"
    label: str
    agent: Any
    ctx: Any
    transcript: TranscriptView
    source_id: str | None = None
    persisted: bool = False
    session_record: Any = None
    created_at: float = field(default_factory=time.time)
    step_number: int = 0
    task: asyncio.Task | None = None
    status_message: str = ""
    plain_printed: int = 0


def is_busy(runtime: SessionRuntime) -> bool:
    """Return True if the runtime has a running task other than the caller."""
    task = runtime.task
    if task is None or task.done():
        return False
    try:
        current = asyncio.current_task()
    except RuntimeError:
        current = None
    return task is not current


def _cleanup_runtime(runtime: SessionRuntime) -> None:
    with suppress(Exception):
        close_sessions(runtime.ctx)
    with suppress(Exception):
        clear_todos(runtime.ctx)


async def _stop_runtime(runtime: SessionRuntime) -> None:
    """Cancel the runtime's running task (unless it is the caller) and clean up."""
    task = runtime.task
    if task is not None and not task.done() and task is not asyncio.current_task():
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
    _cleanup_runtime(runtime)


def default_fork_factory(
    source: SessionRuntime,
    new_id: str,
    label: str,
    transcript: TranscriptView,
) -> SessionRuntime:
    """Build a forked runtime from ``source`` without touching its state."""
    ctx = source.ctx
    if isinstance(ctx, SandboxContext):
        fork_ctx: Any = SandboxContext(
            root_dir=ctx.root_dir,
            working_dir=ctx.working_dir,
            session_id=new_id,
            conversation_id=new_id,
        )
    else:
        fork_ctx = copy.copy(ctx)
        fork_ctx.conversation_id = new_id
        if hasattr(fork_ctx, "session_id"):
            fork_ctx.session_id = new_id
    with suppress(Exception):
        import_todos(fork_ctx, export_todos(ctx))

    fork_method = getattr(source.agent, "fork", None)
    if fork_method is not None:
        overrides = dict(getattr(source.agent, "dependency_overrides", None) or {})
        if isinstance(ctx, SandboxContext):
            overrides[get_sandbox_context] = lambda: fork_ctx
        fork_agent = fork_method(
            dependency_overrides=overrides if overrides else None
        )
    else:
        # Test doubles without Agent.fork(): fall back to a deep copy.
        fork_agent = copy.deepcopy(source.agent)

    return SessionRuntime(
        id=new_id,
        kind="temp",
        label=label,
        agent=fork_agent,
        ctx=fork_ctx,
        transcript=transcript,
        persisted=False,
    )


ForkFactory = Callable[
    [SessionRuntime, str, str, TranscriptView], SessionRuntime
]


class SessionManager:
    """Registry of the persistent main session plus temporary forks."""

    MAX_TEMPS = 8

    def __init__(
        self,
        main: SessionRuntime,
        *,
        fork_factory: ForkFactory | None = None,
    ) -> None:
        self.main = main
        self.temps: dict[str, SessionRuntime] = {}
        self.active_id = main.id
        self._fork_factory = fork_factory or default_fork_factory

    @property
    def active(self) -> SessionRuntime:
        runtime = self.get(self.active_id)
        if runtime is None:
            self.active_id = self.main.id
            return self.main
        return runtime

    def get(self, session_id: str) -> SessionRuntime | None:
        if session_id in (self.main.id, "main"):
            return self.main
        return self.temps.get(session_id)

    def resolve(self, target: str) -> SessionRuntime:
        target = (target or "").strip()
        if target in (self.main.id, "main", "0"):
            return self.main
        if target in self.temps:
            return self.temps[target]
        matches = [
            runtime for tid, runtime in self.temps.items() if tid.startswith(target)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SessionError(f"Ambiguous session id '{target}'.")
        raise SessionError(f"Session '{target}' not found.")

    def fork(self, label: str | None = None) -> SessionRuntime:
        source = self.active
        if is_busy(source):
            raise SessionError(
                "Cannot fork while the session is running. Interrupt it first."
            )
        if len(self.temps) >= self.MAX_TEMPS:
            raise SessionError(
                f"Too many temporary sessions (max {self.MAX_TEMPS}). "
                "Close one with /close first."
            )
        new_id = "t-" + uuid.uuid4().hex[:8]
        source_label = "main" if source.kind == "main" else source.id
        clean_label = (label or "").strip() or f"fork of {source_label}"
        transcript = source.transcript.clone()
        runtime = self._fork_factory(source, new_id, clean_label, transcript)
        runtime.source_id = source.id
        # Non-TUI mode: cloned history was already printed by the source.
        runtime.plain_printed = len(transcript.blocks)
        self.temps[new_id] = runtime
        self.active_id = new_id
        return runtime

    def switch(self, target: str) -> SessionRuntime:
        runtime = self.resolve(target)
        self.active_id = runtime.id
        return runtime

    async def close(self, session_id: str) -> SessionRuntime:
        target = (session_id or "").strip()
        if target in ("", self.main.id, "main", "0"):
            raise SessionError(
                "Cannot close the main session; use exit or Ctrl+D to quit."
            )
        runtime = self.resolve(target)
        if runtime.kind == "main":
            raise SessionError(
                "Cannot close the main session; use exit or Ctrl+D to quit."
            )
        await _stop_runtime(runtime)
        self.temps.pop(runtime.id, None)
        if self.active_id == runtime.id:
            source = self.temps.get(runtime.source_id or "")
            self.active_id = source.id if source is not None else self.main.id
        return self.active

    async def aclose_temps(self) -> None:
        """Cancel running forks and release their background resources."""
        for runtime in list(self.temps.values()):
            await _stop_runtime(runtime)
        self.temps.clear()
        self.active_id = self.main.id
