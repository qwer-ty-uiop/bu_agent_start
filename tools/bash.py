"""Bash command execution tool with background sessions."""

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated

from bu_agent_sdk.tools import Depends, tool
from tools.common import decode_bytes_smart, truncate_middle
from tools.sandbox import SandboxContext, get_sandbox_context

MAX_SESSIONS = 16
SESSION_TTL_SECONDS = 600


@dataclass
class _Session:
    proc: subprocess.Popen
    stdout: bytearray = field(default_factory=bytearray)
    stderr: bytearray = field(default_factory=bytearray)
    lock: threading.Lock = field(default_factory=threading.Lock)
    stdout_sent: int = 0
    stderr_sent: int = 0
    created_at: float = field(default_factory=time.time)


def _drain(stream, buffer: bytearray, lock: threading.Lock) -> None:
    reader = getattr(stream, "read1", None) or stream.read
    try:
        for chunk in iter(lambda: reader(4096), b""):
            with lock:
                buffer.extend(chunk)
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _spawn(command: str, cwd: str) -> subprocess.Popen:
    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        **kwargs,
    )


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()


def _cleanup_sessions(sessions: dict[str, _Session]) -> None:
    now = time.time()
    for sid in list(sessions):
        session = sessions[sid]
        if session.proc.poll() is None and now - session.created_at > SESSION_TTL_SECONDS:
            _terminate(session.proc)
        if session.proc.poll() is not None:
            _take_new(session)
            del sessions[sid]
    # Evict finished sessions first, then the oldest running ones.
    for sid in list(sessions):
        if len(sessions) <= MAX_SESSIONS:
            break
        if sessions[sid].proc.poll() is not None:
            del sessions[sid]
    while len(sessions) > MAX_SESSIONS:
        sid = next(iter(sessions))
        _terminate(sessions[sid].proc)
        del sessions[sid]


def close_sessions(ctx: SandboxContext) -> None:
    """Terminate and forget all background bash sessions owned by a context."""
    sessions = ctx.bash_sessions
    for session in list(sessions.values()):
        _terminate(session.proc)
    sessions.clear()


def _format_stream(raw: bytes, max_output_chars: int) -> str:
    text, encoding, error, _confidence = decode_bytes_smart(raw)
    if text is None:
        return f"(undecodable output: {error})"
    body = truncate_middle(text.strip(), max_output_chars) or "(empty)"
    if encoding != "utf-8":
        body += f" [encoding: {encoding}]"
    return body


def _take_new(session: _Session) -> tuple[bytes, bytes]:
    with session.lock:
        stdout_new = bytes(session.stdout[session.stdout_sent:])
        stderr_new = bytes(session.stderr[session.stderr_sent:])
        session.stdout_sent = len(session.stdout)
        session.stderr_sent = len(session.stderr)
    return stdout_new, stderr_new


def _format_snapshot(
    session: _Session,
    session_id: str | None,
    max_output_chars: int,
    *,
    cancelled: bool = False,
) -> str:
    stdout_new, stderr_new = _take_new(session)
    exit_code = session.proc.poll()
    if cancelled:
        header = f"Session {session_id} cancelled (exit code: {exit_code})"
    elif exit_code is not None:
        status = "succeeded" if exit_code == 0 else "failed"
        header = f"Exit code: {exit_code} ({status})"
    else:
        header = f"Status: running (session_id={session_id})"
    hint = (
        ""
        if exit_code is not None or cancelled
        else f"\n... [hint: call bash_poll with session_id={session_id} to get more output or cancel]"
    )
    return (
        f"{header}\n"
        f"STDOUT:\n{_format_stream(stdout_new, max_output_chars)}\n"
        f"STDERR:\n{_format_stream(stderr_new, max_output_chars)}{hint}"
    )


@tool(
    "Execute a shell command with exit code, separate streams and background sessions",
    ephemeral=3,
)
async def bash(
    command: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    timeout: int = 30,
    max_output_chars: int = 10000,
    yield_time: float = 10.0,
) -> str:
    """Run a shell command in the sandbox working directory.

    Args:
        command: Shell command to execute.
        ctx: Sandbox context injected by the framework.
        timeout: Maximum total runtime in seconds (default: 30, max: 120).
        max_output_chars: Character budget per stream (default: 10000, max: 50000).
        yield_time: Seconds to wait before returning a background session_id (default: 10).
    """
    if timeout < 1 or timeout > 120:
        return "Error: timeout must be between 1 and 120 seconds."
    if max_output_chars < 500 or max_output_chars > 50000:
        return "Error: max_output_chars must be between 500 and 50000."
    if yield_time <= 0 or yield_time > timeout:
        return "Error: yield_time must be > 0 and <= timeout."

    sessions = ctx.bash_sessions
    _cleanup_sessions(sessions)
    try:
        proc = _spawn(command, str(ctx.working_dir))
    except Exception as exc:
        return f"Exit code: None (failed to start)\nError: {exc}"

    session = _Session(proc=proc)
    session_id = uuid.uuid4().hex[:8]
    sessions[session_id] = session
    for stream, buffer in ((proc.stdout, session.stdout), (proc.stderr, session.stderr)):
        threading.Thread(target=_drain, args=(stream, buffer, session.lock), daemon=True).start()

    wait_time = min(yield_time, timeout)
    try:
        await asyncio.to_thread(proc.wait, wait_time)
    except subprocess.TimeoutExpired:
        pass

    if proc.poll() is not None:
        result = _format_snapshot(session, None, max_output_chars)
        sessions.pop(session_id, None)
        return result

    if yield_time >= timeout:
        await asyncio.to_thread(_terminate, proc)
        result = (
            f"Exit code: None (timed out after {timeout}s; process terminated)\n"
            + _format_snapshot(session, None, max_output_chars)
        )
        sessions.pop(session_id, None)
        return result

    return _format_snapshot(session, session_id, max_output_chars)


@tool("Poll or cancel a background command session started by bash", ephemeral=3)
async def bash_poll(
    session_id: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    timeout: float = 5.0,
    max_output_chars: int = 10000,
    cancel: bool = False,
) -> str:
    """Read new output from a background session or terminate it.

    Args:
        session_id: Identifier returned by bash when a command became background.
        ctx: Sandbox context injected by the framework.
        timeout: Seconds to wait for new output (default: 5, max: 60).
        max_output_chars: Character budget per stream (default: 10000, max: 50000).
        cancel: Terminate the running command instead of polling.
    """
    if timeout <= 0 or timeout > 60:
        return "Error: timeout must be > 0 and <= 60 seconds."
    if max_output_chars < 500 or max_output_chars > 50000:
        return "Error: max_output_chars must be between 500 and 50000."

    sessions = ctx.bash_sessions
    session = sessions.get(session_id)
    if session is None:
        return f"Unknown or expired session_id: {session_id}"

    if cancel:
        await asyncio.to_thread(_terminate, session.proc)
        result = _format_snapshot(session, session_id, max_output_chars, cancelled=True)
        sessions.pop(session_id, None)
        return result

    try:
        await asyncio.to_thread(session.proc.wait, timeout)
    except subprocess.TimeoutExpired:
        pass
    result = _format_snapshot(session, session_id, max_output_chars)
    if session.proc.poll() is not None:
        sessions.pop(session_id, None)
    return result
