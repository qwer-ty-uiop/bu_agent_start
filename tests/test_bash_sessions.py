"""Tests for bash background sessions stored on the SandboxContext."""

import sys
from pathlib import Path

from tools.bash import bash, bash_poll, close_sessions
from tools.sandbox import SandboxContext, get_sandbox_context


async def test_foreground_command_returns_output(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path)
    result = await bash.execute(
        _overrides={get_sandbox_context: lambda: ctx},
        command="echo hello-bash-test",
        timeout=10,
        yield_time=5,
    )
    assert "Exit code: 0" in result
    assert "hello-bash-test" in result
    assert ctx.bash_sessions == {}


async def test_background_session_is_owned_by_context(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path)
    other = SandboxContext.create(tmp_path / "other")
    command = f'"{sys.executable}" -c "import time; time.sleep(5)"'

    result = await bash.execute(
        _overrides={get_sandbox_context: lambda: ctx},
        command=command,
        timeout=30,
        yield_time=0.5,
    )
    assert "session_id=" in result
    assert len(ctx.bash_sessions) == 1
    assert other.bash_sessions == {}

    session_id = next(iter(ctx.bash_sessions))
    cancelled = await bash_poll.execute(
        _overrides={get_sandbox_context: lambda: ctx},
        session_id=session_id,
        cancel=True,
    )
    assert "cancelled" in cancelled
    assert ctx.bash_sessions == {}


async def test_close_sessions_terminates_and_clears(tmp_path: Path):
    ctx = SandboxContext.create(tmp_path)
    command = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    await bash.execute(
        _overrides={get_sandbox_context: lambda: ctx},
        command=command,
        timeout=30,
        yield_time=0.5,
    )
    assert ctx.bash_sessions
    close_sessions(ctx)
    assert ctx.bash_sessions == {}
