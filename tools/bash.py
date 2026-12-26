"""Bash command execution tool."""

import subprocess
from typing import Annotated

from bu_agent_sdk.tools import Depends, tool

from tools.common import decode_bytes_smart, truncate
from tools.sandbox import SandboxContext, get_sandbox_context


def _format_stream(raw: bytes, max_output_chars: int) -> str:
    text, encoding, error, _confidence = decode_bytes_smart(raw)
    if text is None:
        return f"(undecodable output: {error})"
    body = truncate(text.strip(), max_output_chars) or "(empty)"
    if encoding != "utf-8":
        body += f" [encoding: {encoding}]"
    return body


@tool("Execute a shell command and return exit code, stdout and stderr separately")
async def bash(
    command: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    timeout: int = 30,
    max_output_chars: int = 10000,
) -> str:
    """Run a shell command in the sandbox working directory.

    Args:
        command: Shell command to execute.
        ctx: Sandbox context injected by the framework.
        timeout: Maximum seconds to wait (default: 30, max: 120).
        max_output_chars: Character budget per stream (default: 10000, max: 50000).
    """
    if timeout < 1 or timeout > 120:
        return "Error: timeout must be between 1 and 120 seconds."
    if max_output_chars < 500 or max_output_chars > 50000:
        return "Error: max_output_chars must be between 500 and 50000."

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            timeout=timeout,
            cwd=str(ctx.working_dir),
        )
    except subprocess.TimeoutExpired:
        return (
            f"Exit code: None (timed out after {timeout}s; process terminated)\n"
            "... [hint: split the command into smaller steps or reduce its scope]"
        )
    except Exception as e:
        return f"Exit code: None (failed to start)\nError: {e}"

    status = "succeeded" if result.returncode == 0 else "failed"
    stdout = _format_stream(result.stdout, max_output_chars)
    stderr = _format_stream(result.stderr, max_output_chars)
    return f"Exit code: {result.returncode} ({status})\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
