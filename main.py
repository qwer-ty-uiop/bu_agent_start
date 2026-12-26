"""
Claude Code CLI - An interactive coding assistant with file operations.

Includes bash, file operations (read/write/edit), search (glob/grep),
todo management, and task completion - all with dependency injection
for secure filesystem access.

Usage:
    py -3.10 main.py
    py -3.10 main.py --model gpt-4o
    py -3.10 main.py --root-dir ./other-project

Environment Variables:
    LLM_MODEL: Model to use (default: GLM-4.7)
    LLM_BASE_URL: LLM API base URL (default: https://open.bigmodel.cn/api/coding/paas/v4)
    API_KEY: API key for OpenAI-compatible APIs
"""

import argparse
import asyncio
import os
from pathlib import Path

from bu_agent_sdk import Agent
from bu_agent_sdk.llm import ChatOpenAI

from cli.app import ClaudeCodeCLI
from tools import ALL_TOOLS, SandboxContext, get_sandbox_context


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Claude Code CLI - Interactive coding assistant")
    parser.add_argument(
        "--model",
        "-m",
        help="LLM model to use (default: from LLM_MODEL env var or GLM-4.7)",
    )
    parser.add_argument(
        "--root-dir",
        "-r",
        help="Root directory for sandbox (default: current working directory)",
    )
    return parser.parse_args()


def create_llm(model: str | None = None) -> ChatOpenAI:
    """Create LLM instance based on environment or model parameter."""
    model = model or os.getenv("LLM_MODEL", "GLM-4.7")
    base_url = os.getenv("LLM_BASE_URL", "https://open.bigmodel.cn/api/coding/paas/v4")
    api_key = os.getenv("API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Please set API_KEY in .env or the environment.")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )


def create_agent(
    model: str | None, root_dir: Path | str | None = None
) -> tuple[Agent, SandboxContext]:
    """Create configured Agent and SandboxContext.

    Returns:
        Tuple of (Agent, SandboxContext)
    """
    ctx = SandboxContext.create(root_dir)
    llm = create_llm(model)

    agent = Agent(
        llm=llm,
        tools=ALL_TOOLS,
        system_prompt=(
            "You are a coding assistant working inside a sandboxed workspace. "
            "Prefer verifying with tools over guessing.\n\n"
            "## Tool selection and reading workflow\n"
            "- Locate first: use glob_search to find files by name pattern and grep to "
            "find symbols or text. Do not read whole files or list directories blindly. "
            "Use rg via bash when its speed or flags are needed.\n"
            "- Read selectively: call read with offset/limit on the relevant line range; "
            "expand slightly for context when needed.\n"
            "- Run independent searches in parallel (e.g. glob_search and grep together).\n"
            "- Truncation is never 'no results': if a tool reports [more: ...], "
            "[truncated: ...], or skipped files, narrow the pattern/path or page with "
            "offset before concluding something does not exist.\n"
            "- Paths are relative to the working directory. Do not assume access to "
            "files outside the sandbox.\n\n"
            "## Editing files\n"
            "- Read the target file or the relevant lines before modifying it.\n"
            "- For a partial change, prefer edit, or write with mode='replace' and "
            "old_string. Include enough surrounding context in old_string so it matches "
            "exactly one place; only use replace_all=True when you intentionally want "
            "every occurrence changed.\n"
            "- Use write with the default mode='create' only for new files. Pass "
            "mode='overwrite' explicitly to replace an entire file, and never overwrite "
            "a file you have not read.\n"
            "- Do not re-read a whole file right after a successful edit; check the "
            "returned diff and line numbers instead. Re-read only the changed lines if "
            "verification is needed.\n"
            "- Use delete to remove a single file and move to rename or relocate one; "
            "both stay inside the sandbox and refuse directories.\n"
            "- After changing code, run focused checks or tests when available.\n\n"
            "## Shell commands\n"
            "- bash returns exit code, STDOUT, and STDERR separately. Always check the "
            "exit code; a non-zero code means failure even if STDOUT looks plausible.\n"
            "- Long commands return a running session_id after yield_time; call "
            "bash_poll with that id to collect new output or cancel=True to stop it.\n"
            "- Respect max_output_chars and timeout. If output is truncated or the "
            "command times out, narrow the command instead of retrying blindly.\n"
            "- Avoid destructive commands (recursive delete, force push, git reset "
            "--hard) unless the user explicitly asks for them.\n\n"
            "## Planning and completion\n"
            "- For multi-step tasks, use todo_write with items containing content, "
            "status (pending/in_progress/completed), and activeForm. Keep at most one "
            "item in_progress and move through pending -> in_progress -> completed in order.\n"
            "- Call todo_read before starting new work to stay aligned with the plan.\n"
            "- Before calling done, check the todo list: finish remaining items or "
            "explicitly report what is unfinished.\n\n"
            f"Workspace root: {ctx.root_dir}\nWorking directory: {ctx.working_dir}"
        ),
        dependency_overrides={get_sandbox_context: lambda: ctx},
    )
    return agent, ctx


async def main():
    """Main entry point."""
    args = parse_args()

    agent, ctx = create_agent(model=args.model, root_dir=args.root_dir)
    cli = ClaudeCodeCLI(agent=agent, context=ctx)

    try:
        await cli.run()
    except KeyboardInterrupt:
        print("\n[yellow]Goodbye![/yellow]")


if __name__ == "__main__":
    asyncio.run(main())

