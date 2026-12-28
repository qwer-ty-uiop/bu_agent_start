"""
Claude Code CLI - An interactive coding assistant with file operations.

Includes bash, file operations (read/write/edit/delete/move), search (glob/grep),
skill loading, todo management, and task completion - all with dependency
injection for secure filesystem access.

Usage:
    py -3.10 main.py
    py -3.10 main.py --model gpt-4o
    py -3.10 main.py --root-dir ./other-project
    py -3.10 main.py --skill project-analysis
    py -3.10 main.py --mcp-config ./mcp_servers.json

Environment Variables:
    LLM_MODEL: Model to use (default: GLM-4.7)
    LLM_BASE_URL: LLM API base URL (default: https://open.bigmodel.cn/api/coding/paas/v4)
    API_KEY: API key for OpenAI-compatible APIs
    MCP_CONFIG: Optional path to MCP servers JSON config (overrides default)
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from bu_agent_sdk import Agent
from bu_agent_sdk.llm import ChatOpenAI
from bu_agent_sdk.llm.messages import SystemMessage
from bu_agent_sdk.mcp import (
    DEFAULT_CONFIG_FILENAME,
    McpConfig,
    McpConfigError,
    McpManager,
    load_mcp_config,
)
from bu_agent_sdk.sessions import SessionStore
from bu_agent_sdk.skills import (
    SkillCatalog,
    discover_skills,
    get_skill_catalog,
    load_skill,
    render_catalog_section,
)

from bu_agent_sdk.tools import Tool
from cli.app import ClaudeCodeCLI
from tools import ALL_TOOLS, SandboxContext, get_sandbox_context
from tools.todos import import_todos

PROJECT_ROOT = Path(__file__).resolve().parent
SESSIONS_DIR = PROJECT_ROOT / ".sessions"

MCP_SYSTEM_PROMPT = (
    "## MCP tools\n"
    "- Tools named `mcp__<server>__<tool>` come from external MCP servers "
    "connected over Streamable HTTP. Use them like any other tool when the task "
    "needs that service, and base your next step on their returned content.\n"
    "- If an MCP tool reports a timeout, connection failure, or tool error, "
    "explain the problem or fall back to local tools; do not retry in a loop."
)

BASE_SYSTEM_PROMPT = (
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
    "explicitly report what is unfinished."
)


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
    parser.add_argument(
        "--skill",
        "-s",
        help="Preload a skill by name at startup (e.g. project-analysis)",
    )
    parser.add_argument(
        "--mcp-config",
        help=(
            "Path to MCP servers JSON config "
            f"(default: {DEFAULT_CONFIG_FILENAME} in the project root; "
            "the MCP_CONFIG env var overrides the default path)"
        ),
    )
    parser.add_argument(
        "--session",
        help="Restore a saved session by id (use /sessions in the CLI to list ids)",
    )
    return parser.parse_args()


def resolve_mcp_config_path(config_arg: str | None) -> tuple[Path, bool]:
    """Return (config path, explicit) for the MCP servers config file."""
    if config_arg:
        return Path(config_arg).expanduser(), True
    env_path = os.getenv("MCP_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser(), True
    return PROJECT_ROOT / DEFAULT_CONFIG_FILENAME, False


def load_mcp_config_for_cli(config_arg: str | None) -> McpConfig:
    """Load MCP config; missing default file is fine, explicit errors exit clearly."""
    path, explicit = resolve_mcp_config_path(config_arg)
    if not path.exists():
        if explicit:
            raise SystemExit(f"MCP config file not found: {path}")
        return McpConfig()
    try:
        return load_mcp_config(path)
    except McpConfigError as exc:
        if explicit:
            raise SystemExit(str(exc)) from None
        print(f"[mcp] {exc}", file=sys.stderr)
        return McpConfig()


def skill_roots(root_dir: Path | str | None) -> list[Path]:
    """Return skill discovery roots: bundled skills plus workspace skills."""
    roots = [PROJECT_ROOT / "skills"]
    if root_dir is not None:
        roots.append(Path(root_dir).resolve() / "skills")
    else:
        roots.append(Path.cwd().resolve() / "skills")
    return roots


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
    model: str | None,
    root_dir: Path | str | None = None,
    *,
    catalog: SkillCatalog | None = None,
    skill_name: str | None = None,
    extra_tools: list[Tool] | None = None,
) -> tuple[Agent, SandboxContext]:
    """Create configured Agent and SandboxContext.

    Returns:
        Tuple of (Agent, SandboxContext)
    """
    ctx = SandboxContext.create(root_dir)
    llm = create_llm(model)
    if catalog is None:
        catalog = discover_skills(skill_roots(root_dir))

    prompt_parts = [
        BASE_SYSTEM_PROMPT,
        f"Workspace root: {ctx.root_dir}\nWorking directory: {ctx.working_dir}",
        render_catalog_section(catalog),
    ]
    if skill_name:
        body = load_skill(catalog, skill_name)
        if body.startswith("Unknown skill "):
            raise SystemExit(body)
        prompt_parts.append(f"## Active skill (selected by user)\n{body}")
    if extra_tools:
        prompt_parts.append(MCP_SYSTEM_PROMPT)

    agent = Agent(
        llm=llm,
        tools=[*ALL_TOOLS, *(extra_tools or [])],
        system_prompt="\n\n".join(part for part in prompt_parts if part),
        dependency_overrides={
            get_sandbox_context: lambda: ctx,
            get_skill_catalog: lambda: catalog,
        },
    )
    return agent, ctx


async def main():
    """Main entry point."""
    args = parse_args()

    catalog = discover_skills(skill_roots(args.root_dir))
    for warning in catalog.warnings:
        print(f"[skills] {warning}", file=sys.stderr)

    mcp_config = load_mcp_config_for_cli(args.mcp_config)
    for warning in mcp_config.warnings:
        print(f"[mcp] {warning}", file=sys.stderr)
    mcp_manager = McpManager(mcp_config.servers)
    try:
        if mcp_config.servers:
            await mcp_manager.connect()
            for error in mcp_manager.errors:
                print(f"[mcp] {error}", file=sys.stderr)

        agent, ctx = create_agent(
            model=args.model,
            root_dir=args.root_dir,
            catalog=catalog,
            skill_name=args.skill,
            extra_tools=mcp_manager.tools or None,
        )

        store = SessionStore(SESSIONS_DIR)
        record = None
        if args.session:
            record = store.load(args.session)
            if record is None:
                raise SystemExit(
                    f"Session '{args.session}' not found or unreadable. "
                    "Start without --session and use /sessions to list saved sessions."
                )
        else:
            record = store.create()
        ctx.conversation_id = record.id
        # System prompt is regenerated from the current configuration, never stored.
        history = list(record.messages)
        if agent.system_prompt:
            history = [SystemMessage(content=agent.system_prompt), *history]
        agent.load_history(history)
        import_todos(ctx, record.todos)
        for warning in store.warnings:
            print(f"[sessions] {warning}", file=sys.stderr)
        store.warnings.clear()

        cli = ClaudeCodeCLI(
            agent=agent,
            context=ctx,
            catalog=catalog,
            mcp_summary=mcp_manager.summary() or None,
            store=store,
            session=record,
        )
        try:
            await cli.run()
        except KeyboardInterrupt:
            print("\n[yellow]Goodbye![/yellow]")
    finally:
        await mcp_manager.aclose()


def cli_main() -> None:
    """Synchronous entry point used by the ``bu-agent`` console script."""
    asyncio.run(main())


if __name__ == "__main__":
    cli_main()
