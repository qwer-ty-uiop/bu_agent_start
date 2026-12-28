"""
BU Agent CLI - An interactive coding assistant with file operations.

Includes bash, file operations (read/write/edit/delete/move), search (glob/grep),
skill loading, todo management, and task completion - all with dependency
injection for path-confined filesystem access.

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
    LLM_CONTEXT_WINDOW: Override the model context window in tokens
    LLM_TEMPERATURE: Sampling temperature (default: 0.2)
    LLM_MAX_TOKENS: Max completion tokens per response (default: 4096)
    BU_AGENT_CALCULATE_COST: Set to false to disable cost calculation
    MCP_CONFIG: Optional path to MCP servers JSON config (overrides default)
"""

import argparse
import asyncio
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from bu_agent_sdk import Agent
from bu_agent_sdk.agent.compaction import CompactionConfig
from bu_agent_sdk.config import DEFAULT_BASE_URL, DEFAULT_MODEL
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
from cli.app import BuAgentCLI
from tools import (
    ALL_TOOLS,
    SandboxContext,
    SubagentRuntime,
    get_sandbox_context,
    get_subagent_runtime,
)
from tools.bash import close_sessions
from tools.todos import import_todos

PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Load .env explicitly at the application entry point; the SDK does not touch
# os.environ on import.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _load_prompt(filename: str) -> str:
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


MCP_SYSTEM_PROMPT = _load_prompt("mcp_prompt.md")
BASE_SYSTEM_PROMPT = _load_prompt("system_prompt.md")


def _env_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"Invalid {name}: {raw!r} is not a number") from None


def _env_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"Invalid {name}: {raw!r} is not an integer") from None


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="BU Agent CLI - Interactive coding assistant")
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
    parser.add_argument(
        "--sessions-dir",
        help=(
            "Directory for saved session files "
            "(default: <workspace>/.sessions, so sessions follow --root-dir)"
        ),
    )
    parser.add_argument(
        "--context-window",
        type=int,
        help=(
            "Override the model context window in tokens "
            "(default: LLM_CONTEXT_WINDOW env var, then model pricing table, "
            "then 128000)"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature (default: LLM_TEMPERATURE env var or 0.2)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Max completion tokens per response (default: LLM_MAX_TOKENS env var or 4096)",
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


def resolve_context_window(value: int | None) -> int | None:
    """Resolve the context window override from CLI flag or env var."""
    if value is None:
        value = _env_int("LLM_CONTEXT_WINDOW")
    if value is not None and value < 1:
        raise SystemExit("Context window must be a positive integer.")
    return value


def create_llm(
    model: str | None = None,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Create LLM instance based on environment or explicit parameters."""
    model = model or os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL
    base_url = os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
    api_key = os.getenv("API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Please set API_KEY in .env or the environment.")

    if temperature is None:
        temperature = _env_float("LLM_TEMPERATURE")
    if max_tokens is None:
        max_tokens = _env_int("LLM_MAX_TOKENS")
    if temperature is not None and not 0.0 <= temperature <= 2.0:
        raise SystemExit("temperature must be between 0 and 2.")
    if max_tokens is not None and max_tokens < 1:
        raise SystemExit("max-tokens must be a positive integer.")

    kwargs: dict = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        **kwargs,
    )


def create_agent(
    model: str | None,
    root_dir: Path | str | None = None,
    *,
    catalog: SkillCatalog | None = None,
    skill_name: str | None = None,
    extra_tools: list[Tool] | None = None,
    context_window: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[Agent, SandboxContext]:
    """Create configured Agent and SandboxContext.

    Returns:
        Tuple of (Agent, SandboxContext)
    """
    ctx = SandboxContext.create(root_dir)
    llm = create_llm(model, temperature=temperature, max_tokens=max_tokens)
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

    resolved_context_window = resolve_context_window(context_window)
    compaction = (
        CompactionConfig(context_window=resolved_context_window)
        if resolved_context_window is not None
        else None
    )

    all_tools = [*ALL_TOOLS, *(extra_tools or [])]
    subagent_runtime = SubagentRuntime(
        llm=llm,
        tools=[t for t in all_tools if t.name != "subagent"],
        catalog=catalog,
        compaction=replace(compaction) if compaction is not None else None,
    )

    agent = Agent(
        llm=llm,
        tools=all_tools,
        system_prompt="\n\n".join(part for part in prompt_parts if part),
        compaction=compaction,
        dependency_overrides={
            get_sandbox_context: lambda: ctx,
            get_skill_catalog: lambda: catalog,
            get_subagent_runtime: lambda: subagent_runtime,
        },
    )
    return agent, ctx


async def main():
    """Main entry point."""
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")

    catalog = discover_skills(skill_roots(args.root_dir))
    for warning in catalog.warnings:
        print(f"[skills] {warning}", file=sys.stderr)

    mcp_config = load_mcp_config_for_cli(args.mcp_config)
    for warning in mcp_config.warnings:
        print(f"[mcp] {warning}", file=sys.stderr)
    mcp_manager = McpManager(mcp_config.servers)
    ctx: SandboxContext | None = None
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
            context_window=args.context_window,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

        sessions_dir = (
            Path(args.sessions_dir).expanduser().resolve()
            if args.sessions_dir
            else ctx.root_dir / ".sessions"
        )
        store = SessionStore(sessions_dir)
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

        cli = BuAgentCLI(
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
        if ctx is not None:
            close_sessions(ctx)
        await mcp_manager.aclose()


def cli_main() -> None:
    """Synchronous entry point used by the ``bu-agent`` console script."""
    asyncio.run(main())


if __name__ == "__main__":
    cli_main()
