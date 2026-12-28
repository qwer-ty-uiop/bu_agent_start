"""Subagent tool: delegate a focused subtask to an isolated child agent."""

import uuid
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

from bu_agent_sdk import Agent
from bu_agent_sdk.agent.compaction import CompactionConfig
from bu_agent_sdk.skills import SkillCatalog, get_skill_catalog, render_catalog_section
from bu_agent_sdk.tools import Depends, Tool, tool
from tools.bash import close_sessions
from tools.common import truncate_middle
from tools.sandbox import SandboxContext, get_sandbox_context

SUBAGENT_MODES = ("general", "explore")
EXPLORE_TOOL_NAMES = frozenset({"read", "glob_search", "grep", "skill_load"})
CHILD_EXCLUDED_TOOL_NAMES = frozenset({"subagent", "todo_read", "todo_write", "done"})
MAX_RESULT_CHARS = 12000
DEFAULT_MAX_STEPS = 40

_GENERAL_PROMPT = """\
You are a focused subagent working inside a sandboxed workspace. Another agent
delegated a self-contained task to you. Complete it autonomously and report back.

Rules:
- Do not ask the user questions; make reasonable assumptions and state them.
- Stay inside the workspace. Verify with tools instead of guessing.
- You have your own conversation context; the parent agent cannot see your
  intermediate steps, only your final report.
- Do not try to spawn other subagents or modify the parent's todo list.
- Finish with a concise report: what you found or changed, key file paths,
  commands/tests run and their results, and any blockers or remaining work."""

_EXPLORE_PROMPT = """\
You are a read-only exploration subagent working inside a sandboxed workspace.
Another agent delegated a focused investigation to you.

Rules:
- Do not modify files or run shell commands; use read, glob_search, grep and
  skill_load to gather evidence.
- Do not ask the user questions; make reasonable assumptions and state them.
- You have your own conversation context; the parent agent cannot see your
  intermediate steps, only your final report.
- Finish with a concise report: relevant file paths, symbols, key snippets or
  facts, and conclusions that answer the assigned question."""


@dataclass
class SubagentRuntime:
    """Shared resources a subagent needs, supplied by the parent agent.

    Attributes:
        llm: Model instance shared with the parent agent.
        tools: Tools available to child agents (the subagent tool itself is
            filtered out to prevent recursion).
        catalog: Optional skill catalog for the child's skill_load tool.
        compaction: Optional compaction config copied to each child agent.
    """

    llm: Any
    tools: list[Tool]
    catalog: SkillCatalog | None = None
    compaction: CompactionConfig | None = None


def get_subagent_runtime() -> SubagentRuntime:
    """Dependency injection marker. Override this in the parent agent."""
    raise RuntimeError(
        "get_subagent_runtime() must be overridden via dependency_overrides"
    )


def _select_tools(runtime: SubagentRuntime, mode: str) -> list[Tool]:
    allowed = EXPLORE_TOOL_NAMES if mode == "explore" else None
    selected: list[Tool] = []
    for tool_item in runtime.tools:
        if tool_item.name in CHILD_EXCLUDED_TOOL_NAMES:
            continue
        if allowed is not None and tool_item.name not in allowed:
            continue
        if tool_item.name == "skill_load" and runtime.catalog is None:
            continue
        selected.append(tool_item)
    return selected


def _build_system_prompt(
    mode: str,
    description: str,
    ctx: SandboxContext,
    catalog: SkillCatalog | None,
) -> str:
    parts = [
        _EXPLORE_PROMPT if mode == "explore" else _GENERAL_PROMPT,
        f"Workspace root: {ctx.root_dir}\nWorking directory: {ctx.working_dir}",
    ]
    description = description.strip()
    if description:
        parts.append(f"Assigned subtask: {description}")
    if catalog is not None:
        catalog_section = render_catalog_section(catalog)
        if catalog_section:
            parts.append(catalog_section)
    return "\n\n".join(parts)


@tool(
    "Delegate a self-contained subtask to an isolated subagent with its own context",
)
async def subagent(
    prompt: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    runtime: Annotated[SubagentRuntime, Depends(get_subagent_runtime)],
    description: str = "",
    mode: Literal["general", "explore"] = "general",
    max_steps: int = DEFAULT_MAX_STEPS,
) -> str:
    """Run a child agent on a focused task and return its final report.

    Args:
        prompt: Complete, self-contained task instructions for the subagent.
        ctx: Sandbox context injected by the framework.
        runtime: Shared model/tools injected by the parent agent.
        description: Short label for the subtask (shown in progress/result).
        mode: "general" can edit files and run commands; "explore" is read-only research.
        max_steps: Maximum agent loop iterations for the child (1-200, default 40).
    """
    prompt = prompt.strip()
    if not prompt:
        return "Error: prompt must not be empty."
    if mode not in SUBAGENT_MODES:
        return f"Error: mode must be one of {', '.join(SUBAGENT_MODES)}."
    if max_steps < 1 or max_steps > 200:
        return "Error: max_steps must be between 1 and 200."

    child_id = "sub-" + uuid.uuid4().hex[:8]
    child_ctx = SandboxContext(
        root_dir=ctx.root_dir,
        working_dir=ctx.working_dir,
        session_id=child_id,
        conversation_id=child_id,
    )
    overrides: dict[Any, Any] = {get_sandbox_context: lambda: child_ctx}
    if runtime.catalog is not None:
        overrides[get_skill_catalog] = lambda: runtime.catalog

    child_agent = Agent(
        llm=runtime.llm,
        tools=_select_tools(runtime, mode),
        system_prompt=_build_system_prompt(
            mode, description, ctx, runtime.catalog
        ),
        compaction=(
            replace(runtime.compaction)
            if runtime.compaction is not None
            else None
        ),
        max_iterations=max_steps,
        dependency_overrides=overrides,
    )

    try:
        result = await child_agent.query(prompt)
    finally:
        # Background bash sessions started by the child belong to child_ctx.
        close_sessions(child_ctx)

    body = (result or "").strip() or "(subagent returned no text)"
    header = f"Subagent ({mode}) completed."
    if description.strip():
        header += f" Task: {description.strip()}"
    return truncate_middle(
        f"{header}\n\n{body}",
        limit=MAX_RESULT_CHARS,
        hint="ask the subagent for a shorter report or split the task",
    )
