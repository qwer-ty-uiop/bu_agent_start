"""Tests for the subagent tool: isolation, tool filtering, validation, nesting."""

import json
from pathlib import Path

from bu_agent_sdk import Agent
from bu_agent_sdk.llm.messages import Function, ToolCall
from bu_agent_sdk.llm.views import ChatInvokeCompletion
from bu_agent_sdk.skills import SkillCatalog
from tools import (
    SandboxContext,
    SubagentRuntime,
    get_sandbox_context,
    get_subagent_runtime,
    glob_search,
    grep,
    read,
    skill_load,
    subagent,
    todo_read,
    write,
)
from tools.bash import bash


class _FakeLLM:
    model = "fake-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def ainvoke(self, messages, tools=None, tool_choice=None, **kwargs):
        self.calls.append({"messages": list(messages), "tools": tools})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _reply(content: str) -> ChatInvokeCompletion:
    return ChatInvokeCompletion(content=content)


def _call(name: str, args: dict, call_id: str = "c1") -> ChatInvokeCompletion:
    return ChatInvokeCompletion(
        content=None,
        tool_calls=[
            ToolCall(
                id=call_id,
                function=Function(name=name, arguments=json.dumps(args)),
            )
        ],
    )


async def test_subagent_runs_with_isolated_context_and_reads_workspace(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello subagent", encoding="utf-8")
    fake = _FakeLLM(
        [
            _call("read", {"file_path": "a.txt"}),
            _reply("Found: hello subagent"),
        ]
    )
    runtime = SubagentRuntime(
        llm=fake,
        tools=[read, write, todo_read, subagent],
    )
    ctx = SandboxContext.create(tmp_path)

    result = await subagent.execute(
        _overrides={
            get_sandbox_context: lambda: ctx,
            get_subagent_runtime: lambda: runtime,
        },
        prompt="Read a.txt and report its content",
        description="inspect file",
    )

    assert result.startswith("Subagent (general) completed. Task: inspect file")
    assert "Found: hello subagent" in result
    assert len(fake.calls) == 2

    first = fake.calls[0]
    tool_names = {t.name for t in first["tools"]}
    assert "read" in tool_names
    assert "write" in tool_names
    assert "subagent" not in tool_names
    assert "todo_read" not in tool_names

    system_text = first["messages"][0].text
    assert "focused subagent" in system_text
    assert str(tmp_path.resolve()) in system_text
    assert "Assigned subtask: inspect file" in system_text
    assert first["messages"][1].content == "Read a.txt and report its content"
    assert ctx.conversation_id == ""


async def test_explore_mode_is_read_only(tmp_path: Path):
    fake = _FakeLLM([_reply("done")])
    runtime = SubagentRuntime(
        llm=fake,
        tools=[read, write, bash, glob_search, grep, skill_load, subagent],
        catalog=SkillCatalog(),
    )
    ctx = SandboxContext.create(tmp_path)

    await subagent.execute(
        _overrides={
            get_sandbox_context: lambda: ctx,
            get_subagent_runtime: lambda: runtime,
        },
        prompt="Find files",
        mode="explore",
    )

    tool_names = {t.name for t in fake.calls[0]["tools"]}
    assert tool_names == {"read", "glob_search", "grep", "skill_load"}
    system_text = fake.calls[0]["messages"][0].text
    assert "read-only exploration" in system_text


async def test_subagent_validation_errors(tmp_path: Path):
    fake = _FakeLLM([])
    runtime = SubagentRuntime(llm=fake, tools=[read])
    ctx = SandboxContext.create(tmp_path)
    overrides = {
        get_sandbox_context: lambda: ctx,
        get_subagent_runtime: lambda: runtime,
    }

    assert "prompt must not be empty" in await subagent.execute(
        _overrides=overrides, prompt="   "
    )
    assert "max_steps" in await subagent.execute(
        _overrides=overrides, prompt="task", max_steps=0
    )
    assert "mode must be one of" in await subagent.execute(
        _overrides=overrides, prompt="task", mode="invalid"
    )
    assert fake.calls == []


async def test_parent_agent_can_call_subagent_without_deadlock(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    child_llm = _FakeLLM([_reply("child result")])
    parent_llm = _FakeLLM(
        [
            _call("subagent", {"prompt": "check a.txt", "description": "check"}),
            _reply("parent done"),
        ]
    )
    runtime = SubagentRuntime(llm=child_llm, tools=[read])
    ctx = SandboxContext.create(tmp_path)
    parent = Agent(
        llm=parent_llm,
        tools=[subagent, read],
        dependency_overrides={
            get_sandbox_context: lambda: ctx,
            get_subagent_runtime: lambda: runtime,
        },
    )

    assert await parent.query("delegate") == "parent done"
    assert len(child_llm.calls) == 1
    tool_messages = [m for m in parent.messages if m.role == "tool"]
    assert any("child result" in m.text for m in tool_messages)


async def test_long_subagent_report_keeps_head_and_tail(tmp_path: Path):
    long_report = "START-" + "x" * 13000 + "-END"
    fake = _FakeLLM([_reply(long_report)])
    runtime = SubagentRuntime(llm=fake, tools=[read])
    ctx = SandboxContext.create(tmp_path)

    result = await subagent.execute(
        _overrides={
            get_sandbox_context: lambda: ctx,
            get_subagent_runtime: lambda: runtime,
        },
        prompt="produce a long report",
    )

    assert "START-" in result
    assert "-END" in result
    assert "truncated" in result
    assert len(result) <= 12300
