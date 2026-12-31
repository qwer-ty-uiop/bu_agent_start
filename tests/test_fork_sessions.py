"""Tests for Agent.fork and temporary (forked) CLI sessions."""

import asyncio
import io
import logging
import warnings
from contextlib import suppress
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from bu_agent_sdk.agent import TextEvent as _TextEvent
from bu_agent_sdk.agent.compaction import CompactionConfig
from bu_agent_sdk.agent.service import Agent
from bu_agent_sdk.llm.messages import AssistantMessage, SystemMessage, UserMessage
from cli.app import BuAgentCLI
from cli.session_manager import SessionError, SessionManager, SessionRuntime
from cli.tui import TranscriptUI, TranscriptView
from tools import SandboxContext, get_sandbox_context
from tools.todos import export_todos, import_todos


class _DummyLLM:
    model = "dummy-model"


def _make_agent(ctx: SandboxContext | None = None) -> Agent:
    overrides = {get_sandbox_context: lambda: ctx} if ctx is not None else None
    agent = Agent(
        llm=_DummyLLM(),
        tools=[],
        system_prompt="sys",
        compaction=CompactionConfig(enabled=False),
        dependency_overrides=overrides,
    )
    agent.load_history(
        [
            SystemMessage(content="sys"),
            UserMessage(content="hello"),
            AssistantMessage(content="hi"),
        ]
    )
    return agent


def _make_cli(tmp_path) -> tuple[BuAgentCLI, Agent, SandboxContext]:
    ctx = SandboxContext.create(tmp_path)
    ctx.conversation_id = "s-main"
    agent = _make_agent(ctx)
    cli = BuAgentCLI(agent=agent, context=ctx)
    cli._console = Console(file=io.StringIO(), width=120, force_terminal=False)
    return cli, agent, ctx


def test_agent_fork_deep_copies_context_and_runtime_state():
    agent = _make_agent()
    fork = agent.fork()

    assert fork is not agent
    assert fork.system_prompt == "sys"
    assert [m.text for m in fork.messages] == [m.text for m in agent.messages]
    assert all(a is not b for a, b in zip(fork.messages, agent.messages))

    fork._messages[0].content = "changed in fork"
    assert agent.messages[0].text == "sys"
    agent._messages.append(UserMessage(content="only main"))
    assert len(fork.messages) == 3

    assert fork.token_cost is not agent.token_cost
    assert fork._compaction_service is not agent._compaction_service
    assert fork._gate() is not agent._gate()
    assert fork.compaction is not agent.compaction
    assert fork.dependency_overrides == agent.dependency_overrides

    agent_with_overrides = Agent(
        llm=_DummyLLM(),
        tools=[],
        dependency_overrides={"a": 1},
    )
    replaced = agent_with_overrides.fork(dependency_overrides={"custom": 1})
    assert replaced.dependency_overrides == {"custom": 1}
    assert agent_with_overrides.dependency_overrides == {"a": 1}
    assert replaced.tools == agent_with_overrides.tools


def test_cli_fork_switch_close_isolates_main_context(tmp_path):
    cli, agent, ctx = _make_cli(tmp_path)
    cli._transcript.add_user("hello")
    cli._transcript.add_thinking("secret")
    import_todos(
        ctx,
        [{"content": "task", "status": "pending", "activeForm": "doing task"}],
    )

    asyncio.run(cli._handle_input("/fork work"))
    temp = cli._sessions.active
    main = cli._sessions.main

    assert temp.kind == "temp"
    assert temp.label == "work"
    assert temp.source_id == "main"
    assert temp.id.startswith("t-")
    assert temp.persisted is False
    assert temp.session_record is None
    assert temp.agent is not agent
    assert [m.text for m in temp.agent.messages] == [m.text for m in agent.messages]
    assert temp.ctx is not ctx
    assert temp.ctx.root_dir == ctx.root_dir
    assert temp.ctx.working_dir == ctx.working_dir
    assert temp.ctx.conversation_id == temp.id
    assert temp.ctx.bash_sessions == {}

    # Transcript blocks are cloned but independent.
    assert temp.transcript is not main.transcript
    assert len(temp.transcript.blocks) == len(main.transcript.blocks)
    temp.transcript.toggle(1)
    assert temp.transcript.blocks[1].collapsed is False
    assert main.transcript.blocks[1].collapsed is True

    # Todos are copied, then isolated.
    assert export_todos(temp.ctx) == export_todos(ctx)
    import_todos(
        temp.ctx,
        [{"content": "other", "status": "completed", "activeForm": "doing other"}],
    )
    assert export_todos(ctx)[0]["content"] == "task"

    # History changes in the fork never leak back to the main agent.
    temp.agent._messages.append(UserMessage(content="temp only"))
    assert len(agent.messages) == 3
    assert main.agent is agent

    asyncio.run(cli._handle_input("/rename my-temp"))
    assert temp.label == "my-temp"
    asyncio.run(cli._handle_input("/temps"))
    output = cli._console.file.getvalue()
    assert temp.id in output
    assert "my-temp" in output

    asyncio.run(cli._handle_input("/switch main"))
    assert cli._sessions.active is main
    asyncio.run(cli._handle_input("/switch t-"))
    assert cli._sessions.active is temp

    temp_ctx = temp.ctx
    asyncio.run(cli._handle_input("/close"))
    assert cli._sessions.active is main
    assert temp.id not in cli._sessions.temps
    assert export_todos(temp_ctx) == []


def test_cli_fork_rejected_while_session_running(tmp_path):
    async def scenario() -> None:
        cli, _agent, _ctx = _make_cli(tmp_path)
        runtime = cli._sessions.main
        blocker = asyncio.create_task(asyncio.sleep(10))
        runtime.task = blocker
        try:
            await cli._handle_input("/fork busy")
        finally:
            blocker.cancel()
            with suppress(asyncio.CancelledError):
                await blocker
        assert cli._sessions.temps == {}
        assert "Cannot fork while the session is running" in cli._console.file.getvalue()

    asyncio.run(scenario())


def test_cli_temp_session_guards_and_nested_fork(tmp_path):
    cli, _agent, _ctx = _make_cli(tmp_path)
    asyncio.run(cli._handle_input("/fork first"))
    first = cli._sessions.active
    asyncio.run(cli._handle_input("/fork child"))
    child = cli._sessions.active
    assert child.source_id == first.id
    assert [m.text for m in child.agent.messages] == [
        m.text for m in first.agent.messages
    ]

    # Saved-session commands belong to the main session.
    asyncio.run(cli._handle_input("/new should-not-happen"))
    assert "Saved sessions belong to the main session" in cli._console.file.getvalue()

    # Closing the source keeps the child alive; closing main is refused.
    asyncio.run(cli._handle_input("/switch main"))
    asyncio.run(cli._handle_input(f"/close {first.id}"))
    assert first.id not in cli._sessions.temps
    assert child.id in cli._sessions.temps
    asyncio.run(cli._handle_input(f"/switch {child.id}"))
    assert cli._sessions.active is child
    asyncio.run(cli._handle_input("/close main"))
    assert child.id in cli._sessions.temps
    assert "Cannot close the main session" in cli._console.file.getvalue()


def test_cli_fork_mounts_temp_transcript_in_tui(tmp_path):
    cli, _agent, _ctx = _make_cli(tmp_path)
    mounts = []
    cli._tui = SimpleNamespace(
        transcript=cli._transcript,
        scroll_top=0,
        follow_tail=False,
        mount_transcript=lambda view, **kwargs: mounts.append((view, kwargs)),
        invalidate=lambda: None,
    )
    asyncio.run(cli._handle_input("/fork tui-fork"))
    temp = cli._sessions.active
    assert mounts and mounts[-1][0] is temp.transcript
    assert mounts[-1][1]["follow_tail"] is True
    asyncio.run(cli._handle_input("/switch main"))
    assert mounts[-1][0] is cli._sessions.main.transcript


def test_run_agent_routes_events_to_captured_runtime(tmp_path):
    class _StreamAgent:
        def __init__(self) -> None:
            self.messages: list = []
            self.token_cost = SimpleNamespace(usage_history=[])

        async def query_stream(self, _text: str):
            yield _TextEvent("from temp")

    cli, _agent, _ctx = _make_cli(tmp_path)
    asyncio.run(cli._handle_input("/fork work"))
    temp = cli._sessions.active
    asyncio.run(cli._handle_input("/switch main"))
    temp.agent = _StreamAgent()

    asyncio.run(cli._run_agent("hi", runtime=temp))
    assert any(
        block.kind == "assistant" and block.body == "from temp"
        for block in temp.transcript.blocks
    )
    assert not any(
        block.kind == "assistant" and block.body == "from temp"
        for block in cli._sessions.main.transcript.blocks
    )


def test_on_submit_allows_session_commands_while_busy(tmp_path):
    async def scenario() -> None:
        cli, _agent, _ctx = _make_cli(tmp_path)
        await cli._handle_input("/fork work")
        temp = cli._sessions.active
        blocker = asyncio.create_task(asyncio.sleep(10))
        temp.task = blocker
        try:
            # Normal input is rejected while the session runs.
            assert cli._on_submit("hello") is False
            assert any(
                "still running" in block.body for block in temp.transcript.blocks
            )
            assert temp.task is blocker

            # Session commands run without replacing the running agent task.
            assert cli._on_submit("/switch main") is True
            await asyncio.sleep(0.05)
            assert cli._sessions.active is cli._sessions.main
            assert temp.task is blocker
            assert not blocker.done()

            # Closing the busy temporary session cancels its task.
            assert cli._on_submit(f"/close {temp.id}") is True
            await asyncio.sleep(0.05)
            assert temp.id not in cli._sessions.temps
            assert blocker.cancelled()
        finally:
            if not blocker.done():
                blocker.cancel()
                with suppress(asyncio.CancelledError):
                    await blocker
            await cli._sessions.aclose_temps()

    asyncio.run(scenario())


def test_session_manager_limits_and_errors():
    main = SessionRuntime(
        id="main",
        kind="main",
        label="main",
        agent=SimpleNamespace(messages=[], dependency_overrides=None),
        ctx=SimpleNamespace(
            root_dir="F:/tmp",
            working_dir="F:/tmp",
            conversation_id="main",
        ),
        transcript=TranscriptView(),
    )
    manager = SessionManager(main)
    for i in range(SessionManager.MAX_TEMPS):
        manager.fork(f"t{i}")
    assert len(manager.temps) == SessionManager.MAX_TEMPS
    with pytest.raises(SessionError, match="Too many temporary sessions"):
        manager.fork("overflow")
    with pytest.raises(SessionError, match="Cannot close the main session"):
        asyncio.run(manager.close("main"))
    with pytest.raises(SessionError, match="not found"):
        manager.switch("t-missing")
    with pytest.raises(SessionError, match="not found"):
        asyncio.run(manager.close("t-missing"))


def test_tui_logging_is_redirected_away_from_stderr(tmp_path):
    cli, _agent, _ctx = _make_cli(tmp_path)
    stream = io.StringIO()
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    stream_handler = logging.StreamHandler(stream)
    root.handlers = [stream_handler]
    root.setLevel(logging.WARNING)
    try:
        with cli._redirect_logging_for_tui():
            logging.getLogger("bu_agent_sdk.agent").warning("tool failed loudly")
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                logging.getLogger("bu_agent_sdk.agent").exception("tool traceback")
            warnings.warn("deprecated thing", UserWarning)

        assert stream.getvalue() == ""
        log_text = (tmp_path / ".sessions" / "agent.log").read_text(
            encoding="utf-8"
        )
        assert "tool failed loudly" in log_text
        assert "tool traceback" in log_text
        assert "deprecated thing" in log_text
        assert root.handlers == [stream_handler]
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)


def test_tui_mount_transcript_and_session_badge():
    first = TranscriptView()
    first.add_system("main view")
    second = TranscriptView()
    second.add_system("temp view")

    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(first, get_badge=lambda: "tmp t-1 · work")
        ui._render_viewport()
        ui.mount_transcript(second, scroll_top=0, follow_tail=True)

        assert ui.transcript is second
        assert first.on_change is None
        assert second.on_change == ui.invalidate
        assert ui.follow_tail is True
        status = "".join(fragment[1] for fragment in ui._status_fragments())
        assert status.startswith("[tmp t-1 · work] ")

        ui.mount_transcript(first)
        assert ui.transcript is first
        assert second.on_change is None
        assert first.on_change == ui.invalidate
