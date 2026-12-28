"""Tests for tool result deduplication, ephemeral retention and placeholders."""

from bu_agent_sdk.agent.service import Agent
from bu_agent_sdk.llm.messages import ToolMessage
from bu_agent_sdk.llm.openai.serializer import OpenAIMessageSerializer
from bu_agent_sdk.sessions.store import serialize_messages as serialize_session_messages
from bu_agent_sdk.tools import tool


class _DummyLLM:
    model = "dummy-model"


@tool("Ephemeral tool", ephemeral=2)
async def eph(x: str) -> str:
    return x


@tool("Permanent tool")
async def perm(x: str) -> str:
    return x


@tool("Wide ephemeral tool", ephemeral=5)
async def wide(x: str) -> str:
    return x


def _agent(*, ephemeral_max_chars: int = 0, tools=None) -> Agent:
    return Agent(
        llm=_DummyLLM(),
        tools=tools or [eph, perm, wide],
        ephemeral_max_chars=ephemeral_max_chars,
    )


def _tool_msg(call_id: str, tool_name: str, content: str, *, ephemeral: bool = False):
    return ToolMessage(
        tool_call_id=call_id,
        tool_name=tool_name,
        content=content,
        ephemeral=ephemeral,
    )


def test_ephemeral_keeps_last_n_and_placeholder_has_preview():
    agent = _agent()
    first = _tool_msg("c1", "eph", "Exit code: 0\nSTDOUT:/nfirst-output " + "a" * 200, ephemeral=True)
    second = _tool_msg("c2", "eph", "second " + "b" * 200, ephemeral=True)
    third = _tool_msg("c3", "eph", "third " + "c" * 200, ephemeral=True)
    agent._messages = [first, second, third]

    agent._destroy_ephemeral_messages()

    assert first.destroyed is True
    assert second.destroyed is False
    assert third.destroyed is False
    assert "removed eph output" in first.placeholder
    assert "Exit code: 0" in first.placeholder
    assert "preview:" in first.placeholder


def test_duplicate_long_tool_results_collapse_even_when_permanent():
    agent = _agent()
    content = "same result " * 40
    older = _tool_msg("c1", "perm", content)
    newer = _tool_msg("c2", "perm", content)
    agent._messages = [older, newer]

    agent._destroy_ephemeral_messages()

    assert older.destroyed is True
    assert "removed duplicate perm result" in older.placeholder
    assert newer.destroyed is False


def test_global_ephemeral_budget_folds_oldest_first():
    agent = _agent(ephemeral_max_chars=300)
    messages = [
        _tool_msg("c1", "wide", "first " + "a" * 200, ephemeral=True),
        _tool_msg("c2", "wide", "second " + "b" * 200, ephemeral=True),
        _tool_msg("c3", "wide", "third " + "c" * 200, ephemeral=True),
    ]
    agent._messages = messages

    agent._destroy_ephemeral_messages()

    assert messages[0].destroyed is True
    assert messages[1].destroyed is True
    assert messages[2].destroyed is False


def test_destroyed_placeholder_is_used_by_serializer_and_session_store():
    msg = ToolMessage(
        tool_call_id="c1",
        tool_name="bash",
        content="original full output",
        destroyed=True,
        placeholder="<removed bash output (15 chars) to save context; preview: original>",
    )
    openai_payload = OpenAIMessageSerializer.serialize(msg)
    assert openai_payload["content"] == msg.placeholder

    session_payload = serialize_session_messages([msg])
    assert session_payload[0]["content"] == msg.placeholder
    assert session_payload[0]["placeholder"] is None
