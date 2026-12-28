"""Tests for tool exception reporting and logging."""

import logging

import pytest

from bu_agent_sdk.agent.service import Agent
from bu_agent_sdk.llm.messages import Function, ToolCall
from bu_agent_sdk.tools import tool


@tool("Always fails")
async def boom() -> str:
    raise ValueError("boom")


class _DummyLLM:
    model = "dummy-model"


async def test_tool_exception_returns_type_and_logs_traceback(caplog: pytest.LogCaptureFixture):
    agent = Agent(llm=_DummyLLM(), tools=[boom])
    call = ToolCall(id="call-1", function=Function(name="boom", arguments="{}"))

    with caplog.at_level(logging.ERROR, logger="bu_agent_sdk.agent"):
        message = await agent._execute_tool_call(call)

    assert message.is_error is True
    assert "ValueError" in message.content
    assert "boom" in message.content
    records = [r for r in caplog.records if "Tool 'boom' raised an exception" in r.getMessage()]
    assert records
    assert records[0].exc_info is not None
