"""Tests for compaction thresholds, context window resolution and helpers."""

import logging

import pytest

from bu_agent_sdk.agent.compaction.models import CompactionConfig
from bu_agent_sdk.agent.compaction.service import (
    DEFAULT_CONTEXT_WINDOW,
    CompactionService,
)
from bu_agent_sdk.llm.messages import AssistantMessage, Function, ToolCall, UserMessage
from bu_agent_sdk.llm.views import ChatInvokeUsage
from bu_agent_sdk.tokens.views import ModelPricing


class _FakeTokenCost:
    def __init__(self, pricing: ModelPricing | None):
        self._pricing = pricing

    async def get_model_pricing(self, model: str) -> ModelPricing | None:
        return self._pricing


def _pricing(**overrides) -> ModelPricing:
    data = dict(
        model="test-model",
        input_cost_per_token=None,
        output_cost_per_token=None,
        cache_read_input_token_cost=None,
        cache_creation_input_token_cost=None,
        max_tokens=None,
        max_input_tokens=None,
        max_output_tokens=None,
    )
    data.update(overrides)
    return ModelPricing(**data)


def _usage(prompt: int = 0, completion: int = 0) -> ChatInvokeUsage:
    return ChatInvokeUsage(
        prompt_tokens=prompt,
        prompt_cached_tokens=None,
        prompt_cache_creation_tokens=None,
        prompt_image_tokens=None,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


async def test_explicit_context_window_overrides_pricing():
    service = CompactionService(
        config=CompactionConfig(context_window=10_000),
        token_cost=_FakeTokenCost(_pricing(max_input_tokens=999_999)),
    )
    assert await service.get_model_context_limit("any-model") == 10_000
    assert await service.get_threshold_for_model("any-model") == 8_000


async def test_context_limit_from_pricing_table():
    service = CompactionService(token_cost=_FakeTokenCost(_pricing(max_input_tokens=50_000)))
    assert await service.get_model_context_limit("test-model") == 50_000
    assert await service.get_threshold_for_model("test-model") == 40_000


async def test_fallback_warns_once(caplog: pytest.LogCaptureFixture):
    service = CompactionService(token_cost=_FakeTokenCost(None))
    with caplog.at_level(logging.WARNING, logger="bu_agent_sdk.agent.compaction.service"):
        assert await service.get_model_context_limit("unknown-model") == DEFAULT_CONTEXT_WINDOW
        assert await service.get_model_context_limit("unknown-model") == DEFAULT_CONTEXT_WINDOW
    warnings = [r for r in caplog.records if "No context window found" in r.getMessage()]
    assert len(warnings) == 1


async def test_should_compact_uses_threshold():
    service = CompactionService(config=CompactionConfig(context_window=1_000))
    service.update_usage(_usage(prompt=799, completion=0))
    assert await service.should_compact("m") is False

    service.update_usage(_usage(prompt=800, completion=0))
    assert await service.should_compact("m") is True


def test_extract_summary_strips_tags():
    service = CompactionService()
    assert service._extract_summary("<summary>  key points </summary>") == "key points"
    assert service._extract_summary("plain text") == "plain text"


def test_prepare_messages_drops_tool_calls_from_last_assistant():
    service = CompactionService()
    last = AssistantMessage(
        content="partial",
        tool_calls=[ToolCall(id="c1", function=Function(name="read", arguments="{}"))],
    )
    prepared = service._prepare_messages_for_summary([UserMessage(content="hi"), last])
    assert len(prepared) == 2
    assert prepared[1].tool_calls is None
    assert prepared[1].content == "partial"

    empty_last = AssistantMessage(
        content=None,
        tool_calls=[ToolCall(id="c2", function=Function(name="read", arguments="{}"))],
    )
    prepared = service._prepare_messages_for_summary([UserMessage(content="hi"), empty_last])
    assert len(prepared) == 1
