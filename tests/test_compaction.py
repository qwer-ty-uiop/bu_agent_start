"""Tests for compaction thresholds, context window resolution and helpers."""

import logging

import pytest

from bu_agent_sdk.agent.compaction.models import (
    SUMMARY_PREFIX,
    CompactionConfig,
)
from bu_agent_sdk.agent.compaction.service import (
    DEFAULT_CONTEXT_WINDOW,
    CompactionService,
    approx_token_count,
    is_summary_message,
)
from bu_agent_sdk.llm.messages import (
    AssistantMessage,
    Function,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from bu_agent_sdk.llm.views import ChatInvokeCompletion, ChatInvokeUsage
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


class _FakeLLM:
    model = "test-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _summary_response(text: str = "<summary>merged summary</summary>") -> ChatInvokeCompletion:
    return ChatInvokeCompletion(content=text, usage=_usage(completion=20))


def test_summary_message_is_prefixed_and_excludes_old_summary():
    service = CompactionService(config=CompactionConfig(retained_context_tokens=60))
    history = [
        SystemMessage(content="system"),
        UserMessage(content=f"{SUMMARY_PREFIX}\nold summary content"),
        UserMessage(content="old request " + "x" * 2000),
        AssistantMessage(content="old answer"),
        UserMessage(content="recent request"),
        AssistantMessage(content="recent answer"),
    ]
    messages = service.create_compacted_messages("new summary", history=history)

    assert isinstance(messages[-1], UserMessage)
    assert is_summary_message(messages[-1].text)
    assert messages[-1].text == f"{SUMMARY_PREFIX}\nnew summary"
    retained_text = "\n".join(m.text for m in messages[:-1])
    assert "recent request" in retained_text
    assert "old request" not in retained_text
    assert "old summary content" not in retained_text
    assert sum(1 for m in messages if is_summary_message(m.text)) == 1


def test_retained_budget_zero_keeps_only_summary():
    service = CompactionService(config=CompactionConfig(retained_context_tokens=0))
    messages = service.create_compacted_messages(
        "only summary",
        history=[UserMessage(content="recent request"), AssistantMessage(content="answer")],
    )
    assert len(messages) == 1
    assert is_summary_message(messages[0].text)


def test_prepare_dedupes_older_identical_tool_results():
    service = CompactionService()
    content = "same output " * 30
    messages = [
        ToolMessage(tool_call_id="c1", tool_name="bash", content=content, ephemeral=True),
        ToolMessage(tool_call_id="c2", tool_name="bash", content=content, ephemeral=True),
    ]
    prepared = service._prepare_messages_for_summary(messages)
    assert "duplicate bash result omitted" in prepared[0].content
    assert prepared[1].content == content


def test_prepare_truncates_long_tool_results_keeping_head_and_tail():
    service = CompactionService(
        config=CompactionConfig(max_tool_result_chars=120)
    )
    content = "HEAD-" + "x" * 2000 + "-TAIL"
    prepared = service._prepare_messages_for_summary(
        [ToolMessage(tool_call_id="c1", tool_name="read", content=content)]
    )
    truncated = prepared[0].content
    assert len(truncated) <= 120
    assert truncated.startswith("HEAD-")
    assert truncated.endswith("-TAIL")
    assert "truncated" in truncated


async def test_compact_retries_by_dropping_oldest_on_context_window_error():
    fake = _FakeLLM(
        [
            RuntimeError("maximum context length exceeded"),
            _summary_response(),
        ]
    )
    service = CompactionService(
        config=CompactionConfig(context_window=100_000, retained_context_tokens=0)
    )
    history = [
        SystemMessage(content="system"),
        UserMessage(content="old turn"),
        AssistantMessage(content="old answer"),
        UserMessage(content="new turn"),
    ]
    result = await service.compact(history, llm=fake)

    assert result.compacted is True
    assert result.summary == "merged summary"
    assert len(fake.calls) == 2
    assert len(fake.calls[1]) < len(fake.calls[0])
    assert any("old turn" in m.text for m in fake.calls[0])
    assert not any("old turn" in getattr(m, "text", "") for m in fake.calls[1])


async def test_check_and_compact_keeps_recent_turns_and_removes_old():
    fake = _FakeLLM([_summary_response()])
    service = CompactionService(
        config=CompactionConfig(
            context_window=1_000,
            retained_context_tokens=120,
        )
    )
    service.update_usage(_usage(prompt=900, completion=10))
    history = [
        SystemMessage(content="system"),
        UserMessage(content="old " + "x" * 4000),
        AssistantMessage(content="old answer"),
        UserMessage(content="latest request"),
        AssistantMessage(content="latest answer"),
    ]
    messages, result = await service.check_and_compact(history, llm=fake)

    assert result.compacted is True
    assert result.retained_messages == 2
    assert result.removed_messages == 2
    assert is_summary_message(messages[-1].text)
    assert any("latest request" in getattr(m, "text", "") for m in messages[:-1])
    assert not any("old " + "x" * 100 in getattr(m, "text", "") for m in messages)


def test_approx_token_count_and_summary_prompt_mentions_decisions():
    assert approx_token_count("") == 0
    assert approx_token_count("abcd") == 1
    assert approx_token_count("你好") == 1
    from bu_agent_sdk.agent.compaction.models import DEFAULT_SUMMARY_PROMPT

    assert "key decisions" in DEFAULT_SUMMARY_PROMPT.lower()
    assert "do not duplicate" in DEFAULT_SUMMARY_PROMPT.lower()
