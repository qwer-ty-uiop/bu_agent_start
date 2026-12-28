"""
Models for the compaction subservice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bu_agent_sdk.llm.views import ChatInvokeUsage

# Default ratio of context window to use before triggering compaction
DEFAULT_THRESHOLD_RATIO = 0.80

# Stable prefix marking a compaction summary. Messages starting with this prefix
# are treated as summaries (not real user requests): they are excluded from
# retained recent messages and superseded by the next compaction summary.
SUMMARY_PREFIX = (
    "Another language model started to solve this problem and produced a summary "
    "of its thinking process. You also have access to the state of the tools that "
    "were used by that language model. Use this to build on the work that has "
    "already been done and avoid duplicating work. Here is the summary produced by "
    "the other language model, use the information in this summary to assist with "
    "your own analysis:"
)

# Concise handoff prompt modeled after Codex's checkpoint compaction: focus on
# decisions, constraints and next steps instead of replaying raw tool output.
DEFAULT_SUMMARY_PROMPT = """You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made (with rationale)
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue (file paths, commands, errors, exact values)

Rules:
- Be concise, structured, and actionable.
- If an earlier compaction summary is present, merge and update it instead of repeating it; do not duplicate facts across sections.
- Do not copy raw tool output or logs; keep only conclusions, exact paths/commands/values that matter, and unresolved errors.
- Drop stale or superseded details.

Wrap your summary in <summary></summary> tags."""


@dataclass
class CompactionConfig:
    """Configuration for the compaction service.

    The compaction service monitors token usage and automatically summarizes
    conversation history when approaching the model's context window limit.

    Attributes:
            enabled: Whether compaction is enabled. Defaults to True.
            threshold_ratio: Ratio of context window at which compaction triggers (0.0-1.0).
                    E.g., 0.80 means compact when context reaches 80% of model's limit.
            model: Optional model to use for generating summaries. If None, uses the agent's model.
            summary_prompt: Custom prompt for summary generation.
            context_window: Optional explicit context window in tokens. When set it
                    overrides the pricing-table lookup (and avoids the default fallback).
            retained_context_tokens: Token budget for recent messages kept after
                    compaction (0 keeps only the summary). Recent turns preserve
                    exact user requests and tool results the summary may compress away.
            max_tool_result_chars: Per tool result character cap when preparing
                    summarization input or trimming retained context.
            dedupe_tool_results: Collapse older identical tool results when preparing
                    summarization input and retained context.
            summary_retry_limit: Max retries when the summarization request itself
                    exceeds the model context window (oldest items are dropped each retry).
    """

    enabled: bool = True
    threshold_ratio: float = DEFAULT_THRESHOLD_RATIO
    model: str | None = None
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT
    context_window: int | None = None
    retained_context_tokens: int = 20_000
    max_tool_result_chars: int = 4_000
    dedupe_tool_results: bool = True
    summary_retry_limit: int = 5


@dataclass
class CompactionResult:
    """Result of a compaction operation.

    Attributes:
            compacted: Whether compaction was performed.
            original_tokens: Token count before compaction.
            new_tokens: Token count after compaction (estimated from summary output tokens).
            summary: The generated summary text (if compaction was performed).
            retained_messages: Number of recent history messages kept alongside the summary.
            removed_messages: Number of history messages replaced by the summary.
    """

    compacted: bool
    original_tokens: int = 0
    new_tokens: int = 0
    summary: str | None = None
    retained_messages: int = 0
    removed_messages: int = 0


@dataclass
class TokenUsage:
    """Token usage tracking for compaction decisions.

    Attributes:
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.
            cache_creation_tokens: Number of tokens used to create cache (Anthropic).
            cache_read_tokens: Number of cached tokens read.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Calculate total tokens for compaction threshold check.

        This matches the Anthropic SDK's calculation:
        input_tokens + cache_creation_input_tokens + cache_read_input_tokens + output_tokens
        """
        return (
            self.input_tokens
            + self.cache_creation_tokens
            + self.cache_read_tokens
            + self.output_tokens
        )

    @classmethod
    def from_usage(cls, usage: ChatInvokeUsage | None) -> TokenUsage:
        """Create TokenUsage from ChatInvokeUsage."""
        if usage is None:
            return cls()

        return cls(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cache_creation_tokens=usage.prompt_cache_creation_tokens or 0,
            cache_read_tokens=usage.prompt_cached_tokens or 0,
        )
