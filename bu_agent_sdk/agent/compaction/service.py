"""
Compaction service for managing conversation context.

This service monitors token usage and automatically compresses conversation
history when it approaches the model's context window limit.

The strategy is modeled after Codex's checkpoint compaction:
1. Summarize older history into a concise handoff summary (progress, key
   decisions, constraints, next steps, critical references).
2. Mark summaries with a stable prefix so repeated compactions merge/update the
   previous summary instead of keeping duplicate summaries.
3. Retain recent conversation turns within a token budget so exact user
   requests and tool results survive alongside the summary.
4. Deduplicate and truncate oversized tool results in the summarization input,
   and drop the oldest turns if the summarization request itself is too large.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bu_agent_sdk.agent.compaction.models import (
    SUMMARY_PREFIX,
    CompactionConfig,
    CompactionResult,
    TokenUsage,
)
from bu_agent_sdk.llm.messages import (
    AssistantMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)

if TYPE_CHECKING:
    from bu_agent_sdk.llm.base import BaseChatModel
    from bu_agent_sdk.llm.views import ChatInvokeUsage
    from bu_agent_sdk.tokens import TokenCost

log = logging.getLogger(__name__)

# Default context window if model info not available
DEFAULT_CONTEXT_WINDOW = 128_000

# Placeholder used when a tool result has been destroyed to save context.
COMPACTED_TOOL_PLACEHOLDER = "<removed to save context>"

# Only deduplicate tool results long enough to matter; short acknowledgements
# ("ok", "Exit code: 0") are cheaper to keep than to replace with a marker.
MIN_DEDUPE_CHARS = 80

# Reserve tokens for the summary prompt, response and serialization overhead.
SUMMARY_RESERVE_TOKENS = 4_096

# Minimum useful size for a retained or truncated message.
MIN_TRUNCATED_CHARS = 64

_CONTEXT_WINDOW_ERROR_MARKERS = (
    "context length",
    "context window",
    "context_length_exceeded",
    "maximum context",
    "max context",
    "too many tokens",
    "token limit",
    "prompt is too long",
    "input is too long",
    "reduce the length",
)


def approx_token_count(text: str) -> int:
    """Cheap token estimate based on UTF-8 bytes (~4 bytes per token)."""
    if not text:
        return 0
    return max(1, len(text.encode("utf-8")) // 4)


def is_summary_message(text: str) -> bool:
    """Return True when text is a compaction summary produced by this service."""
    return text.startswith(SUMMARY_PREFIX)


def _message_text(message: BaseMessage) -> str:
    """Return the model-visible text of a message.

    Destroyed tool messages retain their full content in memory for debugging,
    but the model only sees the short placeholder.
    """
    if isinstance(message, ToolMessage) and message.destroyed:
        return message.placeholder or COMPACTED_TOOL_PLACEHOLDER
    return getattr(message, "text", "") or ""


def estimate_message_tokens(message: BaseMessage) -> int:
    """Estimate tokens for one message including tool call metadata."""
    tokens = approx_token_count(_message_text(message)) + 4
    if isinstance(message, AssistantMessage) and message.tool_calls:
        for call in message.tool_calls:
            tokens += approx_token_count(call.function.name)
            tokens += approx_token_count(call.function.arguments)
            tokens += 8
    return tokens


def truncate_middle(text: str, max_chars: int) -> str:
    """Keep the head and tail of text, marking the omitted middle."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = f"\n... [truncated {len(text) - max_chars} chars] ...\n"
    if max_chars <= len(marker) + 16:
        return text[:max_chars]
    keep = max_chars - len(marker)
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def _copy_with_text(message: BaseMessage, text: str) -> BaseMessage:
    if isinstance(message, ToolMessage):
        return message.model_copy(
            update={
                "content": text,
                "destroyed": False,
                "placeholder": None,
            }
        )
    return message.model_copy(update={"content": text})


def _repair_message_sequence(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drop orphan tool results and incomplete assistant tool-call blocks."""
    result: list[BaseMessage] = []
    pending: set[str] = set()
    assistant_idx = 0

    def drop_incomplete() -> None:
        nonlocal pending
        if pending:
            del result[assistant_idx:]
            pending = set()

    for message in messages:
        if isinstance(message, AssistantMessage) and message.tool_calls:
            drop_incomplete()
            assistant_idx = len(result)
            result.append(message)
            pending = {call.id for call in message.tool_calls}
        elif isinstance(message, ToolMessage):
            if message.tool_call_id in pending:
                pending.discard(message.tool_call_id)
                result.append(message)
        else:
            drop_incomplete()
            result.append(message)
    drop_incomplete()
    return result


def _is_context_window_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _CONTEXT_WINDOW_ERROR_MARKERS)


@dataclass
class CompactionService:
    """Service for managing conversation context through compaction.

    The service monitors token usage after each LLM response and triggers
    compaction when the threshold is exceeded. During compaction:
    1. Older conversation history is sent to an LLM with a handoff summary prompt
    2. The LLM generates a concise structured summary
    3. Old history is replaced by the summary plus recent retained turns
    4. The summary is prefixed with ``SUMMARY_PREFIX`` so later compactions
       recognize and update it instead of duplicating it

    The threshold is calculated dynamically based on the model's context window:
    threshold = context_window * threshold_ratio

    Attributes:
            config: Configuration for compaction behavior.
            llm: The language model to use for generating summaries.
                 If None, must be set before calling check_and_compact.
            token_cost: TokenCost service for fetching model context limits.
    """

    config: CompactionConfig = field(default_factory=CompactionConfig)
    llm: BaseChatModel | None = None
    token_cost: TokenCost | None = None

    # Internal state
    _last_usage: TokenUsage = field(default_factory=TokenUsage, repr=False)
    _context_limit_cache: dict[str, int] = field(default_factory=dict, repr=False)
    _threshold_cache: dict[str, int] = field(default_factory=dict, repr=False)
    _fallback_warned: set[str] = field(default_factory=set, repr=False)

    def update_usage(self, usage: ChatInvokeUsage | None) -> None:
        """Update the tracked token usage from a response.

        Args:
                usage: The usage information from the last LLM response.
        """
        self._last_usage = TokenUsage.from_usage(usage)

    async def get_model_context_limit(self, model: str) -> int:
        """Get the context window limit for a model.

        Resolution order:
        1. ``CompactionConfig.context_window`` (explicit CLI/env override).
        2. LiteLLM pricing table (``max_input_tokens`` / ``max_tokens``).
        3. ``DEFAULT_CONTEXT_WINDOW`` with a one-time visible warning.
        """
        # Check cache first
        if model in self._context_limit_cache:
            return self._context_limit_cache[model]

        if self.config.context_window is not None:
            context_limit = self.config.context_window
        else:
            context_limit = DEFAULT_CONTEXT_WINDOW
            found = False
            if self.token_cost is not None:
                try:
                    pricing = await self.token_cost.get_model_pricing(model)
                    if pricing:
                        # Use max_input_tokens if available, otherwise max_tokens
                        if pricing.max_input_tokens:
                            context_limit = pricing.max_input_tokens
                            found = True
                        elif pricing.max_tokens:
                            context_limit = pricing.max_tokens
                            found = True
                except Exception as e:
                    log.debug(f"Failed to fetch model pricing for {model}: {e}")

            if not found and model not in self._fallback_warned:
                self._fallback_warned.add(model)
                log.warning(
                    "No context window found for model %s; falling back to %d tokens. "
                    "Set LLM_CONTEXT_WINDOW or --context-window to override.",
                    model,
                    DEFAULT_CONTEXT_WINDOW,
                )

        # Cache the result
        self._context_limit_cache[model] = context_limit
        log.debug(f"Model {model} context limit: {context_limit}")
        return context_limit

    async def get_threshold_for_model(self, model: str) -> int:
        """Get the compaction threshold for a specific model."""
        # Check cache first
        if model in self._threshold_cache:
            return self._threshold_cache[model]

        context_limit = await self.get_model_context_limit(model)
        threshold = int(context_limit * self.config.threshold_ratio)

        # Cache the result
        self._threshold_cache[model] = threshold
        log.debug(
            f"Model {model} compaction threshold: {threshold} ({self.config.threshold_ratio * 100:.0f}% of {context_limit})"
        )
        return threshold

    async def should_compact(self, model: str) -> bool:
        """Check if compaction should be triggered based on current token usage.

        Returns:
                True if token usage exceeds the threshold and compaction is enabled.
        """
        if not self.config.enabled:
            return False

        threshold = await self.get_threshold_for_model(model)
        should = self._last_usage.total_tokens >= threshold

        if should:
            log.info(
                f"Compaction triggered: {self._last_usage.total_tokens} tokens >= {threshold} threshold "
                f"(model: {model}, ratio: {self.config.threshold_ratio})"
            )

        return should

    async def compact(
        self,
        messages: list[BaseMessage],
        llm: BaseChatModel | None = None,
    ) -> CompactionResult:
        """Perform compaction on the message history.

        This method:
        1. Prepares the messages for summarization (dedupe/truncate tool results)
        2. Pre-trims oldest turns if the estimated input exceeds the context window
        3. Appends the summary prompt as a user message
        4. Calls the LLM to generate a summary, retrying by dropping the oldest
           turn when the provider reports a context-window error
        5. Extracts the summary and returns it

        Args:
                messages: The current message history to compact.
                llm: Optional LLM to use for summarization. Falls back to self.llm.

        Returns:
                CompactionResult containing the summary and token information.

        Raises:
                ValueError: If no LLM is available for summarization.
        """
        model = llm or self.llm
        if model is None:
            raise ValueError(
                "No LLM available for compaction. Provide an LLM or set self.llm."
            )

        original_tokens = self._last_usage.total_tokens
        threshold = await self.get_threshold_for_model(model.model)

        log.info(
            f"Token usage {original_tokens} has exceeded the threshold of "
            f"{threshold}. Performing compaction."
        )

        # Prepare messages for summarization
        history = self._prepare_messages_for_summary(messages)

        # Pre-trim when the estimated request is close to the context window.
        try:
            context_limit = await self.get_model_context_limit(model.model)
            reserve = min(
                SUMMARY_RESERVE_TOKENS, max(256, context_limit // 4)
            )
            max_input_tokens = max(
                256,
                context_limit
                - reserve
                - approx_token_count(self.config.summary_prompt),
            )
            history = self._trim_messages_to_budget(history, max_input_tokens)
        except Exception as exc:  # pragma: no cover - defensive fallback
            log.debug("Failed to pre-trim compaction input: %s", exc)

        response = None
        retries = max(1, self.config.summary_retry_limit)
        for attempt in range(retries):
            request_messages = [
                *history,
                UserMessage(content=self.config.summary_prompt),
            ]
            try:
                response = await model.ainvoke(messages=request_messages)
                break
            except Exception as exc:
                if not _is_context_window_error(exc) or attempt >= retries - 1:
                    raise
                trimmed = self._drop_oldest_turn(history)
                if trimmed is None:
                    raise
                log.warning(
                    "Summarization request exceeded context window; dropped oldest "
                    "history item and retrying (%d/%d).",
                    attempt + 1,
                    retries,
                )
                history = trimmed

        if response is None:  # pragma: no cover - loop always returns or raises
            raise RuntimeError("Compaction request completed without a response")

        summary_text = response.content or ""

        # Extract summary from tags if present
        extracted_summary = self._extract_summary(summary_text)
        if not extracted_summary:
            extracted_summary = "(no summary available)"

        new_tokens = response.usage.completion_tokens if response.usage else 0

        log.info(f"Compaction complete. New token usage: {new_tokens}")

        return CompactionResult(
            compacted=True,
            original_tokens=original_tokens,
            new_tokens=new_tokens,
            summary=extracted_summary,
        )

    async def check_and_compact(
        self,
        messages: list[BaseMessage],
        llm: BaseChatModel | None = None,
    ) -> tuple[list[BaseMessage], CompactionResult]:
        """Check token usage and compact if threshold exceeded.

        This is the main entry point for the compaction service. It checks
        if compaction is needed and performs it if so.

        Args:
                messages: The current message history.
                llm: Optional LLM to use for summarization.

        Returns:
                A tuple of (new_messages, result) where new_messages is either
                the original messages (if no compaction) or retained recent
                messages plus the summary message (if compacted).
        """
        model = llm or self.llm
        if model is None:
            return messages, CompactionResult(compacted=False)

        if not await self.should_compact(model.model):
            return messages, CompactionResult(compacted=False)

        result = await self.compact(messages, llm)

        new_messages = self.create_compacted_messages(
            result.summary or "", history=messages
        )
        retained = sum(
            1
            for msg in new_messages
            if not (
                isinstance(msg, UserMessage)
                and is_summary_message(msg.text)
            )
        )
        history_count = sum(
            1 for msg in messages if not isinstance(msg, SystemMessage)
        )
        result.retained_messages = retained
        result.removed_messages = max(0, history_count - retained)
        return new_messages, result

    def create_compacted_messages(
        self,
        summary: str,
        history: list[BaseMessage] | None = None,
    ) -> list[BaseMessage]:
        """Create a new message list from a summary and retained recent turns.

        The summary is placed last and prefixed with ``SUMMARY_PREFIX`` (matching
        Codex's checkpoint format), so the next compaction can recognize and
        merge it instead of duplicating it. Recent turns within
        ``retained_context_tokens`` are kept before the summary so exact user
        requests and tool results are not lost to summarization.

        Args:
                summary: The summary text to use as the conversation checkpoint.
                history: Original history used to select recent messages to keep.

        Returns:
                A list of messages: retained recent messages followed by the
                prefixed summary user message.
        """
        summary_body = summary or "(no summary available)"
        summary_message = UserMessage(
            content=f"{SUMMARY_PREFIX}\n{summary_body}"
        )
        if not history:
            return [summary_message]

        retained = self._select_retained_messages(history)
        return [*retained, summary_message]

    def _select_retained_messages(
        self,
        history: list[BaseMessage],
    ) -> list[BaseMessage]:
        """Keep recent complete turns within the configured token budget."""
        budget = self.config.retained_context_tokens
        if budget <= 0:
            return []

        candidates: list[BaseMessage] = []
        for message in history:
            if isinstance(message, SystemMessage):
                continue
            if isinstance(message, UserMessage) and is_summary_message(
                message.text
            ):
                # Old summaries are superseded by the new summary.
                continue
            candidates.append(message)

        if self.config.dedupe_tool_results:
            candidates = self._dedupe_tool_results(candidates)

        # Split into turn segments starting at each real user message.
        segments: list[list[BaseMessage]] = []
        current: list[BaseMessage] = []
        for message in candidates:
            if isinstance(message, UserMessage):
                if current:
                    segments.append(current)
                current = [message]
            elif current:
                current.append(message)
            else:
                # Leading non-user messages (rare) form their own segment.
                current = [message]
        if current:
            segments.append(current)

        selected: list[list[BaseMessage]] = []
        remaining = budget
        for segment in reversed(segments):
            if remaining <= 0:
                break
            segment_tokens = sum(estimate_message_tokens(m) for m in segment)
            if segment_tokens <= remaining:
                selected.append(segment)
                remaining -= segment_tokens
            else:
                # Only trim the newest turn when it alone exceeds the budget;
                # older turns that no longer fit are dropped as a whole instead
                # of keeping a fragment that duplicates the summary.
                if not selected:
                    fitted = self._fit_segment_to_budget(segment, remaining)
                    if fitted:
                        selected.append(fitted)
                remaining = 0
                break

        selected.reverse()
        retained = [message for segment in selected for message in segment]
        return _repair_message_sequence(retained)

    def _fit_segment_to_budget(
        self,
        segment: list[BaseMessage],
        budget: int,
    ) -> list[BaseMessage]:
        """Trim a single turn so it fits in the remaining token budget."""
        if budget <= 0:
            return []
        trimmed = list(segment)

        for _ in range(64):
            tokens = sum(estimate_message_tokens(m) for m in trimmed)
            if tokens <= budget:
                return trimmed
            largest_idx = None
            largest_len = MIN_TRUNCATED_CHARS
            for idx, message in enumerate(trimmed):
                text = _message_text(message)
                if len(text) > largest_len:
                    largest_len = len(text)
                    largest_idx = idx
            if largest_idx is None:
                break
            message = trimmed[largest_idx]
            text = _message_text(message)
            excess_tokens = max(1, tokens - budget)
            target_chars = max(
                MIN_TRUNCATED_CHARS,
                len(text) - excess_tokens * 4,
            )
            if target_chars >= len(text):
                target_chars = max(MIN_TRUNCATED_CHARS, len(text) - 1)
            if target_chars >= len(text):
                break
            trimmed[largest_idx] = _copy_with_text(
                message, truncate_middle(text, target_chars)
            )

        # If truncation is not enough, drop oldest messages but keep valid pairs.
        while len(trimmed) > 1 and sum(
            estimate_message_tokens(m) for m in trimmed
        ) > budget:
            trimmed = _repair_message_sequence(trimmed[1:])
            if not trimmed:
                break

        if not trimmed:
            return []
        tokens = sum(estimate_message_tokens(m) for m in trimmed)
        if tokens > budget:
            last = trimmed[-1]
            text = _message_text(last)
            target_chars = max(16, budget * 4 - 8)
            if len(text) > target_chars:
                trimmed[-1] = _copy_with_text(
                    last, truncate_middle(text, target_chars)
                )
        return trimmed

    def _prepare_messages_for_summary(
        self,
        messages: list[BaseMessage],
    ) -> list[BaseMessage]:
        """Prepare messages for summarization.

        - Removes tool_calls from the last assistant message to avoid API errors
          (tool_use requires tool_result which we won't have).
        - Collapses older identical tool results into a short marker.
        - Truncates oversized tool results (head + tail) so raw output does not
          dominate the summarization input.
        - Keeps previous summary messages in the input so the new summary can
          merge and update them instead of duplicating prior decisions.

        Args:
                messages: The original message history.

        Returns:
                A cleaned copy of the messages suitable for summarization.
        """
        if not messages:
            return []

        prepared: list[BaseMessage] = []
        for i, msg in enumerate(messages):
            is_last = i == len(messages) - 1
            if is_last and isinstance(msg, AssistantMessage) and msg.tool_calls:
                # Remove tool_calls from the last assistant message.
                # Keep the content if there is any text.
                if msg.content:
                    prepared.append(
                        AssistantMessage(
                            content=msg.content,
                            tool_calls=None,
                        )
                    )
                # If no content, skip this message entirely
            else:
                prepared.append(msg)

        if self.config.dedupe_tool_results:
            prepared = self._dedupe_tool_results(prepared)
        prepared = self._truncate_long_tool_results(
            prepared, self.config.max_tool_result_chars
        )
        return prepared

    def _dedupe_tool_results(
        self,
        messages: list[BaseMessage],
    ) -> list[BaseMessage]:
        """Replace older identical tool results with a compact marker."""
        result = list(messages)
        seen: set[tuple[str, str]] = set()
        for index in range(len(result) - 1, -1, -1):
            message = result[index]
            if not isinstance(message, ToolMessage) or message.destroyed:
                continue
            if not isinstance(message.content, str):
                continue
            text = message.content
            if len(text) < MIN_DEDUPE_CHARS:
                continue
            key = (message.tool_name, text)
            if key in seen:
                marker = (
                    f"[duplicate {message.tool_name} result omitted: "
                    f"{len(text)} chars identical to a later call]"
                )
                result[index] = message.model_copy(
                    update={
                        "content": marker,
                        "destroyed": False,
                        "placeholder": None,
                    }
                )
            else:
                seen.add(key)
        return result

    def _truncate_long_tool_results(
        self,
        messages: list[BaseMessage],
        max_chars: int,
    ) -> list[BaseMessage]:
        """Truncate oversized tool results in summarization input."""
        if max_chars <= 0:
            return list(messages)
        result = list(messages)
        for index, message in enumerate(result):
            if not isinstance(message, ToolMessage) or message.destroyed:
                continue
            if not isinstance(message.content, str):
                continue
            if len(message.content) > max_chars:
                result[index] = message.model_copy(
                    update={
                        "content": truncate_middle(message.content, max_chars),
                        "destroyed": False,
                        "placeholder": None,
                    }
                )
        return result

    def _trim_messages_to_budget(
        self,
        messages: list[BaseMessage],
        max_tokens: int,
    ) -> list[BaseMessage]:
        """Drop oldest turns until the estimated input fits max_tokens."""
        system = [m for m in messages if isinstance(m, SystemMessage)]
        rest = [m for m in messages if not isinstance(m, SystemMessage)]
        if not rest:
            return messages
        while (
            len(rest) > 1
            and sum(estimate_message_tokens(m) for m in system + rest)
            > max_tokens
        ):
            rest = _repair_message_sequence(rest[1:])
            if not rest:
                break
        return [*system, *rest]

    def _drop_oldest_turn(
        self,
        messages: list[BaseMessage],
    ) -> list[BaseMessage] | None:
        """Drop the oldest non-system turn; return None when nothing remains."""
        system = [m for m in messages if isinstance(m, SystemMessage)]
        rest = [m for m in messages if not isinstance(m, SystemMessage)]
        if not rest:
            return None
        rest = _repair_message_sequence(rest[1:])
        return [*system, *rest]

    def _extract_summary(self, text: str) -> str:
        """Extract summary content from <summary></summary> tags.

        If tags are not found, returns the original text.

        Args:
                text: The response text that may contain summary tags.

        Returns:
                The extracted summary or the original text.
        """
        # Try to extract content between <summary> tags
        pattern = r"<summary>(.*?)</summary>"
        match = re.search(pattern, text, re.DOTALL)

        if match:
            return match.group(1).strip()

        # No tags found, return original text
        return text.strip()

    def reset(self) -> None:
        """Reset the service state.

        Clears tracked token usage and cached thresholds.
        """
        self._last_usage = TokenUsage()
        self._context_limit_cache.clear()
        self._threshold_cache.clear()
        self._fallback_warned.clear()
