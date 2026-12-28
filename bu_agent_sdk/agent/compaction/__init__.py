"""
Compaction subservice for managing conversation context.

Automatically summarizes and compresses conversation history when token usage
approaches model's context window
"""

from bu_agent_sdk.agent.compaction.models import (
    DEFAULT_SUMMARY_PROMPT,
    SUMMARY_PREFIX,
    CompactionConfig,
    CompactionResult,
    TokenUsage,
)
from bu_agent_sdk.agent.compaction.service import (
    CompactionService,
    approx_token_count,
    is_summary_message,
)

__all__ = [
    "CompactionConfig",
    "CompactionResult",
    "CompactionService",
    "DEFAULT_SUMMARY_PROMPT",
    "SUMMARY_PREFIX",
    "TokenUsage",
    "approx_token_count",
    "is_summary_message",
]
