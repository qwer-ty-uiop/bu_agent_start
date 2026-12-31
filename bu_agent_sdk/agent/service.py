"""
Simple agentic loop implementation with native tool calling.

Usage:
    from bu_agent_sdk.llm import ChatOpenAI
    from bu_agent_sdk.tools import tool
    from bu_agent_sdk import Agent

    @tool("Search the web")
    async def search(query: str) -> str:
        return f"Results for {query}"

    agent = Agent(
        llm=ChatOpenAI(model="gpt-4o"),
        tools=[search],
    )

    response = await agent.query("Find information about Python")
    follow_up = await agent.query("Tell me more about that")

    # Compaction is enabled by default with dynamic thresholds based on model limits
    from bu_agent_sdk.agent.compaction import CompactionConfig

    agent = Agent(
        llm=ChatOpenAI(model="gpt-4o"),
        tools=[search],
        # Custom threshold ratio (default is 0.80 = 80% of model's context window)
        compaction=CompactionConfig(threshold_ratio=0.70),
        # Or disable compaction entirely:
        # compaction=CompactionConfig(enabled=False),
    )

    # Access usage statistics:
    summary = await agent.usage
    print(f"Total tokens: {summary.total_tokens}")
    print(f"Total cost: ${summary.total_cost:.4f}")
"""


class TaskComplete(Exception):
    """Exception raised when a task is completed via the done tool.

    This provides explicit task completion signaling instead of relying on
    the absence of tool calls. The agent loop catches this exception and
    returns the completion message.

    Attributes:
        message: A description of why the task is complete and what was accomplished.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


import asyncio
import json
import logging
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path

from bu_agent_sdk.agent.compaction import CompactionConfig, CompactionService

logger = logging.getLogger("bu_agent_sdk.agent")
from bu_agent_sdk.agent.events import (
    AgentEvent,
    FinalResponseEvent,
    HiddenUserMessageEvent,
    StepCompleteEvent,
    StepStartEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from bu_agent_sdk.llm.base import BaseChatModel, ToolChoice, ToolDefinition
from bu_agent_sdk.llm.exceptions import ModelProviderError, ModelRateLimitError
from bu_agent_sdk.llm.messages import (
    AssistantMessage,
    BaseMessage,
    ContentPartImageParam,
    ContentPartTextParam,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from bu_agent_sdk.llm.views import ChatInvokeCompletion
from bu_agent_sdk.observability import Laminar, observe
from bu_agent_sdk.tokens import TokenCost, UsageSummary
from bu_agent_sdk.tools.decorator import Tool


class _ToolGate:
    """Reader/writer gate for tool execution within one event loop.

    Tools with ``supports_parallel=True`` acquire shared access and may run
    concurrently with each other. Every other tool acquires exclusive access, so
    read-modify-write tools (write/edit/delete/move) never overlap with each
    other or with read tools. The gate lives in-process only; it never locks
    files or directories, so other processes are unaffected.
    """

    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @asynccontextmanager
    async def access(self, *, shared: bool):
        async with self._condition:
            if shared:
                await self._condition.wait_for(
                    lambda: not self._writer and self._waiting_writers == 0
                )
                self._readers += 1
            else:
                self._waiting_writers += 1
                try:
                    await self._condition.wait_for(
                        lambda: not self._writer and self._readers == 0
                    )
                finally:
                    self._waiting_writers -= 1
                    # Wake readers if this writer was cancelled while waiting.
                    self._condition.notify_all()
                self._writer = True
        try:
            yield
        finally:
            async with self._condition:
                if shared:
                    self._readers -= 1
                    if self._readers == 0:
                        self._condition.notify_all()
                else:
                    self._writer = False
                    self._condition.notify_all()


@dataclass
class Agent:
    """
    Simple agentic loop that manages tool calling and message history.

    The agent will:
    1. Send the task to the LLM with available tools
    2. If the LLM returns tool calls, execute them and add results to history
    3. Repeat until the LLM returns a text response without tool calls
    4. Return the final response

    When compaction is enabled, the agent will automatically compress the
    conversation history when token usage exceeds the configured threshold.

    Attributes:
        llm: The language model to use for the agent.
        tools: List of Tool instances (created with @tool decorator).
        system_prompt: Optional system prompt to guide the agent.
        max_iterations: Maximum number of LLM calls before stopping.
        tool_choice: How the LLM should choose tools ('auto', 'required', 'none').
        compaction: Optional configuration for automatic context compaction.
        include_cost: Whether to calculate costs (requires fetching pricing data).
        dependency_overrides: Optional dict to override tool dependencies.
    """

    llm: BaseChatModel
    tools: list[Tool]
    system_prompt: str | None = None
    max_iterations: int = 200  # 200 steps max for now
    tool_choice: ToolChoice = "auto"
    compaction: CompactionConfig | None = None
    include_cost: bool = False
    dependency_overrides: dict | None = None
    ephemeral_storage_path: Path | None = None
    """Path to store destroyed ephemeral message content. If None, content is discarded."""
    ephemeral_max_chars: int = 60_000
    """Global character budget for live ephemeral tool outputs.

    Per-tool keep counts alone can still leave a large context when a tool
    returns huge output. When the total exceeds this budget, the oldest
    ephemeral results are folded into short previews first. Set to 0 to
    disable the global budget.
    """
    require_done_tool: bool = False
    """If True, the agent will only finish when the 'done' tool is called, not when LLM returns no tool calls."""
    llm_max_retries: int = 5
    """Maximum retries for LLM errors at the agent level (matches browser-use default)."""
    llm_retry_base_delay: float = 1.0
    """Base delay in seconds for exponential backoff on LLM retries."""
    llm_retry_max_delay: float = 60.0
    """Maximum delay in seconds between LLM retry attempts."""
    llm_retryable_status_codes: set[int] = field(
        default_factory=lambda: {429, 500, 502, 503, 504}
    )
    """HTTP status codes that trigger retries (matches browser-use)."""

    # Internal state
    _messages: list[BaseMessage] = field(default_factory=list, repr=False)
    _tool_map: dict[str, Tool] = field(default_factory=dict, repr=False)
    _compaction_service: CompactionService | None = field(default=None, repr=False)
    _token_cost: TokenCost = field(default_factory=TokenCost, repr=False)
    _tool_gate: _ToolGate | None = field(default=None, init=False, repr=False)

    def _gate(self) -> _ToolGate:
        """Return this agent's tool gate.

        Each Agent owns its gate so a nested agent (e.g. a subagent tool) can
        execute its own tools without deadlocking on the parent's exclusive
        tool lock, while the parent still serializes its other tools against
        the subagent call.
        """
        if self._tool_gate is None:
            self._tool_gate = _ToolGate()
        return self._tool_gate

    def __post_init__(self):
        # Validate that all tools are Tool instances
        for t in self.tools:
            assert isinstance(
                t, Tool
            ), f"Expected Tool instance, got {type(t).__name__}. Did you forget to use the @tool decorator?"

        # Build tool lookup map
        self._tool_map = {t.name: t for t in self.tools}

        # Initialize token cost service
        self._token_cost = TokenCost(include_cost=self.include_cost)

        # Initialize compaction service (enabled by default)
        # Use provided config or create default (which has enabled=True)
        compaction_config = (
            self.compaction if self.compaction is not None else CompactionConfig()
        )
        self._compaction_service = CompactionService(
            config=compaction_config,
            llm=self.llm,
            token_cost=self._token_cost,
        )

    @property
    def tool_definitions(self) -> list[ToolDefinition]:
        """Get tool definitions for all registered tools."""
        return [t.definition for t in self.tools]

    @property
    def messages(self) -> list[BaseMessage]:
        """Get the current message history (read-only copy)."""
        return list(self._messages)

    @property
    def token_cost(self) -> TokenCost:
        """Get the token cost service for direct access to usage tracking."""
        return self._token_cost

    async def get_usage(self) -> UsageSummary:
        """Get usage summary for the agent.

        Returns:
            UsageSummary with token counts and costs.
        """
        return await self._token_cost.get_usage_summary()

    def clear_history(self):
        """Clear the message history and token usage."""
        self._messages = []
        self._token_cost.clear_history()

    def fork(
        self,
        *,
        system_prompt: str | None = None,
        dependency_overrides: dict | None = None,
    ) -> "Agent":
        """Create an independent copy of this agent with the same context.

        The returned agent shares the LLM, tool definitions and configuration
        but owns its message history (deep-copied), token accounting, tool
        gate and compaction service. Mutating either agent afterwards (new
        turns, compaction, tool-result folding) never affects the other.

        Args:
            system_prompt: Optional replacement system prompt.
            dependency_overrides: Optional replacement dependency overrides.
                Callers that inject a workspace context should pass overrides
                bound to the fork's own context.
        """
        if dependency_overrides is not None:
            overrides = dict(dependency_overrides)
        elif self.dependency_overrides is not None:
            overrides = dict(self.dependency_overrides)
        else:
            overrides = None
        clone = Agent(
            llm=self.llm,
            tools=list(self.tools),
            system_prompt=(
                self.system_prompt if system_prompt is None else system_prompt
            ),
            max_iterations=self.max_iterations,
            tool_choice=self.tool_choice,
            compaction=(
                replace(self.compaction)
                if self.compaction is not None
                else None
            ),
            include_cost=self.include_cost,
            dependency_overrides=overrides,
            ephemeral_storage_path=self.ephemeral_storage_path,
            ephemeral_max_chars=self.ephemeral_max_chars,
            require_done_tool=self.require_done_tool,
            llm_max_retries=self.llm_max_retries,
            llm_retry_base_delay=self.llm_retry_base_delay,
            llm_retry_max_delay=self.llm_retry_max_delay,
            llm_retryable_status_codes=set(self.llm_retryable_status_codes),
        )
        clone._messages = [
            message.model_copy(deep=True) for message in self._messages
        ]
        return clone

    def load_history(self, messages: list[BaseMessage]) -> None:
        """Load message history to continue a previous conversation.

        Use this to resume a conversation from previously saved state,
        e.g., when loading from a database on a new machine.

        Note: The system prompt will NOT be re-added on the next query()
        call since _messages will be non-empty.

        Args:
                messages: List of BaseMessage instances to load.

        Example:
                # Load and parse messages from your DB
                messages = [parse_message(row) for row in db.query(...)]

                agent = BU(llm=llm, tools=tools, ...)
                agent.load_history(messages)

                # Continue with follow-up
                response = await agent.query("Continue the task...")
        """
        self._messages = list(messages)
        self._token_cost.clear_history()

    @staticmethod
    def _tool_placeholder(message: ToolMessage, reason: str) -> str:
        """Build a short placeholder that keeps key metadata and a preview."""
        text = message.text
        size = len(text)
        if reason == "duplicate":
            return (
                f"<removed duplicate {message.tool_name} result: {size} chars "
                "identical to a later call>"
            )
        preview = " ".join(text.split())[:120]
        if preview:
            return (
                f"<removed {message.tool_name} output ({size} chars) to save "
                f"context; preview: {preview}>"
            )
        return (
            f"<removed {message.tool_name} output ({size} chars) to save context>"
        )

    def _destroy_tool_message(self, message: ToolMessage, reason: str) -> None:
        """Persist optional full output, then fold the message into a preview."""
        if message.destroyed:
            return

        # Save to disk if storage path is configured (for logs, debugging,
        # training data collection, etc.)
        if self.ephemeral_storage_path is not None:
            self.ephemeral_storage_path.mkdir(parents=True, exist_ok=True)
            filename = f"{message.tool_call_id}.json"
            filepath = self.ephemeral_storage_path / filename

            if isinstance(message.content, str):
                content_data: object = message.content
            else:
                content_data = [part.model_dump() for part in message.content]

            saved_data = {
                "tool_call_id": message.tool_call_id,
                "tool_name": message.tool_name,
                "content": content_data,
                "is_error": message.is_error,
            }
            filepath.write_text(json.dumps(saved_data, indent=2), encoding="utf-8")

        message.placeholder = self._tool_placeholder(message, reason)
        message.destroyed = True

    def _destroy_ephemeral_messages(self) -> None:
        """Fold old/duplicate tool outputs into short preview placeholders.

        Strategy:
        1. Deduplicate identical tool results: when the same tool returns the
           same long content again, the older copy is folded into a marker so
           the context does not contain the same output twice.
        2. Keep the last N outputs per ephemeral tool (N from the tool's
           ``ephemeral`` attribute), folding older ones into previews.
        3. Enforce a global character budget across live ephemeral outputs,
           folding the oldest first so a single huge tool cannot crowd out
           everything else.

        This should be called before each LLM invocation.
        """
        # 1. Deduplicate identical long tool results, keeping the newest copy.
        seen: set[tuple[str, str]] = set()
        for msg in reversed(self._messages):
            if not isinstance(msg, ToolMessage) or msg.destroyed:
                continue
            if not isinstance(msg.content, str):
                continue
            if len(msg.content) < 80:
                continue
            key = (msg.tool_name, msg.content)
            if key in seen:
                logger.debug(
                    "Destroying duplicate tool result: %s (%d chars)",
                    msg.tool_name,
                    len(msg.content),
                )
                self._destroy_tool_message(msg, "duplicate")
            else:
                seen.add(key)

        # 2. Per-tool ephemeral window: keep only the last N per tool.
        ephemeral_by_tool: dict[str, list[ToolMessage]] = {}
        for msg in self._messages:
            if not isinstance(msg, ToolMessage):
                continue
            if not msg.ephemeral or msg.destroyed:
                continue
            ephemeral_by_tool.setdefault(msg.tool_name, []).append(msg)

        for tool_name, messages in ephemeral_by_tool.items():
            tool = self._tool_map.get(tool_name)
            keep_count = (
                tool.ephemeral
                if tool is not None and isinstance(tool.ephemeral, int)
                else 1
            )
            messages_to_destroy = (
                messages[:-keep_count] if keep_count > 0 else messages
            )
            for msg in messages_to_destroy:
                logger.debug(
                    "Destroying ephemeral: %s (keeping last %d)",
                    msg.tool_name,
                    keep_count,
                )
                self._destroy_tool_message(msg, "ephemeral")

        # 3. Global character budget for live ephemeral outputs.
        if self.ephemeral_max_chars <= 0:
            return
        live = [
            msg
            for msg in self._messages
            if isinstance(msg, ToolMessage)
            and msg.ephemeral
            and not msg.destroyed
        ]
        total_chars = sum(len(msg.text) for msg in live)
        while total_chars > self.ephemeral_max_chars and len(live) > 1:
            oldest = live.pop(0)
            total_chars -= len(oldest.text)
            logger.debug(
                "Destroying ephemeral over budget: %s (%d chars)",
                oldest.tool_name,
                len(oldest.text),
            )
            self._destroy_tool_message(oldest, "budget")

    async def _execute_tool_call(self, tool_call: ToolCall) -> ToolMessage:
        """Execute a single tool call and return the result as a ToolMessage."""
        tool_name = tool_call.function.name
        tool = self._tool_map.get(tool_name)

        if tool is None:
            return ToolMessage(
                tool_call_id=tool_call.id,
                tool_name=tool_name,
                content=f"Error: Unknown tool '{tool_name}'",
                is_error=True,
            )

        # Create Laminar span for tool execution
        if Laminar is not None:
            span_context = Laminar.start_as_current_span(
                name=tool_name,
                input={
                    "tool": tool_name,
                    "arguments": tool_call.function.arguments,
                },
                span_type="TOOL",
            )
        else:
            span_context = nullcontext()

        # Handle TaskComplete outside the span context to avoid it being logged as an error
        task_complete_exception = None

        with span_context:
            try:
                # Parse arguments
                args = json.loads(tool_call.function.arguments)

                # Execute the tool (with dependency overrides if configured).
                # The gate serializes non-parallel tools against every other
                # tool so concurrent calls cannot lose file updates.
                async with self._gate().access(shared=tool.supports_parallel):
                    result = await tool.execute(
                        _overrides=self.dependency_overrides, **args
                    )

                # Check if the tool is marked as ephemeral (can be bool or int for keep count)
                is_ephemeral = bool(tool.ephemeral)  # Convert int to bool (2 -> True)

                tool_message = ToolMessage(
                    tool_call_id=tool_call.id,
                    tool_name=tool_name,
                    content=result,
                    is_error=False,
                    ephemeral=is_ephemeral,
                )

                # Set span output
                if Laminar is not None:
                    Laminar.set_span_output(
                        {
                            "result": (
                                result[:500]
                                if isinstance(result, str)
                                else str(result)[:500]
                            )
                        }
                    )

                return tool_message

            except json.JSONDecodeError as e:
                error_msg = f"Error parsing arguments: {e}"
                if Laminar is not None:
                    Laminar.set_span_output({"error": error_msg})
                return ToolMessage(
                    tool_call_id=tool_call.id,
                    tool_name=tool_name,
                    content=error_msg,
                    is_error=True,
                )
            except TaskComplete as e:
                # Capture TaskComplete to re-raise after span closes cleanly
                if Laminar is not None:
                    Laminar.set_span_output({"task_complete": True, "message": str(e)})
                task_complete_exception = e
            except Exception as e:
                logger.exception("Tool '%s' raised an exception", tool_name)
                error_msg = f"Error executing tool {tool_name}: {type(e).__name__}: {e}"
                if Laminar is not None:
                    Laminar.set_span_output({"error": error_msg})
                return ToolMessage(
                    tool_call_id=tool_call.id,
                    tool_name=tool_name,
                    content=error_msg,
                    is_error=True,
                )

        # Re-raise TaskComplete after span has closed cleanly
        if task_complete_exception is not None:
            raise task_complete_exception

        # This should be unreachable - all code paths either return or raise
        raise RuntimeError("Unexpected code path in _execute_tool_call")

    async def _invoke_llm(self) -> ChatInvokeCompletion:
        """Invoke the LLM with current messages and tools.

        Includes retry logic with exponential backoff for LLM errors
        """
        last_error: Exception | None = None

        for attempt in range(self.llm_max_retries):
            try:
                response = await self.llm.ainvoke(
                    messages=self._messages,
                    tools=self.tool_definitions if self.tools else None,
                    tool_choice=self.tool_choice if self.tools else None,
                )

                # Track token usage
                if response.usage:
                    self._token_cost.add_usage(self.llm.model, response.usage)

                return response

            except ModelRateLimitError as e:
                # Rate limit errors are always retryable
                last_error = e
                if attempt < self.llm_max_retries - 1:
                    delay = min(
                        self.llm_retry_base_delay * (2**attempt),
                        self.llm_retry_max_delay,
                    )
                    jitter = random.uniform(
                        0, delay * 0.1
                    )  # 10% jitter (matches browser-use)
                    total_delay = delay + jitter
                    logger.warning(
                        f"⚠️ Got rate limit error, retrying in {total_delay:.1f}s... "
                        f"(attempt {attempt + 1}/{self.llm_max_retries})"
                    )
                    await asyncio.sleep(total_delay)
                    continue
                raise

            except ModelProviderError as e:
                last_error = e
                # Check if status code is retryable
                is_retryable = (
                    hasattr(e, "status_code")
                    and e.status_code in self.llm_retryable_status_codes
                )
                if is_retryable and attempt < self.llm_max_retries - 1:
                    delay = min(
                        self.llm_retry_base_delay * (2**attempt),
                        self.llm_retry_max_delay,
                    )
                    jitter = random.uniform(
                        0, delay * 0.1
                    )  # 10% jitter (matches browser-use)
                    total_delay = delay + jitter
                    logger.warning(
                        f"⚠️ Got {e.status_code} error, retrying in {total_delay:.1f}s... "
                        f"(attempt {attempt + 1}/{self.llm_max_retries})"
                    )
                    await asyncio.sleep(total_delay)
                    continue
                # Non-retryable or exhausted retries
                raise

            except Exception as e:
                # Handle timeout and connection errors (retryable)
                last_error = e
                error_message = str(e).lower()
                is_timeout = "timeout" in error_message or "cancelled" in error_message
                is_connection_error = (
                    "connection" in error_message or "connect" in error_message
                )

                if (
                    is_timeout or is_connection_error
                ) and attempt < self.llm_max_retries - 1:
                    delay = min(
                        self.llm_retry_base_delay * (2**attempt),
                        self.llm_retry_max_delay,
                    )
                    jitter = random.uniform(0, delay * 0.1)
                    total_delay = delay + jitter
                    error_type = "timeout" if is_timeout else "connection error"
                    logger.warning(
                        f"⚠️ Got {error_type}, retrying in {total_delay:.1f}s... "
                        f"(attempt {attempt + 1}/{self.llm_max_retries})"
                    )
                    await asyncio.sleep(total_delay)
                    continue
                # Non-retryable error
                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError("Retry loop completed without return or exception")

    async def _generate_max_iterations_summary(self) -> str:
        """Generate a summary of what was accomplished when max iterations is reached.

        Uses the LLM to summarize the conversation history and actions taken.
        """
        # Build a summary prompt
        summary_prompt = """The task has reached the maximum number of steps allowed.
Please provide a concise summary of:
1. What was accomplished so far
2. What actions were taken
3. What remains incomplete (if anything)
4. Any partial results or findings

Keep the summary brief but informative."""

        # Add the summary request as a user message temporarily
        self._messages.append(UserMessage(content=summary_prompt))

        try:
            # Invoke LLM without tools to get a summary response
            response = await self.llm.ainvoke(
                messages=self._messages,
                tools=None,
                tool_choice=None,
            )
            summary = response.content or "Unable to generate summary."
        except Exception as e:
            logger.warning(f"Failed to generate max iterations summary: {e}")
            summary = f"Task stopped after {self.max_iterations} iterations. Unable to generate summary due to error."
        finally:
            # Remove the temporary summary prompt
            self._messages.pop()

        return f"[Max iterations reached]\n\n{summary}"

    async def _get_incomplete_todos_prompt(self) -> str | None:
        """Hook for subclasses to check for incomplete todos before finishing.

        This method is called when the LLM is about to stop (no more tool calls in CLI mode,
        or done tool called in autonomous mode).

        The prompt should ask the LLM to:
        1. Continue working on incomplete tasks
        2. Mark completed tasks as done
        3. Revise the todo list if tasks are no longer relevant
        """
        return None

    async def _check_and_compact(self, response: ChatInvokeCompletion) -> bool:
        """Check token usage and compact if threshold exceeded.

        The threshold is calculated dynamically based on the model's context window.

        Args:
                response: The latest LLM response with usage information.

        Returns:
                True if compaction was performed, False otherwise.
        """
        if self._compaction_service is None:
            return False

        # Update token usage tracking
        self._compaction_service.update_usage(response.usage)

        # Perform compaction check (threshold is calculated based on model)
        new_messages, result = await self._compaction_service.check_and_compact(
            self._messages,
            self.llm,
        )

        if result.compacted:
            # Compaction replaces the whole history with a single summary
            # message; keep the SystemMessage so tool rules, workspace paths,
            # skills and MCP context survive across compaction.
            system_messages = [
                m for m in self._messages if isinstance(m, SystemMessage)
            ]
            if not system_messages and self.system_prompt:
                system_messages = [
                    SystemMessage(content=self.system_prompt, cache=True)
                ]
            self._messages = [*system_messages, *new_messages]
            return True

        return False

    @observe(name="agent_query")
    async def query(self, message: str) -> str:
        """
        Send a message to the agent and get a response.

        Can be called multiple times for follow-up questions - message history
        is preserved between calls. System prompt is automatically added on
        first call.

        When compaction is enabled, the agent will automatically compress the
        conversation history when token usage exceeds the configured threshold.
        After compaction, the conversation continues from the summary.

        Args:
            message: The user message.

        Returns:
            The agent's response text.
        """
        # Add system prompt on first message
        if not self._messages and self.system_prompt:
            # Cache the static system prompt when provider supports it (Anthropic).
            self._messages.append(SystemMessage(content=self.system_prompt, cache=True))

        # Add the user message
        self._messages.append(UserMessage(content=message))

        iterations = 0
        tool_calls_made = 0
        incomplete_todos_prompted = (
            False  # Track if we've already prompted about incomplete todos
        )

        while iterations < self.max_iterations:
            iterations += 1

            # Destroy ephemeral messages from previous iteration before LLM sees them again
            # 清理一些历史冗余的工具输出结果，总体思想是对每种工具只保留最近N条结果
            self._destroy_ephemeral_messages()

            # Invoke the LLM
            response = await self._invoke_llm()

            # Add assistant message to history
            assistant_msg = AssistantMessage(
                content=response.content,
                tool_calls=response.tool_calls if response.tool_calls else None,
            )
            self._messages.append(assistant_msg)

            # If no tool calls, check if should finish
            if not response.has_tool_calls:
                if not self.require_done_tool:
                    # 这种模型下，只要没有调用工具，就视为结束
                    # CLI mode: LLM stopped calling tools, check for incomplete todos before finishing
                    if not incomplete_todos_prompted:
                        # 检查未完成todo，防止llm忘了以前说过的todo（自动纠正）
                        # 留了一个未完成的hook，可以根据自己的plan格式自己实现
                        incomplete_prompt = await self._get_incomplete_todos_prompt()
                        if incomplete_prompt:
                            # 如果有没做完的，修改标识符，更新messages，继续循环
                            # 是一个最低程度的自我纠正，只会重复一次
                            incomplete_todos_prompted = True
                            self._messages.append(
                                UserMessage(content=incomplete_prompt)
                            )
                            continue  # Give the LLM a chance to handle incomplete todos

                    # All done - return the response
                    # todo: 看看代码，大概就是做一下压缩
                    await self._check_and_compact(response)
                    # 返回最终文本
                    return response.content or ""
                # Autonomous mode: require done tool, continue loop
                # LLM必须显式调用一个done tool，否则即使没有tool call，也不会退出
                continue

            # 如果有tool calls，执行工具
            # Independent calls run concurrently, while results are appended in call order.
            tool_calls = response.tool_calls
            can_parallelize = len(tool_calls) > 1 and not any(
                tc.function.name in ("done", "done_autonomous") for tc in tool_calls
            )
            if can_parallelize:
                outcomes = await asyncio.gather(
                    *(self._execute_tool_call(tc) for tc in tool_calls),
                    return_exceptions=True,
                )
            else:
                outcomes = []
                for tool_call in tool_calls:
                    try:
                        outcomes.append(await self._execute_tool_call(tool_call))
                    except Exception as exc:
                        outcomes.append(exc)

            for tool_call, tool_result in zip(tool_calls, outcomes):
                tool_calls_made += 1
                if isinstance(tool_result, TaskComplete):
                    # 工具可以通过抛异常来结束agent
                    self._messages.append(
                        ToolMessage(
                            tool_call_id=tool_call.id,
                            tool_name=tool_call.function.name,
                            content=f"Task completed: {tool_result.message}",
                            is_error=False,
                        )
                    )
                    return tool_result.message
                if isinstance(tool_result, BaseException):
                    self._messages.append(
                        ToolMessage(
                            tool_call_id=tool_call.id,
                            tool_name=tool_call.function.name,
                            content=f"Error executing tool: {tool_result}",
                            is_error=True,
                        )
                    )
                    continue
                self._messages.append(tool_result)

            # Check for compaction after tool execution
            await self._check_and_compact(response)

        # Max iterations reached - generate summary of what was accomplished
        return await self._generate_max_iterations_summary()

    @observe(name="agent_query_stream")
    async def query_stream(
        self, message: str | list[ContentPartTextParam | ContentPartImageParam]
    ) -> AsyncIterator[AgentEvent]:
        """
        Send a message to the agent and stream events as they occur.

        Yields events for each step of the agent's execution, providing
        visibility into tool calls and intermediate results.

        Args:
            message: The user message. Can be a string or a list of content parts
                for multi-modal input (text + images).

        Yields:
            AgentEvent instances for each step:
            - TextEvent: When the assistant produces text
            - ThinkingEvent: When the model produces thinking content
            - ToolCallEvent: When a tool is being called
            - ToolResultEvent: When a tool returns a result
            - FinalResponseEvent: The final response (always last)

        Example:
            async for event in agent.query_stream("Schedule a meeting"):
                match event:
                    case ToolCallEvent(tool=name, args=args):
                        print(f"Calling {name}")
                    case ToolResultEvent(tool=name, result=result):
                        print(f"{name} returned: {result[:50]}")
                    case FinalResponseEvent(content=text):
                        print(f"Done: {text}")
        """
        # Add system prompt on first message
        if not self._messages and self.system_prompt:
            # Cache the static system prompt when provider supports it (Anthropic).
            self._messages.append(SystemMessage(content=self.system_prompt, cache=True))

        # Add the user message (supports both string and multi-modal content)
        self._messages.append(UserMessage(content=message))

        iterations = 0
        incomplete_todos_prompted = (
            False  # Track if already prompted about incomplete todos
        )

        while iterations < self.max_iterations:
            iterations += 1

            # Destroy ephemeral messages from previous iteration before LLM sees them again
            # _destroy_ephemeral_messages暂时留了一个入口hook，可以根据自己的plan工具自己实现
            self._destroy_ephemeral_messages()

            # Invoke the LLM
            response = await self._invoke_llm()

            # Check for thinking content and yield it
            if response.thinking:
                yield ThinkingEvent(content=response.thinking)

            # Add assistant message to history
            assistant_msg = AssistantMessage(
                content=response.content,
                tool_calls=response.tool_calls if response.tool_calls else None,
            )
            self._messages.append(assistant_msg)

            # If no tool calls, check if should finish
            if not response.has_tool_calls:
                if not self.require_done_tool:
                    # CLI mode: LLM stopped calling tools, check for incomplete todos before finishing
                    if not incomplete_todos_prompted:
                        incomplete_prompt = await self._get_incomplete_todos_prompt()
                        if incomplete_prompt:
                            incomplete_todos_prompted = True
                            self._messages.append(
                                UserMessage(content=incomplete_prompt)
                            )
                            yield HiddenUserMessageEvent(content=incomplete_prompt)
                            continue  # Give the LLM a chance to handle incomplete todos

                    # All done - return the response
                    await self._check_and_compact(response)
                    if response.content:
                        yield TextEvent(content=response.content)
                    yield FinalResponseEvent(content=response.content or "")
                    return
                # Autonomous mode: require done tool, yield text and continue loop
                if response.content:
                    yield TextEvent(content=response.content)
                continue

            # Yield text content if present alongside tool calls
            if response.content:
                yield TextEvent(content=response.content)

            # Execute all tool calls, yielding events for each.
            # Independent calls run concurrently; emitted events stay in call order.
            tool_calls = response.tool_calls
            can_parallelize = len(tool_calls) > 1 and not any(
                tc.function.name in ("done", "done_autonomous") for tc in tool_calls
            )
            for step_number, tool_call in enumerate(tool_calls, 1):
                tool_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    args = {"_raw": tool_call.function.arguments}

                yield StepStartEvent(
                    step_id=tool_call.id,
                    title=tool_name,
                    step_number=step_number,
                )
                yield ToolCallEvent(
                    tool=tool_name,
                    args=args,
                    tool_call_id=tool_call.id,
                    display_name=tool_name,
                )

            async def _timed_call(tc):
                started_at = time.time()
                try:
                    result = await self._execute_tool_call(tc)
                except Exception as exc:
                    result = exc
                return tc, result, (time.time() - started_at) * 1000

            if can_parallelize:
                outcomes = await asyncio.gather(*(_timed_call(tc) for tc in tool_calls))
            else:
                outcomes = []
                for tool_call in tool_calls:
                    outcome = await _timed_call(tool_call)
                    outcomes.append(outcome)
                    if isinstance(outcome[1], TaskComplete):
                        break

            for tool_call, tool_result, step_duration_ms in outcomes:
                tool_name = tool_call.function.name
                if isinstance(tool_result, TaskComplete):
                    # done_autonomous already validates todos before raising TaskComplete,
                    # so can complete immediately
                    self._messages.append(
                        ToolMessage(
                            tool_call_id=tool_call.id,
                            tool_name=tool_name,
                            content=f"Task completed: {tool_result.message}",
                            is_error=False,
                        )
                    )
                    yield ToolResultEvent(
                        tool=tool_name,
                        result=f"Task completed: {tool_result.message}",
                        tool_call_id=tool_call.id,
                        is_error=False,
                    )
                    yield FinalResponseEvent(content=tool_result.message)
                    return

                if isinstance(tool_result, BaseException):
                    logger.exception(
                        "Tool '%s' raised an exception",
                        tool_name,
                        exc_info=tool_result,
                    )
                    result_text = (
                        f"Error executing tool {tool_name}: "
                        f"{type(tool_result).__name__}: {tool_result}"
                    )
                    is_error = True
                    screenshot_base64 = None
                else:
                    self._messages.append(tool_result)
                    screenshot_base64 = None
                    result_text = tool_result.text
                    is_error = tool_result.is_error

                yield ToolResultEvent(
                    tool=tool_name,
                    result=result_text,
                    tool_call_id=tool_call.id,
                    is_error=is_error,
                    screenshot_base64=screenshot_base64,
                )
                yield StepCompleteEvent(
                    step_id=tool_call.id,
                    status="error" if is_error else "completed",
                    duration_ms=step_duration_ms,
                )

            # Check for compaction after tool execution
            await self._check_and_compact(response)

        # Max iterations reached - generate summary of what was accomplished
        summary = await self._generate_max_iterations_summary()
        yield FinalResponseEvent(content=summary)
