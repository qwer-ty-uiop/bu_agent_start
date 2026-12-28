"""CLI Application for Claude Code.

Contains the main ClaudeCodeCLI class and loading indicator.
Pure UI logic - receives pre-configured Agent and context.
"""

import sys
import threading
import time
from pathlib import Path

from bu_agent_sdk import Agent
from bu_agent_sdk.agent import (
    FinalResponseEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from bu_agent_sdk.llm.messages import SystemMessage
from bu_agent_sdk.sessions import SessionRecord, SessionStore
from bu_agent_sdk.skills import SkillCatalog, load_skill
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from tools import SandboxContext
from tools.todos import STATUS_MARKS, export_todos, import_todos


# =============================================================================
# Loading Indicator
# =============================================================================


class _LoadingIndicator:
    """A simple loading indicator using direct stdout with ANSI codes."""

    def __init__(self, message: str = "Thinking"):
        self.message = message
        self._stop_event = threading.Event()
        self._thread = None
        self._frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def _show_frame(self, frame: int):
        """Show a single frame."""
        sys.stdout.write(f"\r\033[36m{self._frames[frame]}\033[0m {self.message}...")
        sys.stdout.flush()

    def _clear(self):
        """Clear the loading line."""
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()

    def start(self):
        """Start the loading animation in a separate thread."""
        self._stop_event.clear()
        self._show_frame(0)

        def _run():
            frame = 1
            while not self._stop_event.is_set():
                self._show_frame(frame % len(self._frames))
                frame += 1
                time.sleep(0.08)
            self._clear()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the loading animation."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._clear()
        self._clear()
        sys.stdout.write("\n")
        sys.stdout.flush()


# =============================================================================
# CLI Application
# =============================================================================


class ClaudeCodeCLI:
    """Interactive CLI for Claude Code assistant.

    Pure UI class - displays agent events and handles user input.
    """

    # Color scheme
    COLOR_TOOL_CALL = "bright_blue"
    COLOR_TOOL_RESULT = "green"
    COLOR_ERROR = "red"
    COLOR_THINKING = "dim cyan"
    COLOR_FINAL = "bold green"

    def __init__(
        self,
        agent: Agent,
        context: SandboxContext,
        catalog: SkillCatalog | None = None,
        mcp_summary: str | None = None,
        store: SessionStore | None = None,
        session: SessionRecord | None = None,
    ):
        """Initialize CLI with pre-configured agent and context.

        Args:
            agent: Configured Agent instance
            context: SandboxContext for the session
            catalog: Discovered skills catalog for explicit /skill-name selection
            mcp_summary: Optional summary of connected MCP servers for the welcome panel
            store: Optional session store for saving/restoring conversations
            session: The currently active session record
        """
        self._console = Console()
        self._agent = agent
        self._ctx = context
        self._catalog = catalog or SkillCatalog()
        self._mcp_summary = mcp_summary
        self._store = store
        self._session = session
        self._step_number = 0
        self._loading: _LoadingIndicator | None = None

    def _start_loading(self, message: str = "Thinking") -> _LoadingIndicator:
        """Start a loading animation."""
        loading = _LoadingIndicator(message)
        loading.start()
        time.sleep(0.02)
        return loading

    def _stop_loading(self, loading: _LoadingIndicator | None):
        """Stop the loading animation."""
        if loading:
            loading.stop()

    def _print_welcome(self):
        """Print welcome message."""
        self._console.print(
            Panel(
                f"[bold cyan]Claude Code CLI[/bold cyan]\n\n"
                f"Type your message and press Enter to send.\n"
                f"Press Ctrl+D or type 'exit' to quit.\n"
                f"Type 'help' for available commands.\n",
                title="[bold blue]Welcome[/bold blue]",
                border_style="bright_blue",
            )
        )

        # Show sandbox info
        self._console.print()
        self._console.print(f"[dim]Working directory:[/] {self._ctx.working_dir}")
        self._console.print(f"[dim]Model:[/] {self._agent.llm.model}")
        tool_names = ", ".join(tool.name for tool in self._agent.tools)
        self._console.print(f"[dim]Tools:[/] {tool_names}")
        skills = ", ".join(self._catalog.names()) or "(none)"
        self._console.print(f"[dim]Skills:[/] {skills}")
        self._console.print(f"[dim]MCP:[/] {self._mcp_summary or '(none)'}")
        if self._session is not None:
            self._console.print(
                f"[dim]Session:[/] {self._session.id} ({self._session.name})"
            )
        self._console.print()

    def _print_help(self):
        """Print help information."""
        help_text = """
[bold cyan]Available Commands:[/bold cyan]

  [blue]help[/blue]          - Show this help message
  [blue]exit[/blue]          - Exit the CLI
  [blue]pwd[/blue]           - Print current working directory
  [blue]ls [path][/blue]     - List files in directory (AI can do this too)
  [blue]/<skill-name> [req][/blue]  - Use a skill directly (e.g. /project-analysis 整理项目)
  [blue]/sessions[/blue]     - List saved sessions
  [blue]/new [name][/blue]   - Start a new session
  [blue]/open <id>[/blue]    - Restore a saved session
  [blue]/rename <name>[/blue]- Rename the current session
  [blue]/delete <id>[/blue]  - Delete a saved session
  [blue]/usage[/blue]        - Show token usage for this session
  [blue]/todos[/blue]        - Show todo progress

[bold cyan]Available Tools (for AI):[/bold cyan]

  [blue]bash <cmd>[/blue]    - Run shell commands
  [blue]read <file>[/blue]   - Read file contents
  [blue]write <file>[/blue]  - Write content to file
  [blue]edit <file>[/blue]   - Edit file (replace text)
  [blue]glob <pattern>[/blue]- Find files by pattern
  [blue]grep <pattern>[/blue] - Search file contents
  [blue]todos[/blue]         - Manage todo list
  [blue]mcp__<server>__<tool>[/blue] - Tools provided by connected MCP servers

[bold cyan]Tips:[/bold cyan]

  - Just type your request naturally, e.g., "List all Python files"
  - The AI will use tools automatically to help you
  - Press Ctrl+C during a run to interrupt the current task (progress is kept)
  - Token usage and todo progress are shown after each turn
"""
        self._console.print(Panel(help_text, border_style="dim"))

    def _activate_session(self, record: SessionRecord) -> None:
        """Load a session's history and todos into the current agent/context."""
        self._session = record
        self._ctx.conversation_id = record.id
        history = list(record.messages)
        if self._agent.system_prompt:
            history = [SystemMessage(content=self._agent.system_prompt), *history]
        self._agent.load_history(history)
        import_todos(self._ctx, record.todos)

    def _persist_current(self, new_messages: list) -> None:
        """Append this turn's messages and current todos to the active session."""
        if self._store is None or self._session is None:
            return
        updated = self._store.append(
            self._session.id,
            new_messages,
            todos=export_todos(self._ctx),
        )
        if updated is not None:
            self._session = updated
        for warning in self._store.warnings:
            self._console.print(f"[yellow][sessions] {warning}[/yellow]")
        self._store.warnings.clear()

    def _token_totals(self, entries: list) -> tuple[int, int, int]:
        """Sum (prompt, completion, total) tokens from usage history entries."""
        prompt = sum(e.usage.prompt_tokens for e in entries)
        completion = sum(e.usage.completion_tokens for e in entries)
        return prompt, completion, prompt + completion

    def _print_usage(self, since: int = 0) -> None:
        """Display token usage for this turn and cumulatively."""
        history = self._agent.token_cost.usage_history
        if not history:
            return
        p, c, t = self._token_totals(history[since:])
        cp, cc, ct = self._token_totals(history)
        self._console.print(
            f"[dim]Tokens: +{t} (in {p} / out {c}) | "
            f"session total {ct} (in {cp} / out {cc})[/]"
        )

    def _print_todos(self) -> None:
        """Display the current todo list with progress summary."""
        todos = export_todos(self._ctx)
        if not todos:
            self._console.print("[dim]Todos: (empty)[/]")
            return
        done = sum(1 for t in todos if t.get("status") == "completed")
        lines = [f"[dim]Todos: {done}/{len(todos)} completed[/]"]
        for i, item in enumerate(todos, 1):
            mark = STATUS_MARKS.get(item.get("status"), "[?]")
            lines.append(f"  {i}. {mark} {escape(str(item.get('content', '')))}")
        self._console.print("\n".join(lines))

    def _list_sessions(self) -> None:
        assert self._store is not None
        sessions = self._store.list_sessions()
        for warning in self._store.warnings:
            self._console.print(f"[yellow][sessions] {warning}[/yellow]")
        self._store.warnings.clear()
        if not sessions:
            self._console.print("No saved sessions.")
            return
        current = self._session.id if self._session else None
        lines = []
        for s in sessions:
            mark = " *" if s["id"] == current else "  "
            lines.append(
                f"{mark}[blue]{s['id']}[/]  {s['name']}  "
                f"[dim]({s['message_count']} msgs, {s['updated_at']})[/]"
            )
        for line in lines:
            self._console.print(line)
        self._console.print("[dim]* = current session[/]")

    async def _run_agent(self, user_input: str):
        """Run the agent with user input and display events."""
        self._step_number = 0
        self._console.print()
        start = len(self._agent.messages)
        usage_start = len(self._agent.token_cost.usage_history)
        interrupted = False

        # Start loading animation
        self._loading = self._start_loading("Thinking")
        stream = self._agent.query_stream(user_input)

        try:
            async for event in stream:
                if isinstance(event, ToolCallEvent):
                    self._stop_loading(self._loading)
                    self._loading = None

                    self._step_number += 1
                    args_str = str(event.args)[:100]
                    if len(str(event.args)) > 100:
                        args_str += "..."
                    self._console.print()
                    self._console.print(
                        f"[{self.COLOR_TOOL_CALL}]Step {self._step_number}:[/] "
                        f"[bold]{event.tool}[/]"
                    )
                    self._console.print(f"  [dim]Args: {args_str}[/]")

                    # Start "Executing" loading while tool runs
                    self._loading = self._start_loading("Executing")

                elif isinstance(event, ToolResultEvent):
                    self._stop_loading(self._loading)
                    self._loading = None

                    result = str(event.result)
                    if event.is_error:
                        self._console.print(f"  [{self.COLOR_ERROR}]Error: {result[:200]}[/]")
                    else:
                        if len(result) > 300:
                            self._console.print(
                                f"  [{self.COLOR_TOOL_RESULT}]Result: {result[:300]}...[/]"
                            )
                        else:
                            self._console.print(f"  [{self.COLOR_TOOL_RESULT}]Result: {result}[/]")

                    # Restart "Thinking" loading for next LLM call
                    self._loading = self._start_loading("Thinking")

                elif isinstance(event, ThinkingEvent):
                    self._stop_loading(self._loading)
                    self._loading = None
                    self._console.print(f"[{self.COLOR_THINKING}]Thinking: {event.content}[/]")

                elif isinstance(event, TextEvent):
                    self._stop_loading(self._loading)
                    self._loading = None
                    self._console.print(event.content, end="")

                elif isinstance(event, FinalResponseEvent):
                    self._stop_loading(self._loading)
                    self._loading = None
                    self._console.print()
                    self._console.print()

        except KeyboardInterrupt:
            interrupted = True
            await stream.aclose()
            self._console.print("\n[yellow]Interrupted. Partial progress kept.[/yellow]")
        except Exception as e:
            self._stop_loading(self._loading)
            self._loading = None
            await stream.aclose()
            self._console.print(f"[{self.COLOR_ERROR}]Error: {e}[/]")

        # Ensure loading is stopped
        self._stop_loading(self._loading)
        self._loading = None
        self._console.print()

        # Persist the messages produced this turn so the session can be resumed.
        self._persist_current(self._agent.messages[start:])
        self._print_usage(usage_start)
        self._print_todos()
        if interrupted:
            self._console.print("[dim]Press Ctrl+D or type 'exit' to quit.[/dim]")

    async def run(self):
        """Run the interactive CLI."""
        from prompt_toolkit import PromptSession

        # Print welcome
        self._print_welcome()

        # Create key bindings
        kb = KeyBindings()

        @kb.add("c-d")
        def _exit(event):  # noqa: D401
            event.app.exit(exception=EOFError)

        # Mark as intentionally used
        _ = _exit

        # Create prompt session
        session = PromptSession(
            message=lambda: HTML("<ansiblue>>> </ansiblue>"),
            key_bindings=kb,
        )

        while True:
            try:
                user_input = await session.prompt_async()
            except EOFError:
                self._console.print("\n[yellow]Goodbye![/yellow]")
                break
            except KeyboardInterrupt:
                continue

            user_input = user_input.strip()
            if not user_input:
                continue

            # Handle built-in commands
            if user_input.lower() in ["exit", "quit"]:
                self._console.print("[yellow]Goodbye![/yellow]")
                break

            if user_input.lower() == "help":
                self._print_help()
                continue

            if user_input.lower() == "pwd":
                self._console.print(f"Current directory: {self._ctx.working_dir}")
                continue

            if user_input.startswith("/"):
                parts = user_input[1:].split(None, 1)
                command = parts[0].lower()
                argument = parts[1].strip() if len(parts) > 1 else ""

                if command == "usage":
                    self._print_usage()
                    continue

                if command == "todos":
                    self._print_todos()
                    continue

                if command in ("sessions", "new", "open", "rename", "delete"):
                    if self._store is None:
                        self._console.print(
                            f"[{self.COLOR_ERROR}]Session storage is unavailable.[/]"
                        )
                        continue
                    if command == "sessions":
                        self._list_sessions()
                    elif command == "new":
                        self._persist_current([])
                        record = self._store.create(argument or None)
                        self._activate_session(record)
                        self._console.print(
                            f"Started new session [blue]{record.id}[/] ({record.name})."
                        )
                    elif command == "open":
                        if not argument:
                            self._console.print("Usage: /open <id>")
                            continue
                        self._persist_current([])
                        record = self._store.load(argument)
                        if record is None:
                            self._console.print(
                                f"[{self.COLOR_ERROR}]Session '{argument}' not found.[/]"
                            )
                            for warning in self._store.warnings:
                                self._console.print(f"[yellow][sessions] {warning}[/yellow]")
                            self._store.warnings.clear()
                            continue
                        self._activate_session(record)
                        self._console.print(
                            f"Restored session [blue]{record.id}[/] ({record.name}, "
                            f"{len(record.messages)} msgs)."
                        )
                    elif command == "rename":
                        if self._session is None:
                            continue
                        if not argument:
                            self._console.print("Usage: /rename <name>")
                            continue
                        updated = self._store.rename(self._session.id, argument[:80])
                        if updated is not None:
                            self._session = updated
                            self._console.print(f"Renamed to '{self._session.name}'.")
                        else:
                            self._console.print(
                                f"[{self.COLOR_ERROR}]Cannot rename the current session.[/]"
                            )
                    elif command == "delete":
                        if not argument:
                            self._console.print("Usage: /delete <id>")
                            continue
                        if self._session and argument == self._session.id:
                            self._console.print(
                                "Cannot delete the active session; switch with /new or /open first."
                            )
                            continue
                        if self._store.delete(argument):
                            self._console.print(f"Deleted session [blue]{argument}[/].")
                        else:
                            self._console.print(
                                f"[{self.COLOR_ERROR}]Session '{argument}' not found.[/]"
                            )
                        for warning in self._store.warnings:
                            self._console.print(f"[yellow][sessions] {warning}[/yellow]")
                        self._store.warnings.clear()
                    continue

                skill_name = command
                request = argument
                body = load_skill(self._catalog, skill_name)
                if body.startswith("Unknown skill "):
                    self._console.print(f"[{self.COLOR_ERROR}]{body}[/]")
                    continue
                message = (
                    f"Use the '{skill_name}' skill to fulfill the request.\n\n"
                    f"{body}\n\n"
                    f"User request: {request or 'Follow the skill instructions.'}"
                )
                await self._run_agent(message)
                continue

            # Run agent
            await self._run_agent(user_input)
