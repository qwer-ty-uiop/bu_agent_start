"""CLI Application for BU Agent CLI.

Contains the main BuAgentCLI class.
Pure UI logic - receives pre-configured Agent and context.
"""

import asyncio
import json
import sys
from contextlib import suppress

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text as RichText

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
from cli.tui import TranscriptUI, TranscriptView, spinner_frame
from tools import SandboxContext
from tools.todos import STATUS_MARKS, export_todos, import_todos


def _strip_markup(text: str) -> str:
    """Convert Rich markup to plain text for the prompt_toolkit transcript."""
    try:
        return RichText.from_markup(text).plain
    except Exception:
        return text


def _format_args(args: dict) -> str:
    try:
        text = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(args)
    if len(text) > 4000:
        return text[:4000] + "... (truncated)"
    return text

# =============================================================================
# CLI Application
# =============================================================================


class BuAgentCLI:
    """Interactive CLI for the BU Agent assistant.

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
        self._transcript = TranscriptView()
        self._tui: TranscriptUI | None = None
        self._task: asyncio.Task | None = None
        self._running = False
        self._status_message = ""
        self._should_exit = False
        self._plain_printed = 0

    def _emit_rich(self, text: str, *, error: bool = False) -> None:
        """Print a Rich-markup line, or append a transcript block in TUI mode."""
        if self._tui is not None:
            self._transcript.add_system(_strip_markup(text), error=error)
            self._tui.invalidate()
        else:
            self._console.print(text)

    def _set_status(self, message: str) -> None:
        self._status_message = message
        if self._tui is not None:
            self._tui.invalidate()

    def _status_text(self) -> str:
        if not self._status_message:
            return ""
        return f"{spinner_frame()} {self._status_message}..."

    def _print_welcome(self):
        """Print welcome message."""
        tool_names = ", ".join(tool.name for tool in self._agent.tools)
        skills = ", ".join(self._catalog.names()) or "(none)"
        if self._tui is not None:
            self._transcript.add_panel(
                "Welcome",
                "BU Agent CLI\n\n"
                "Type your message and press Enter to send.\n"
                "Press Ctrl+D or type 'exit' to quit.\n"
                "Type 'help' for available commands.",
            )
            lines = [
                f"Working directory: {self._ctx.working_dir}",
                f"Model: {self._agent.llm.model}",
                f"Tools: {tool_names}",
                f"Skills: {skills}",
                f"MCP: {self._mcp_summary or '(none)'}",
            ]
            if self._session is not None:
                lines.append(
                    f"Session: {self._session.id} ({self._session.name})"
                )
            self._transcript.add_system("\n".join(lines))
            return

        self._console.print(
            Panel(
                "[bold cyan]BU Agent CLI[/bold cyan]\n\n"
                "Type your message and press Enter to send.\n"
                "Press Ctrl+D or type 'exit' to quit.\n"
                "Type 'help' for available commands.\n",
                title="[bold blue]Welcome[/bold blue]",
                border_style="bright_blue",
            )
        )

        # Show sandbox info
        self._console.print()
        self._console.print(f"[dim]Working directory:[/] {self._ctx.working_dir}")
        self._console.print(f"[dim]Model:[/] {self._agent.llm.model}")
        self._console.print(f"[dim]Tools:[/] {tool_names}")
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
  [blue]subagent <task>[/blue]- Delegate a focused task to an isolated child agent
  [blue]mcp__<server>__<tool>[/blue] - Tools provided by connected MCP servers

[bold cyan]Tips:[/bold cyan]

  - Just type your request naturally, e.g., "List all Python files"
  - The AI will use tools automatically to help you
  - Tool calls and model thinking are collapsed by default
  - Use Up/Down to move the cursor between blocks, fold targets and the input box
  - With a block selected, press Enter (or click) to expand/collapse it;
    expanding a tool call shows its arguments while the result stays collapsed
    until you expand the result too (Enter/click again)
  - With the input box selected, type a message and press Enter to send
  - Scroll long output with the mouse wheel or PageUp/PageDown
    (Home/End jump to top/bottom when the input line is empty)
  - Press Ctrl+C during a run to interrupt the current task (progress is kept)
  - Token usage and todo progress are shown after each turn
"""
        if self._tui is not None:
            help_plain = """Available Commands:

  help          - Show this help message
  exit          - Exit the CLI
  pwd           - Print current working directory
  ls [path]     - List files in directory (AI can do this too)
  /<skill-name> [req]  - Use a skill directly (e.g. /project-analysis 整理项目)
  /sessions     - List saved sessions
  /new [name]   - Start a new session
  /open <id>    - Restore a saved session
  /rename <name>- Rename the current session
  /delete <id>  - Delete a saved session
  /usage        - Show token usage for this session
  /todos        - Show todo progress

Available Tools (for AI):

  bash <cmd>    - Run shell commands
  read <file>   - Read file contents
  write <file>  - Write content to file
  edit <file>   - Edit file (replace text)
  glob <pattern>- Find files by pattern
  grep <pattern> - Search file contents
  todos         - Manage todo list
  subagent <task>- Delegate a focused task to an isolated child agent
  mcp__<server>__<tool> - Tools provided by connected MCP servers

Tips:

  - Just type your request naturally, e.g., "List all Python files"
  - The AI will use tools automatically to help you
  - Tool calls and model thinking are collapsed by default
  - Use Up/Down to move the cursor between blocks, fold targets and the input box
  - With a block selected, press Enter (or click) to expand/collapse it;
    expanding a tool call shows its arguments while the result stays collapsed
    until you expand the result too (Enter/click again)
  - With the input box selected, type a message and press Enter to send
  - Scroll long output with the mouse wheel or PageUp/PageDown
    (Home/End jump to top/bottom when the input line is empty)
  - Press Ctrl+C during a run to interrupt the current task (progress is kept)
  - Token usage and todo progress are shown after each turn"""
            self._transcript.add_system(help_plain)
            self._tui.invalidate()
            return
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
            self._emit_rich(f"[yellow][sessions] {warning}[/yellow]")
        self._store.warnings.clear()

    def _token_totals(self, entries: list) -> tuple[int, int, int]:
        """Sum (prompt, completion, total) tokens from usage history entries."""
        prompt = sum(e.usage.prompt_tokens for e in entries)
        completion = sum(e.usage.completion_tokens for e in entries)
        return prompt, completion, prompt + completion

    def _print_usage(self, since: int | None = None) -> None:
        """Display token usage for this turn (if since given) and cumulatively."""
        history = self._agent.token_cost.usage_history
        if not history:
            return
        cp, cc, ct = self._token_totals(history)
        if since is None:
            self._emit_rich(
                f"[dim]Tokens: session total {ct} (in {cp} / out {cc})[/]"
            )
            return
        p, c, t = self._token_totals(history[since:])
        self._emit_rich(
            f"[dim]Tokens: +{t} (in {p} / out {c}) | "
            f"session total {ct} (in {cp} / out {cc})[/]"
        )

    def _print_todos(self) -> None:
        """Display the current todo list with progress summary."""
        todos = export_todos(self._ctx)
        if not todos:
            self._emit_rich("[dim]Todos: (empty)[/]")
            return
        done = sum(1 for t in todos if t.get("status") == "completed")
        lines = [f"[dim]Todos: {done}/{len(todos)} completed[/]"]
        for i, item in enumerate(todos, 1):
            mark = STATUS_MARKS.get(item.get("status"), "[?]")
            lines.append(f"  {i}. {mark} {escape(str(item.get('content', '')))}")
        self._emit_rich("\n".join(lines))

    def _list_sessions(self) -> None:
        assert self._store is not None
        sessions = self._store.list_sessions()
        if self._store.warnings:
            warnings = "\n".join(
                f"[sessions] {warning}" for warning in self._store.warnings
            )
            self._emit_rich(f"[yellow]{warnings}[/yellow]")
            self._store.warnings.clear()
        if not sessions:
            self._emit_rich("No saved sessions.")
            return
        current = self._session.id if self._session else None
        lines = []
        for s in sessions:
            mark = " *" if s["id"] == current else "  "
            lines.append(
                f"{mark}[blue]{s['id']}[/]  {escape(s['name'])}  "
                f"[dim]({s['message_count']} msgs, {s['updated_at']})[/]"
            )
        lines.append("[dim]* = current session[/]")
        self._emit_rich("\n".join(lines))

    def _flush_plain(self) -> None:
        """Emit new transcript blocks to the console in non-TUI mode."""
        new_blocks = self._transcript.blocks[self._plain_printed:]
        if not new_blocks:
            return
        self._plain_printed = len(self._transcript.blocks)
        view = TranscriptView(blocks=list(new_blocks))
        self._console.print(view.render_plain(), markup=False, highlight=False)

    async def _run_agent(self, user_input: str, *, display: str | None = None):
        """Run the agent with user input and display events."""
        self._step_number = 0
        start = len(self._agent.messages)
        usage_start = len(self._agent.token_cost.usage_history)
        interrupted = False

        self._transcript.add_user(display if display is not None else user_input)
        if self._tui is None:
            self._console.print()

        self._set_status("Thinking")
        stream = None
        try:
            stream = self._agent.query_stream(user_input)
            async for event in stream:
                if isinstance(event, ToolCallEvent):
                    self._step_number += 1
                    self._transcript.finalize_assistant()
                    self._transcript.add_tool_call(
                        event.tool_call_id,
                        self._step_number,
                        event.tool,
                        _format_args(event.args),
                    )
                    self._set_status("Executing")

                elif isinstance(event, ToolResultEvent):
                    self._transcript.set_tool_result(
                        event.tool_call_id,
                        str(event.result),
                        event.is_error,
                    )
                    self._set_status("Thinking")

                elif isinstance(event, ThinkingEvent):
                    self._transcript.finalize_assistant()
                    self._transcript.add_thinking(event.content)

                elif isinstance(event, TextEvent):
                    self._transcript.add_assistant(event.content)

                elif isinstance(event, FinalResponseEvent):
                    self._transcript.finalize_assistant()

        except asyncio.CancelledError:
            interrupted = True
            if stream is not None:
                with suppress(Exception):
                    await stream.aclose()
            self._transcript.finalize_assistant()
            self._transcript.add_system("Interrupted. Partial progress kept.")
        except KeyboardInterrupt:
            interrupted = True
            if stream is not None:
                with suppress(Exception):
                    await stream.aclose()
            self._transcript.finalize_assistant()
            self._transcript.add_system("Interrupted. Partial progress kept.")
        except Exception as e:
            if stream is not None:
                with suppress(Exception):
                    await stream.aclose()
            self._transcript.finalize_assistant()
            self._transcript.add_error(f"Error: {e}")
        finally:
            self._set_status("")

        if self._tui is None:
            self._flush_plain()

        # Persist the messages produced this turn so the session can be resumed.
        self._persist_current(self._agent.messages[start:])
        self._print_usage(usage_start)
        self._print_todos()
        if interrupted:
            self._emit_rich("[dim]Press Ctrl+D or type 'exit' to quit.[/dim]")
        if self._tui is not None:
            self._tui.invalidate()

    def _on_submit(self, text: str) -> bool:
        """Schedule handling of a submitted input line.

        Returns False when the input was rejected (agent still running) so the
        UI can keep the user's draft.
        """
        if self._task is not None and not self._task.done():
            self._transcript.add_system(
                "Agent is still running. Press Ctrl+C to interrupt first."
            )
            return False
        self._task = asyncio.create_task(self._handle_submit(text))
        return True

    async def _handle_submit(self, text: str) -> None:
        try:
            await self._handle_input(text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._transcript.add_error(f"Error: {e}")

    def _interrupt_task(self) -> None:
        """Interrupt the running agent task, if any."""
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def _request_exit(self) -> None:
        """Request the TUI to exit."""
        self._should_exit = True
        if self._tui is not None:
            self._tui.exit()

    async def _handle_input(self, user_input: str) -> None:
        """Dispatch a single user input line (commands or agent prompt)."""
        user_input = user_input.strip()
        if not user_input:
            return

        if user_input.lower() in ["exit", "quit"]:
            self._should_exit = True
            if self._tui is not None:
                self._tui.exit()
            else:
                self._console.print("[yellow]Goodbye![/yellow]")
            return

        if user_input.lower() == "help":
            self._print_help()
            return

        if user_input.lower() == "pwd":
            self._emit_rich(f"Current directory: {self._ctx.working_dir}")
            return

        if user_input.startswith("/"):
            parts = user_input[1:].split(None, 1)
            command = parts[0].lower()
            argument = parts[1].strip() if len(parts) > 1 else ""

            if command == "usage":
                self._print_usage()
                return

            if command == "todos":
                self._print_todos()
                return

            if command in ("sessions", "new", "open", "rename", "delete"):
                if self._store is None:
                    self._emit_rich(
                        f"[{self.COLOR_ERROR}]Session storage is unavailable.[/]",
                        error=True,
                    )
                    return
                if command == "sessions":
                    self._list_sessions()
                elif command == "new":
                    self._persist_current([])
                    record = self._store.create(argument or None)
                    self._activate_session(record)
                    self._emit_rich(
                        f"Started new session [blue]{record.id}[/] "
                        f"({escape(record.name)})."
                    )
                elif command == "open":
                    if not argument:
                        self._emit_rich("Usage: /open <id>")
                        return
                    self._persist_current([])
                    record = self._store.load(argument)
                    if record is None:
                        self._emit_rich(
                            f"[{self.COLOR_ERROR}]Session '{escape(argument)}' not found.[/]",
                            error=True,
                        )
                        for warning in self._store.warnings:
                            self._emit_rich(f"[yellow][sessions] {warning}[/yellow]")
                        self._store.warnings.clear()
                        return
                    self._activate_session(record)
                    self._emit_rich(
                        f"Restored session [blue]{record.id}[/] "
                        f"({escape(record.name)}, "
                        f"{len(record.messages)} msgs)."
                    )
                elif command == "rename":
                    if self._session is None:
                        return
                    if not argument:
                        self._emit_rich("Usage: /rename <name>")
                        return
                    updated = self._store.rename(self._session.id, argument[:80])
                    if updated is not None:
                        self._session = updated
                        self._emit_rich(
                            f"Renamed to '{escape(self._session.name)}'."
                        )
                    else:
                        self._emit_rich(
                            f"[{self.COLOR_ERROR}]Cannot rename the current session.[/]",
                            error=True,
                        )
                elif command == "delete":
                    if not argument:
                        self._emit_rich("Usage: /delete <id>")
                        return
                    if self._session and argument == self._session.id:
                        self._emit_rich(
                            "Cannot delete the active session; switch with /new or /open first."
                        )
                        return
                    if self._store.delete(argument):
                        self._emit_rich(
                            f"Deleted session [blue]{escape(argument)}[/]."
                        )
                    else:
                        self._emit_rich(
                            f"[{self.COLOR_ERROR}]Session '{escape(argument)}' not found.[/]",
                            error=True,
                        )
                    for warning in self._store.warnings:
                        self._emit_rich(f"[yellow][sessions] {warning}[/yellow]")
                    self._store.warnings.clear()
                return

            skill_name = command
            request = argument
            body = load_skill(self._catalog, skill_name)
            if body.startswith("Unknown skill "):
                self._emit_rich(f"[{self.COLOR_ERROR}]{body}[/]", error=True)
                return
            message = (
                f"Use the '{skill_name}' skill to fulfill the request.\n\n"
                f"{body}\n\n"
                f"User request: {request or 'Follow the skill instructions.'}"
            )
            await self._run_agent(
                message,
                display=f"/{skill_name} {request}".strip(),
            )
            return

        await self._run_agent(user_input)

    async def _run_plain(self) -> None:
        """Fallback line-based loop for non-TTY stdin/stdout."""
        self._print_welcome()
        self._console.print()
        while True:
            try:
                user_input = await asyncio.to_thread(input, "> ")
            except EOFError:
                self._console.print("\n[yellow]Goodbye![/yellow]")
                break
            except KeyboardInterrupt:
                continue
            try:
                await self._handle_input(user_input)
            except Exception as e:
                self._console.print(f"[{self.COLOR_ERROR}]Error: {e}[/]")
            if self._should_exit:
                break

    async def run(self):
        """Run the interactive CLI."""
        self._should_exit = False
        self._plain_printed = 0

        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            await self._run_plain()
            return

        self._tui = TranscriptUI(
            self._transcript,
            on_submit=self._on_submit,
            on_interrupt=self._interrupt_task,
            on_exit=self._request_exit,
            get_status=self._status_text,
        )
        self._print_welcome()
        self._tui.invalidate()
        try:
            await self._tui.run_async()
        finally:
            task = self._task
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            self._tui = None
            self._task = None
        self._console.print("[yellow]Goodbye![/yellow]")
