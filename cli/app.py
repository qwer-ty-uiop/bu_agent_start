"""CLI Application for BU Agent CLI.

Contains the main BuAgentCLI class.
Pure UI logic - receives pre-configured Agent and context.
"""

import asyncio
import json
import logging
import sys
import threading
import warnings
from contextlib import contextmanager, suppress
from pathlib import Path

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
from cli.session_manager import (
    SessionError,
    SessionManager,
    SessionRuntime,
    is_busy,
)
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
        self._catalog = catalog or SkillCatalog()
        self._mcp_summary = mcp_summary
        self._store = store
        main = SessionRuntime(
            id=session.id if session is not None else "main",
            kind="main",
            label="main",
            agent=agent,
            ctx=context,
            transcript=TranscriptView(),
            persisted=store is not None and session is not None,
            session_record=session,
        )
        self._sessions = SessionManager(main)
        self._tui: TranscriptUI | None = None
        self._should_exit = False

    # ------------------------------------------------------------------
    # Active-session accessors (kept as properties so existing helpers and
    # tests that reference the active agent/transcript keep working).
    # ------------------------------------------------------------------

    @property
    def _agent(self) -> Agent:
        return self._sessions.active.agent

    @property
    def _ctx(self) -> SandboxContext:
        return self._sessions.active.ctx

    @_ctx.setter
    def _ctx(self, value: SandboxContext) -> None:
        self._sessions.active.ctx = value

    @property
    def _transcript(self) -> TranscriptView:
        return self._sessions.active.transcript

    @property
    def _session(self) -> SessionRecord | None:
        return self._sessions.active.session_record

    @_session.setter
    def _session(self, value: SessionRecord | None) -> None:
        self._sessions.active.session_record = value

    @property
    def _task(self) -> asyncio.Task | None:
        return self._sessions.active.task

    @_task.setter
    def _task(self, value: asyncio.Task | None) -> None:
        self._sessions.active.task = value

    @property
    def _step_number(self) -> int:
        return self._sessions.active.step_number

    @_step_number.setter
    def _step_number(self, value: int) -> None:
        self._sessions.active.step_number = value

    @property
    def _status_message(self) -> str:
        return self._sessions.active.status_message

    @_status_message.setter
    def _status_message(self, value: str) -> None:
        self._sessions.active.status_message = value

    @property
    def _plain_printed(self) -> int:
        return self._sessions.active.plain_printed

    @_plain_printed.setter
    def _plain_printed(self, value: int) -> None:
        self._sessions.active.plain_printed = value

    def _emit_rich(self, text: str, *, error: bool = False) -> None:
        """Print a Rich-markup line, or append a transcript block in TUI mode."""
        self._emit_to(self._sessions.active, text, error=error)

    def _emit_to(
        self, runtime: SessionRuntime, text: str, *, error: bool = False
    ) -> None:
        if self._tui is not None:
            runtime.transcript.add_system(_strip_markup(text), error=error)
            self._tui.invalidate()
        else:
            self._console.print(text)

    def _set_status(self, message: str, runtime: SessionRuntime | None = None) -> None:
        target = runtime or self._sessions.active
        target.status_message = message
        if self._tui is not None:
            self._tui.invalidate()

    def _status_text(self) -> str:
        message = self._status_message
        if not message:
            return ""
        return f"{spinner_frame()} {message}..."

    def _session_badge(self) -> str:
        runtime = self._sessions.active
        if runtime.kind == "main":
            return "main"
        if runtime.label and runtime.label != "fork of main":
            return f"tmp {runtime.id} · {runtime.label}"
        return f"tmp {runtime.id}"

    def _mount_active_transcript(self) -> None:
        if self._tui is None:
            return
        self._tui.mount_transcript(
            self._sessions.active.transcript, follow_tail=True
        )
        self._tui.invalidate()

    @contextmanager
    def _redirect_logging_for_tui(self):
        """Keep log records and warnings out of stderr while the TUI is active.

        prompt_toolkit owns the terminal in full-screen mode; a traceback or
        warning written to stderr (for example a tool exception logged by the
        agent, a retry warning or a compaction warning) would overwrite the
        rendered screen and make the TUI look corrupted. During a TUI run we
        write logs to ``<workspace>/.sessions/agent.log`` instead and restore
        the previous logging configuration on exit.
        """
        root = logging.getLogger()
        old_handlers = list(root.handlers)
        old_level = root.level
        handler: logging.Handler | None = None
        log_path: Path | None = None
        try:
            log_dir = Path(self._sessions.main.ctx.root_dir) / ".sessions"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / "agent.log"
            handler = logging.FileHandler(log_path, encoding="utf-8")
            handler.setFormatter(
                logging.Formatter(
                    "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
                )
            )
            root.handlers = [handler]
            if root.level == logging.NOTSET:
                root.setLevel(logging.WARNING)
        except OSError:
            # If the log file cannot be created, silence logging instead of
            # letting it corrupt the TUI.
            root.handlers = [logging.NullHandler()]
            handler = None

        old_showwarning = warnings.showwarning

        def _showwarning(message, category, filename, lineno, file=None, line=None):
            logging.getLogger("py.warnings").warning(
                "%s:%s: %s: %s",
                filename,
                lineno,
                category.__name__,
                message,
            )

        warnings.showwarning = _showwarning
        try:
            yield log_path
        finally:
            warnings.showwarning = old_showwarning
            if handler is not None:
                handler.close()
            root.handlers = old_handlers
            root.setLevel(old_level)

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
  [blue]/fork [label][/blue] - Fork the current context into a temporary session
  [blue]/temps[/blue]        - List temporary sessions
  [blue]/switch <id>[/blue]  - Switch to a session (main or temp id)
  [blue]/close [id][/blue]   - Close a temporary session (discard)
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
  - Use Shift+Up/Down to move the focus between blocks, fold targets and the input box
  - Use Up/Down in the input box to browse submitted input history
  - Ctrl+P/Ctrl+N also browse history (in Windows 10 ConPTY terminals such as
    VS Code, Up/Down and the mouse wheel scroll the transcript instead)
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
  /fork [label] - Fork the current context into a temporary session
  /temps        - List temporary sessions
  /switch <id>  - Switch to a session (main or temp id)
  /close [id]   - Close a temporary session (discard)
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
  - Use Shift+Up/Down to move the focus between blocks, fold targets and the input box
  - Use Up/Down in the input box to browse submitted input history
  - Ctrl+P/Ctrl+N also browse history (in Windows 10 ConPTY terminals such as
    VS Code, Up/Down and the mouse wheel scroll the transcript instead)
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
        """Load a session's history and todos into the main agent/context."""
        runtime = self._sessions.main
        runtime.session_record = record
        runtime.ctx.conversation_id = record.id
        history = list(record.messages)
        if runtime.agent.system_prompt:
            history = [SystemMessage(content=runtime.agent.system_prompt), *history]
        runtime.agent.load_history(history)
        import_todos(runtime.ctx, record.todos)

    def _persist_current(
        self, new_messages: list, runtime: SessionRuntime | None = None
    ) -> None:
        """Append this turn's messages and current todos to the active session."""
        runtime = runtime or self._sessions.active
        if (
            not runtime.persisted
            or self._store is None
            or runtime.session_record is None
        ):
            return
        updated = self._store.append(
            runtime.session_record.id,
            new_messages,
            todos=export_todos(runtime.ctx),
        )
        if updated is not None:
            runtime.session_record = updated
        for warning in self._store.warnings:
            self._emit_to(runtime, f"[yellow][sessions] {warning}[/yellow]")
        self._store.warnings.clear()

    def _token_totals(self, entries: list) -> tuple[int, int, int]:
        """Sum (prompt, completion, total) tokens from usage history entries."""
        prompt = sum(e.usage.prompt_tokens for e in entries)
        completion = sum(e.usage.completion_tokens for e in entries)
        return prompt, completion, prompt + completion

    def _print_usage(
        self, since: int | None = None, runtime: SessionRuntime | None = None
    ) -> None:
        """Display token usage for this turn (if since given) and cumulatively."""
        runtime = runtime or self._sessions.active
        history = runtime.agent.token_cost.usage_history
        if not history:
            return
        cp, cc, ct = self._token_totals(history)
        if since is None:
            self._emit_to(
                runtime,
                f"[dim]Tokens: session total {ct} (in {cp} / out {cc})[/]",
            )
            return
        p, c, t = self._token_totals(history[since:])
        self._emit_to(
            runtime,
            f"[dim]Tokens: +{t} (in {p} / out {c}) | "
            f"session total {ct} (in {cp} / out {cc})[/]",
        )

    def _print_todos(self, runtime: SessionRuntime | None = None) -> None:
        """Display the current todo list with progress summary."""
        runtime = runtime or self._sessions.active
        todos = export_todos(runtime.ctx)
        if not todos:
            self._emit_to(runtime, "[dim]Todos: (empty)[/]")
            return
        done = sum(1 for t in todos if t.get("status") == "completed")
        lines = [f"[dim]Todos: {done}/{len(todos)} completed[/]"]
        for i, item in enumerate(todos, 1):
            mark = STATUS_MARKS.get(item.get("status"), "[?]")
            lines.append(f"  {i}. {mark} {escape(str(item.get('content', '')))}")
        self._emit_to(runtime, "\n".join(lines))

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
        main = self._sessions.main
        current = (
            main.session_record.id
            if self._sessions.active.kind == "main" and main.session_record
            else None
        )
        lines = []
        for s in sessions:
            mark = " *" if s["id"] == current else "  "
            lines.append(
                f"{mark}[blue]{s['id']}[/]  {escape(s['name'])}  "
                f"[dim]({s['message_count']} msgs, {s['updated_at']})[/]"
            )
        lines.append("[dim]* = current session[/]")
        self._emit_rich("\n".join(lines))

    def _flush_plain(self, runtime: SessionRuntime | None = None) -> None:
        """Emit new transcript blocks to the console in non-TUI mode."""
        runtime = runtime or self._sessions.active
        new_blocks = runtime.transcript.blocks[runtime.plain_printed:]
        if not new_blocks:
            return
        runtime.plain_printed = len(runtime.transcript.blocks)
        view = TranscriptView(blocks=list(new_blocks))
        self._console.print(view.render_plain(), markup=False, highlight=False)

    async def _run_agent(
        self,
        user_input: str,
        *,
        display: str | None = None,
        runtime: SessionRuntime | None = None,
    ):
        """Run the agent with user input and display events."""
        runtime = runtime or self._sessions.active
        agent = runtime.agent
        transcript = runtime.transcript
        runtime.step_number = 0
        start = len(agent.messages)
        usage_start = len(agent.token_cost.usage_history)
        interrupted = False

        transcript.add_user(display if display is not None else user_input)
        if self._tui is None:
            self._console.print()

        self._set_status("Thinking", runtime)
        stream = None
        try:
            stream = agent.query_stream(user_input)
            async for event in stream:
                if isinstance(event, ToolCallEvent):
                    runtime.step_number += 1
                    transcript.finalize_assistant()
                    transcript.add_tool_call(
                        event.tool_call_id,
                        runtime.step_number,
                        event.tool,
                        _format_args(event.args),
                    )
                    self._set_status("Executing", runtime)

                elif isinstance(event, ToolResultEvent):
                    transcript.set_tool_result(
                        event.tool_call_id,
                        str(event.result),
                        event.is_error,
                    )
                    self._set_status("Thinking", runtime)

                elif isinstance(event, ThinkingEvent):
                    transcript.finalize_assistant()
                    transcript.add_thinking(event.content)

                elif isinstance(event, TextEvent):
                    transcript.add_assistant(event.content)

                elif isinstance(event, FinalResponseEvent):
                    transcript.finalize_assistant()

        except asyncio.CancelledError:
            interrupted = True
            if stream is not None:
                with suppress(Exception):
                    await stream.aclose()
            transcript.finalize_assistant()
            transcript.add_system("Interrupted. Partial progress kept.")
        except KeyboardInterrupt:
            interrupted = True
            if stream is not None:
                with suppress(Exception):
                    await stream.aclose()
            transcript.finalize_assistant()
            transcript.add_system("Interrupted. Partial progress kept.")
        except Exception as e:
            if stream is not None:
                with suppress(Exception):
                    await stream.aclose()
            transcript.finalize_assistant()
            transcript.add_error(f"Error: {e}")
        finally:
            self._set_status("", runtime)

        if self._tui is None:
            self._flush_plain(runtime)

        # Persist the messages produced this turn (main session only).
        self._persist_current(agent.messages[start:], runtime)
        self._print_usage(usage_start, runtime)
        self._print_todos(runtime)
        if interrupted:
            self._emit_to(runtime, "[dim]Press Ctrl+D or type 'exit' to quit.[/dim]")
        if self._tui is not None:
            self._tui.invalidate()

    def _on_submit(self, text: str) -> bool:
        """Schedule handling of a submitted input line.

        Returns False when the input was rejected (agent still running) so the
        UI can keep the user's draft.
        """
        runtime = self._sessions.active
        if runtime.task is not None and not runtime.task.done():
            command = text.strip().split(None, 1)[0].lower() if text.strip() else ""
            if command not in ("/switch", "/temps", "/close"):
                runtime.transcript.add_system(
                    "Agent is still running. Press Ctrl+C to interrupt first."
                )
                return False
            # Session commands must not replace the running agent task.
            asyncio.create_task(self._handle_submit(text, runtime))
            return True
        runtime.task = asyncio.create_task(self._handle_submit(text, runtime))
        return True

    async def _handle_submit(
        self, text: str, runtime: SessionRuntime | None = None
    ) -> None:
        target = runtime or self._sessions.active
        try:
            await self._handle_input(text, target)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            target.transcript.add_error(f"Error: {e}")

    def _interrupt_task(self) -> None:
        """Interrupt the running agent task of the active session, if any."""
        task = self._sessions.active.task
        if task is not None and not task.done():
            task.cancel()

    def _request_exit(self) -> None:
        """Request the TUI to exit."""
        self._should_exit = True
        if self._tui is not None:
            self._tui.exit()

    def _list_temps(self, runtime: SessionRuntime) -> None:
        if not self._sessions.temps:
            self._emit_to(runtime, "No temporary sessions.")
            return
        active_id = self._sessions.active.id
        lines = []
        for tid, temp in self._sessions.temps.items():
            mark = " *" if tid == active_id else "  "
            status = "running" if is_busy(temp) else "idle"
            source = temp.source_id or "main"
            lines.append(
                f"{mark}[blue]{tid}[/]  {escape(temp.label)}  "
                f"[dim]({len(temp.agent.messages)} msgs, {status}, "
                f"from {escape(source)})[/]"
            )
        lines.append("[dim]* = active session[/]")
        self._emit_to(runtime, "\n".join(lines))

    def _fork_session(self, runtime: SessionRuntime, label: str) -> None:
        try:
            forked = self._sessions.fork(label or None)
        except SessionError as exc:
            self._emit_to(
                runtime,
                f"[{self.COLOR_ERROR}]{escape(str(exc))}[/]",
                error=True,
            )
            return
        self._mount_active_transcript()
        inherited = len(forked.agent.messages)
        source_label = "main" if runtime.kind == "main" else runtime.id
        self._emit_rich(
            f"Temporary session [blue]{forked.id}[/] ({escape(forked.label)}) "
            f"created from {escape(source_label)} with {inherited} context messages. "
            "Use /switch main to return or /close to discard it."
        )

    def _switch_session(self, runtime: SessionRuntime, argument: str) -> None:
        if not argument:
            self._emit_to(runtime, "Usage: /switch <main|id>")
            return
        try:
            target = self._sessions.switch(argument)
        except SessionError as exc:
            self._emit_to(
                runtime,
                f"[{self.COLOR_ERROR}]{escape(str(exc))}[/]",
                error=True,
            )
            return
        self._mount_active_transcript()
        if target.kind == "main":
            desc = "main"
        else:
            desc = f"{target.id} ({escape(target.label)})"
        self._emit_rich(f"Switched to session [blue]{desc}[/].")

    async def _close_session(self, runtime: SessionRuntime, argument: str) -> None:
        target = (argument or runtime.id).strip()
        try:
            resolved = self._sessions.resolve(target)
            closed_id = resolved.id
            closed_label = resolved.label
            was_active = resolved.id == self._sessions.active.id
            new_active = await self._sessions.close(target)
        except SessionError as exc:
            self._emit_to(
                runtime,
                f"[{self.COLOR_ERROR}]{escape(str(exc))}[/]",
                error=True,
            )
            return
        if was_active:
            self._mount_active_transcript()
        fallback = "main" if new_active.kind == "main" else new_active.id
        self._emit_rich(
            f"Closed temporary session [blue]{closed_id}[/] "
            f"({escape(closed_label)}). Active session: [blue]{fallback}[/]."
        )

    async def _handle_input(
        self, user_input: str, runtime: SessionRuntime | None = None
    ) -> None:
        """Dispatch a single user input line (commands or agent prompt)."""
        runtime = runtime or self._sessions.active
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
            self._emit_rich(f"Current directory: {runtime.ctx.working_dir}")
            return

        if user_input.startswith("/"):
            parts = user_input[1:].split(None, 1)
            command = parts[0].lower()
            argument = parts[1].strip() if len(parts) > 1 else ""

            if command == "usage":
                self._print_usage(runtime=runtime)
                return

            if command == "todos":
                self._print_todos(runtime)
                return

            if command == "temps":
                self._list_temps(runtime)
                return

            if command == "fork":
                self._fork_session(runtime, argument)
                return

            if command == "switch":
                self._switch_session(runtime, argument)
                return

            if command == "close":
                await self._close_session(runtime, argument)
                return

            if command in ("sessions", "new", "open", "rename", "delete"):
                if command == "rename" and runtime.kind == "temp":
                    if not argument:
                        self._emit_to(runtime, "Usage: /rename <name>")
                        return
                    runtime.label = argument[:80]
                    self._emit_to(
                        runtime,
                        f"Renamed temporary session to '{escape(runtime.label)}'.",
                    )
                    return
                if runtime.kind != "main":
                    self._emit_to(
                        runtime,
                        f"[{self.COLOR_ERROR}]Saved sessions belong to the main "
                        "session. Use /switch main first.[/]",
                        error=True,
                    )
                    return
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
                runtime=runtime,
            )
            return

        await self._run_agent(user_input, runtime=runtime)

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

    def _prewarm_llm_client(self) -> None:
        """Build the LLM HTTP client off the UI thread.

        The first ``get_client()`` call constructs an httpx AsyncClient (TLS
        setup, proxy detection), which blocks for 1-2 seconds on Windows.
        Warming it in a daemon thread keeps the first Enter press responsive;
        the cached client is then reused for every request.
        """
        llm = getattr(self._agent, "llm", None)
        get_client = getattr(llm, "get_client", None)
        if not callable(get_client):
            return

        def warm() -> None:
            with suppress(Exception):
                get_client()

        threading.Thread(
            target=warm, daemon=True, name="llm-client-prewarm"
        ).start()

    async def run(self):
        """Run the interactive CLI."""
        self._should_exit = False
        self._plain_printed = 0
        self._prewarm_llm_client()

        try:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                await self._run_plain()
                return

            self._tui = TranscriptUI(
                self._transcript,
                on_submit=self._on_submit,
                on_interrupt=self._interrupt_task,
                on_exit=self._request_exit,
                get_status=self._status_text,
                get_badge=self._session_badge,
            )
            self._print_welcome()
            self._tui.invalidate()
            with self._redirect_logging_for_tui():
                try:
                    await self._tui.run_async()
                finally:
                    main_task = self._sessions.main.task
                    if main_task is not None and not main_task.done():
                        main_task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await main_task
                    await self._sessions.aclose_temps()
                    self._tui = None
            self._console.print("[yellow]Goodbye![/yellow]")
        finally:
            await self._sessions.aclose_temps()
            self._tui = None
