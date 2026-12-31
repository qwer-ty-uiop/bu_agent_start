"""Collapsible transcript view and prompt_toolkit application for the CLI.

Thinking blocks and tool calls are collapsed by default. Expanding a tool call
reveals only its run details (arguments); the tool result stays collapsed and
is expanded with a second toggle. Users can toggle by clicking with the mouse
or by selecting a target (Shift+Up/Down) and pressing Enter while the input
line is empty. Plain Up/Down navigate the submitted input history. The
transcript scrolls with the mouse wheel, PageUp/PageDown, Home/End (when the
input is empty) and Ctrl+Home / Ctrl+End.

In terminals that report the mouse wheel as plain Up/Down arrow keys (ConPTY
on Windows 10, e.g. the VS Code terminal), wheel and arrow keys cannot be
told apart. There Up/Down scroll the transcript (so the wheel works) and
history is available on Ctrl+P / Ctrl+N.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

STYLE = Style.from_dict(
    {
        "prompt": "bold ansibrightblue",
        "user": "bold ansibrightblue",
        "assistant": "ansidefault",
        "system": "ansigray",
        "error": "ansired",
        "thinking": "ansicyan",
        "tool": "ansibrightblue",
        "tool.result": "ansigreen",
        "selected": "reverse",
        "status": "ansibrightblack",
        "panel.border": "ansibrightblue",
        "panel.title": "bold ansibrightblue",
        "panel.text": "ansidefault",
        "input-selected": "bg:ansibrightblack",
    }
)

INPUT_HINT_TEXT = (
    "Enter: send  |  Up/Down: history  |  Shift+Up/Down: select block  |  "
    "PgUp/PgDn or wheel: scroll  |  Ctrl+C: interrupt  |  Ctrl+D: exit"
)

BLOCK_HINT_TEXT = (
    "Enter/click: expand or collapse  |  Shift+Up/Down: move cursor  |  "
    "Up/Down: history  |  PgUp/PgDn or wheel: scroll  |  Ctrl+C: interrupt  |  Ctrl+D: exit"
)

WHEEL_AS_ARROWS_INPUT_HINT_TEXT = (
    "Enter: send  |  Up/Down or wheel: scroll  |  Ctrl+P/N: history  |  "
    "Shift+Up/Down: select block  |  PgUp/PgDn: scroll  |  Ctrl+C: interrupt  |  Ctrl+D: exit"
)

WHEEL_AS_ARROWS_BLOCK_HINT_TEXT = (
    "Enter/click: expand or collapse  |  Shift+Up/Down: move cursor  |  "
    "Up/Down or wheel: scroll  |  Ctrl+P/N: history  |  Ctrl+C: interrupt  |  Ctrl+D: exit"
)

SCROLL_STEP = 3


def _wheel_arrives_as_arrows() -> bool:
    """Return True when the terminal turns mouse wheel events into Up/Down.

    ConPTY on Windows 10 (used by the VS Code integrated terminal and similar
    hosts) neither forwards mouse tracking to the terminal nor turns terminal
    mouse reports back into console mouse events. xterm.js therefore converts
    wheel events into Up/Down arrow keys, which are indistinguishable from real
    arrow key presses. Newer ConPTY builds (Windows 11) pass mouse events
    through, so the default history binding stays there.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32.GetConsoleWindow.restype = ctypes.c_void_p
        hwnd = kernel32.GetConsoleWindow()
        if not hwnd:
            return False
        class_name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(ctypes.c_void_p(hwnd), class_name, 256)
        if class_name.value != "PseudoConsoleWindow":
            return False
        return sys.getwindowsversion().build < 22000
    except Exception:
        return False

# Windows console input mode flags (wincon.h).
_ENABLE_MOUSE_INPUT = 0x0010
_ENABLE_QUICK_EDIT_MODE = 0x0040
_ENABLE_EXTENDED_FLAGS = 0x0080

_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize(text: str) -> str:
    """Strip ANSI escapes and control characters that would corrupt the layout."""
    text = _ANSI_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "")
    text = text.replace("\t", "    ")
    return _CONTROL_RE.sub("", text)


def _wrap_display(text: str, width: int) -> list[str]:
    """Wrap a single line by terminal display width (handles CJK wide chars)."""
    chunks: list[str] = []
    current: list[str] = []
    current_width = 0
    for char in text:
        char_width = get_cwidth(char)
        if current and current_width + char_width > width:
            chunks.append("".join(current))
            current = [char]
            current_width = char_width
        else:
            current.append(char)
            current_width += char_width
    chunks.append("".join(current))
    return chunks


def _pad_display(text: str, width: int) -> str:
    """Pad text with spaces to the given display width."""
    padding = width - get_cwidth(text)
    return text + " " * max(0, padding)


@dataclass
class OutputBlock:
    """One renderable block in the transcript."""

    kind: str  # user | assistant | thinking | tool | system | error
    title: str = ""
    body: str = ""
    args_text: str = ""
    collapsible: bool = False
    collapsed: bool = True
    result_collapsed: bool = True
    meta: str = ""
    is_error: bool = False
    tool_call_id: str | None = None
    step: int = 0


@dataclass
class TranscriptView:
    """Stores transcript blocks and renders them as line-based fragments."""

    blocks: list[OutputBlock] = field(default_factory=list)
    selected: int | None = None
    selected_part: str = "block"
    on_change: Callable[[], None] | None = None
    auto_select: bool = True
    block_ranges: list[tuple[int, int]] = field(
        default_factory=list, init=False, repr=False
    )
    target_ranges: dict[tuple[int, str], tuple[int, int]] = field(
        default_factory=dict, init=False, repr=False
    )
    line_targets: list[tuple[int, str] | None] = field(
        default_factory=list, init=False, repr=False
    )
    _line_count: int = field(default=0, init=False, repr=False)

    @property
    def line_count(self) -> int:
        return self._line_count

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def clone(self) -> "TranscriptView":
        """Return an independent copy of the current blocks (for forked sessions)."""
        return TranscriptView(blocks=[replace(block) for block in self.blocks])

    def add_system(self, text: str, *, error: bool = False) -> int:
        self.blocks.append(
            OutputBlock(kind="error" if error else "system", body=text)
        )
        self._changed()
        return len(self.blocks) - 1

    def add_error(self, text: str) -> int:
        return self.add_system(text, error=True)

    def add_panel(self, title: str, body: str) -> int:
        self.blocks.append(OutputBlock(kind="panel", title=title, body=body))
        self._changed()
        return len(self.blocks) - 1

    def add_user(self, text: str) -> int:
        self.blocks.append(OutputBlock(kind="user", body=text))
        # A new turn drops any selected block, but it must not re-enable
        # auto-selection: if the user scrolled up right after pressing Enter,
        # streaming blocks must not steal the selection back. The TUI enables
        # auto-selection on submit instead.
        self.selected = None
        self.selected_part = "block"
        self._changed()
        return len(self.blocks) - 1

    def add_assistant(self, text: str) -> int:
        if (
            self.blocks
            and self.blocks[-1].kind == "assistant"
            and self.blocks[-1].meta == "streaming"
        ):
            block = self.blocks[-1]
            block.body = f"{block.body}{text}" if block.body else text
            self._changed()
            return len(self.blocks) - 1
        self.blocks.append(
            OutputBlock(kind="assistant", body=text, meta="streaming")
        )
        self._changed()
        return len(self.blocks) - 1

    def finalize_assistant(self) -> None:
        if self.blocks and self.blocks[-1].kind == "assistant":
            self.blocks[-1].meta = ""
        self._changed()

    def add_thinking(self, text: str) -> int:
        block = OutputBlock(
            kind="thinking",
            title="Thinking",
            body=text,
            collapsible=True,
            collapsed=True,
            meta=f"{len(text)} chars",
        )
        self.blocks.append(block)
        index = len(self.blocks) - 1
        if self.auto_select:
            self.selected = index
            self.selected_part = "block"
        self._changed()
        return index

    def add_tool_call(
        self,
        tool_call_id: str,
        step: int,
        tool: str,
        args_text: str,
    ) -> int:
        block = OutputBlock(
            kind="tool",
            title=f"Step {step}: {tool}",
            args_text=args_text,
            collapsible=True,
            collapsed=True,
            meta="running",
            tool_call_id=tool_call_id,
            step=step,
        )
        self.blocks.append(block)
        index = len(self.blocks) - 1
        if self.auto_select:
            self.selected = index
            self.selected_part = "block"
        self._changed()
        return index

    def set_tool_result(
        self,
        tool_call_id: str,
        result: str,
        is_error: bool,
    ) -> int | None:
        for index in range(len(self.blocks) - 1, -1, -1):
            block = self.blocks[index]
            if block.kind == "tool" and block.tool_call_id == tool_call_id:
                block.body = result
                block.is_error = is_error
                status = "error" if is_error else "ok"
                block.meta = f"{status} · {len(result)} chars"
                self._changed()
                return index
        return None

    def collapsible_indices(self) -> list[int]:
        return [
            index
            for index, block in enumerate(self.blocks)
            if block.collapsible
        ]

    def fold_targets(self) -> list[tuple[int, str]]:
        """Return selectable fold targets: block headers plus expanded tool results."""
        targets: list[tuple[int, str]] = []
        for index, block in enumerate(self.blocks):
            if not block.collapsible:
                continue
            targets.append((index, "block"))
            if (
                block.kind == "tool"
                and not block.collapsed
                and block.meta != "running"
            ):
                targets.append((index, "result"))
        return targets

    def select(self, index: int | None, part: str = "block") -> None:
        if index is None:
            if self.selected is not None:
                self.selected = None
                self.selected_part = "block"
                self.auto_select = False
                self._changed()
            return
        if 0 <= index < len(self.blocks):
            block = self.blocks[index]
            if block.collapsible:
                if part == "result" and (
                    block.kind != "tool"
                    or block.collapsed
                    or block.meta == "running"
                ):
                    part = "block"
                self.selected = index
                self.selected_part = part
                self.auto_select = False
                self._changed()

    def move_selection(self, delta: int) -> None:
        targets = self.fold_targets()
        if not targets:
            return
        current = (
            (self.selected, self.selected_part)
            if self.selected is not None
            else None
        )
        if current not in targets:
            # Start from the nearest end depending on the direction of travel.
            target = targets[-1] if delta < 0 else targets[0]
        else:
            pos = targets.index(current) + delta
            pos = max(0, min(len(targets) - 1, pos))
            target = targets[pos]
        self.selected, self.selected_part = target
        self.auto_select = False
        self._changed()

    def toggle(self, index: int, part: str = "block") -> None:
        if not (0 <= index < len(self.blocks)):
            return
        block = self.blocks[index]
        if not block.collapsible:
            return
        if part == "result":
            if (
                block.kind != "tool"
                or block.collapsed
                or block.meta == "running"
            ):
                return
            block.result_collapsed = not block.result_collapsed
            self.selected = index
            self.selected_part = "result"
        else:
            block.collapsed = not block.collapsed
            if block.kind == "tool":
                # Result output always starts collapsed when the block is toggled.
                block.result_collapsed = True
            self.selected = index
            self.selected_part = "block"
        self.auto_select = False
        self._changed()

    def toggle_selected(self) -> None:
        if self.selected is None or not (
            0 <= self.selected < len(self.blocks)
            and self.blocks[self.selected].collapsible
        ):
            targets = self.fold_targets()
            if not targets:
                return
            self.selected, self.selected_part = targets[-1]
        self.toggle(self.selected, self.selected_part)

    def _click_handler(self, index: int, part: str = "block"):
        def handler(event: MouseEvent):
            if (
                event.event_type == MouseEventType.MOUSE_UP
                and event.button != MouseButton.NONE
            ):
                self.toggle(index, part)
                return None
            return NotImplemented

        return handler

    @staticmethod
    def _wrap(
        text: str,
        width: int,
        prefix: str = "",
        cont_prefix: str | None = None,
    ) -> list[str]:
        cont_prefix = prefix if cont_prefix is None else cont_prefix
        wrapped: list[str] = []
        for raw in (_sanitize(text).splitlines() or [""]):
            if not raw:
                wrapped.append(prefix.rstrip())
                continue
            first_width = max(10, width - get_cwidth(prefix))
            cont_width = max(10, width - get_cwidth(cont_prefix))
            chunks = _wrap_display(raw, first_width)
            for i, chunk in enumerate(chunks):
                if i == 0:
                    wrapped.append(prefix + chunk)
                    continue
                # Re-wrap continuation chunks if the continuation prefix differs.
                for sub in _wrap_display(chunk, cont_width):
                    wrapped.append(cont_prefix + sub)
        return wrapped

    def render_lines(
        self, width: int | None = None
    ) -> list[list[tuple[str, str]]]:
        """Render blocks into individual lines of ``(style, text)`` fragments.

        Each line records a fold target ``(block_index, part)`` where ``part``
        is ``"block"`` (header / details) or ``"result"`` (tool result section).
        """
        if width is None:
            width = max(40, shutil.get_terminal_size((100, 30)).columns - 2)

        lines: list[list[tuple[str, str]]] = []
        targets: list[tuple[int, str] | None] = []
        ranges: list[tuple[int, int]] = []
        target_ranges: dict[tuple[int, str], tuple[int, int]] = {}

        def emit(
            style: str,
            text: str,
            target: tuple[int, str] | None = None,
        ) -> None:
            lines.append([(style, text)])
            targets.append(target)

        for index, block in enumerate(self.blocks):
            start_line = len(lines)
            block_selected = (
                index == self.selected
                and self.selected_part == "block"
                and block.collapsible
            )
            result_selected = (
                index == self.selected
                and self.selected_part == "result"
                and block.kind == "tool"
                and block.collapsible
            )

            if block.kind == "assistant":
                for line in self._wrap(block.body, width):
                    emit("class:assistant", line)
                ranges.append((start_line, len(lines)))
                emit("", "")
                continue

            if block.kind == "user":
                for line in self._wrap(block.body, width, "> ", "  "):
                    emit("class:user", line)
                ranges.append((start_line, len(lines)))
                emit("", "")
                continue

            if block.kind in ("system", "error"):
                style = "class:error" if block.kind == "error" else "class:system"
                for line in self._wrap(block.body, width):
                    emit(style, line)
                ranges.append((start_line, len(lines)))
                emit("", "")
                continue

            if block.kind == "panel":
                if width < 14:
                    for line in self._wrap(block.body, width):
                        emit("class:system", line)
                    ranges.append((start_line, len(lines)))
                    emit("", "")
                    continue
                inner = max(10, width - 2)
                content_width = inner - 2
                title_segment = f" {block.title} " if block.title else ""
                if get_cwidth(title_segment) > inner - 1:
                    title_segment = ""
                fill = max(0, inner - 1 - get_cwidth(title_segment))
                lines.append(
                    [
                        ("class:panel.border", "╭─"),
                        ("class:panel.title", title_segment),
                        ("class:panel.border", "─" * fill + "╮"),
                    ]
                )
                targets.append(None)
                for wrapped_line in self._wrap(block.body, content_width):
                    lines.append(
                        [
                            ("class:panel.border", "│ "),
                            ("class:panel.text", _pad_display(wrapped_line, content_width)),
                            ("class:panel.border", " │"),
                        ]
                    )
                    targets.append(None)
                lines.append(
                    [("class:panel.border", "╰" + "─" * inner + "╯")]
                )
                targets.append(None)
                ranges.append((start_line, len(lines)))
                emit("", "")
                continue

            if block.kind == "thinking":
                marker = "▸" if block.collapsed else "▾"
                style = "class:thinking"
                if block_selected:
                    style += " class:selected"
                header = f"{marker} {block.title} · {block.meta}  [Enter/click]"
                for line in self._wrap(header, width):
                    emit(style, line, (index, "block"))
                if not block.collapsed:
                    for line in self._wrap(block.body, width, "  │ ", "  │ "):
                        emit("class:thinking", line, (index, "block"))
                target_ranges[(index, "block")] = (start_line, len(lines))
                ranges.append((start_line, len(lines)))
                emit("", "")
                continue

            if block.kind == "tool":
                marker = "▸" if block.collapsed else "▾"
                style = "class:tool"
                if block_selected:
                    style += " class:selected"
                header = f"{marker} {block.title}  · {block.meta}  [Enter/click]"
                for line in self._wrap(header, width):
                    emit(style, line, (index, "block"))
                # Expanding the block reveals the run details (arguments) only;
                # the tool result stays collapsed until it is expanded itself.
                if not block.collapsed and block.args_text:
                    for line in self._wrap(
                        f"  Args: {block.args_text}", width, "", "        "
                    ):
                        emit("class:system", line, (index, "block"))
                target_ranges[(index, "block")] = (start_line, len(lines))

                if not block.collapsed:
                    if block.meta == "running":
                        for line in self._wrap(
                            "  ⋯ running...", width, "  ", "  "
                        ):
                            emit("class:system", line)
                    else:
                        result_start = len(lines)
                        r_marker = "▸" if block.result_collapsed else "▾"
                        r_style = "class:tool.result"
                        if result_selected:
                            r_style += " class:selected"
                        r_header = (
                            f"  {r_marker} Result · {block.meta}  [Enter/click]"
                        )
                        for line in self._wrap(r_header, width, "", "    "):
                            emit(r_style, line, (index, "result"))
                        if not block.result_collapsed:
                            body_style = (
                                "class:error" if block.is_error else "class:tool.result"
                            )
                            for line in self._wrap(
                                block.body or "(no output)",
                                width,
                                "  │ ",
                                "  │ ",
                            ):
                                emit(body_style, line, (index, "result"))
                        target_ranges[(index, "result")] = (
                            result_start,
                            len(lines),
                        )
                ranges.append((start_line, len(lines)))
                emit("", "")
                continue

            ranges.append((start_line, len(lines)))

        self.block_ranges = ranges
        self.target_ranges = target_ranges
        self.line_targets = targets
        self._line_count = max(1, len(lines))
        return lines

    def render(self, width: int | None = None) -> list:
        """Render all blocks as flat prompt_toolkit formatted text fragments."""
        lines = self.render_lines(width)
        fragments: list = []
        for line_index, line in enumerate(lines):
            target = self.line_targets[line_index]
            handler = (
                self._click_handler(target[0], target[1])
                if target is not None
                else None
            )
            for style, text in line:
                if handler is not None:
                    fragments.append((style, text, handler))
                else:
                    fragments.append((style, text))
            if line_index < len(lines) - 1:
                fragments.append(("", "\n"))
        return fragments

    def render_plain(self) -> str:
        """Render a plain-text snapshot (useful for non-interactive output/tests)."""
        lines: list[str] = []
        for block in self.blocks:
            if block.kind == "thinking":
                marker = "▸" if block.collapsed else "▾"
                lines.append(f"{marker} Thinking · {block.meta}")
                if not block.collapsed:
                    lines.extend(f"  │ {line}" for line in block.body.splitlines())
            elif block.kind == "tool":
                marker = "▸" if block.collapsed else "▾"
                lines.append(f"{marker} {block.title} · {block.meta}")
                if not block.collapsed:
                    if block.args_text:
                        lines.append(f"  Args: {block.args_text}")
                    if block.meta == "running":
                        lines.append("  ⋯ running...")
                    else:
                        r_marker = "▸" if block.result_collapsed else "▾"
                        lines.append(f"  {r_marker} Result · {block.meta}")
                        if not block.result_collapsed:
                            lines.extend(
                                f"  │ {line}"
                                for line in (block.body or "").splitlines()
                            )
            elif block.kind == "user":
                lines.append(f"> {block.body}")
            elif block.kind == "panel":
                if block.title:
                    lines.append(f"[{block.title}]")
                lines.extend(block.body.splitlines())
            else:
                lines.append(block.body)
        return "\n".join(lines)


class _ScrollableWindow(Window):
    """Window that forwards mouse wheel events to a scroll callback."""

    def __init__(
        self,
        *args,
        on_scroll: Callable[[int], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._on_scroll = on_scroll

    def _mouse_handler(self, mouse_event: MouseEvent):
        if self._on_scroll is not None:
            if mouse_event.event_type == MouseEventType.SCROLL_UP:
                self._on_scroll(-SCROLL_STEP)
                return None
            if mouse_event.event_type == MouseEventType.SCROLL_DOWN:
                self._on_scroll(SCROLL_STEP)
                return None
        return super()._mouse_handler(mouse_event)


class _InputBufferControl(BufferControl):
    """BufferControl that reports mouse clicks so the input box gets selected."""

    def __init__(self, *args, on_click: Callable[[], None] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._on_click = on_click

    def mouse_handler(self, mouse_event: MouseEvent):
        if (
            mouse_event.event_type == MouseEventType.MOUSE_UP
            and self._on_click is not None
        ):
            self._on_click()
        return super().mouse_handler(mouse_event)


class TranscriptUI:
    """Prompt-toolkit application with scrollable transcript and input line."""

    def __init__(
        self,
        transcript: TranscriptView,
        *,
        prompt_prefix: str = "> ",
        on_submit: Callable[[str], None] | None = None,
        on_interrupt: Callable[[], None] | None = None,
        on_exit: Callable[[], None] | None = None,
        get_status: Callable[[], str] | None = None,
        get_badge: Callable[[], str] | None = None,
        wheel_as_arrows: bool | None = None,
    ) -> None:
        self.transcript = transcript
        self.prompt_prefix = prompt_prefix
        self.on_submit = on_submit
        self.on_interrupt = on_interrupt
        self.on_exit = on_exit
        self.get_status = get_status
        self.get_badge = get_badge
        self.wheel_as_arrows = (
            _wheel_arrives_as_arrows()
            if wheel_as_arrows is None
            else wheel_as_arrows
        )
        self.input_buffer = Buffer(multiline=False, name="cli-input")
        self.scroll_top = 0
        # Start at the top so the welcome panel is visible even on short terminals.
        self.follow_tail = False
        self._total_lines = 0
        self._viewport_height = 1
        self._reveal_selected = False
        self._kb = self._build_key_bindings()
        self.app = self._build_application()
        self.transcript.on_change = self.invalidate
        self.input_buffer.on_text_changed += self._on_input_edited
        self.input_buffer.on_cursor_position_changed += self._on_input_edited

    def mount_transcript(
        self,
        transcript: TranscriptView,
        *,
        scroll_top: int = 0,
        follow_tail: bool = False,
    ) -> None:
        """Switch the UI to another session's transcript view."""
        if transcript is self.transcript:
            return
        self.transcript.on_change = None
        self.transcript = transcript
        transcript.on_change = self.invalidate
        self.scroll_top = scroll_top
        self.follow_tail = follow_tail
        self._total_lines = 0
        self._reveal_selected = False
        self.invalidate()

    def _on_input_edited(self, _buffer=None) -> None:
        self._select_input()

    def _select_input(self) -> None:
        """Move the selection cursor onto the input box."""
        if self.transcript.selected is not None:
            self.transcript.selected = None
            self.transcript.auto_select = False
            self.invalidate()
        self._reveal_selected = False

    def _build_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        empty_input = Condition(lambda: not self.input_buffer.text)

        @kb.add("enter", eager=True)
        def _submit(event) -> None:
            text = self.input_buffer.text.strip()
            if not text:
                if self.transcript.selected is not None:
                    self.transcript.toggle_selected()
                    self._reveal_selected = True
                    self.follow_tail = False
                    self.invalidate()
                return
            accepted = True
            if self.on_submit is not None:
                accepted = self.on_submit(text)
            if accepted is False:
                # Keep the draft so the user does not lose typed text.
                self.input_buffer.text = text
                self.input_buffer.cursor_position = len(text)
                self.invalidate()
                return
            self.input_buffer.append_to_history()
            self.input_buffer.reset()
            # Reset the buffer fires input events; restore auto-selection so the
            # cursor can follow the blocks produced by the new turn.
            self.transcript.selected = None
            self.transcript.auto_select = True
            self.follow_tail = True
            self._reveal_selected = False
            self.scroll_top = max(0, self._total_lines - self._viewport_height)

        # Shift+Up/Down move the selection focus across blocks, fold targets and
        # the input box. Plain Up/Down navigate the submitted input history,
        # except in terminals where the mouse wheel arrives as Up/Down keys:
        # there Up/Down scroll the transcript (so the wheel scrolls) and
        # Ctrl+P/Ctrl+N navigate history.
        @kb.add("s-up", eager=True)
        def _select_prev(event) -> None:
            self._move_selection(-1)

        @kb.add("s-down", eager=True)
        def _select_next(event) -> None:
            self._move_selection(1)

        @kb.add("up", eager=True)
        def _up(event) -> None:
            if self.wheel_as_arrows:
                self.scroll_lines(-1)
            else:
                self.input_buffer.history_backward()

        @kb.add("down", eager=True)
        def _down(event) -> None:
            if self.wheel_as_arrows:
                self.scroll_lines(1)
            else:
                self.input_buffer.history_forward()

        @kb.add("c-p", eager=True)
        def _history_prev(event) -> None:
            self.input_buffer.history_backward()

        @kb.add("c-n", eager=True)
        def _history_next(event) -> None:
            self.input_buffer.history_forward()

        # Handle Windows console mouse events ourselves instead of relying on
        # prompt_toolkit's default binding, which only works for specific
        # Win32 output classes and can fail coordinate lookups. Scroll events
        # always scroll the transcript and never change the selection/focus.
        @kb.add(Keys.WindowsMouseEvent, eager=True)
        def _windows_mouse(event) -> None:
            self._handle_windows_mouse_event(event.data)

        @kb.add("pageup", eager=True)
        def _page_up(event) -> None:
            self.scroll_page(-1)

        @kb.add("pagedown", eager=True)
        def _page_down(event) -> None:
            self.scroll_page(1)

        # Terminals that report the mouse wheel as ScrollUp/ScrollDown keys
        # (e.g. "\x1b[62~" / "\x1b[63~") would otherwise be translated by
        # prompt_toolkit's default bindings into Up/Down key presses, which
        # move the block selection instead of scrolling the transcript.
        @kb.add(Keys.ScrollUp, eager=True)
        def _scroll_up_key(event) -> None:
            self.scroll_lines(-SCROLL_STEP)

        @kb.add(Keys.ScrollDown, eager=True)
        def _scroll_down_key(event) -> None:
            self.scroll_lines(SCROLL_STEP)

        @kb.add("home", filter=empty_input, eager=True)
        def _home(event) -> None:
            self.scroll_to_top()

        @kb.add("end", filter=empty_input, eager=True)
        def _end(event) -> None:
            self.scroll_to_bottom()

        @kb.add("c-home", eager=True)
        def _ctrl_home(event) -> None:
            self.scroll_to_top()

        @kb.add("c-end", eager=True)
        def _ctrl_end(event) -> None:
            self.scroll_to_bottom()

        @kb.add("c-c", eager=True)
        def _interrupt(event) -> None:
            if self.input_buffer.text:
                self.input_buffer.reset()
                return
            if self.on_interrupt is not None:
                self.on_interrupt()

        @kb.add("c-d", filter=empty_input, eager=True)
        def _exit(event) -> None:
            if self.on_exit is not None:
                self.on_exit()
            else:
                self.app.exit()

        return kb

    def _handle_windows_mouse_event(self, data: str) -> None:
        """Handle a prompt_toolkit ``Keys.WindowsMouseEvent`` payload.

        Payload format: ``"<button>;<event_type>;<x>;<y>"``. Scroll events
        always scroll the transcript regardless of cursor coordinates; other
        mouse events are translated to layout coordinates and dispatched to the
        renderer's mouse handler so clicks still work.
        """
        try:
            pieces = data.split(";")
            if len(pieces) < 4:
                return
            button_name = pieces[0]
            event_type_name = pieces[1]
            x = int(pieces[2])
            y = int(pieces[3])
        except (AttributeError, TypeError, ValueError):
            return

        if event_type_name == MouseEventType.SCROLL_UP.value:
            self.scroll_lines(-SCROLL_STEP)
            return
        if event_type_name == MouseEventType.SCROLL_DOWN.value:
            self.scroll_lines(SCROLL_STEP)
            return

        try:
            event_type = MouseEventType(event_type_name)
            button = MouseButton(button_name)
        except ValueError:
            return

        try:
            # Win32Output, Windows10_Output and ConEmuOutput all expose the
            # underlying Win32Output as ``win32_output`` (or are one).
            output = self.app.renderer.output
            win32_output = getattr(output, "win32_output", output)
            get_info = getattr(win32_output, "get_win32_screen_buffer_info", None)
            info = get_info() if get_info is not None else None
            if info is not None:
                rows_above = (
                    info.dwCursorPosition.Y - self.app.renderer._cursor_pos.y
                )
                y -= rows_above
            handlers = self.app.renderer.mouse_handlers.mouse_handlers
            if not (0 <= y < len(handlers)):
                return
            row = handlers[y]
            if not (0 <= x < len(row)):
                return
            handler = row[x]
            handler(
                MouseEvent(
                    position=Point(x=x, y=y),
                    event_type=event_type,
                    button=button,
                    modifiers=frozenset(),
                )
            )
        except Exception:
            # Malformed or out-of-bounds mouse events must never break the UI.
            return

    def _move_selection(self, delta: int) -> None:
        """Move the selection cursor across fold targets and the input box."""
        targets = self.transcript.fold_targets()
        if not targets:
            return
        current = (
            (self.transcript.selected, self.transcript.selected_part)
            if self.transcript.selected is not None
            else None
        )
        new_target: tuple[int, str] | None
        if delta < 0:
            if current is None or current not in targets:
                new_target = targets[-1]
            else:
                pos = targets.index(current)
                new_target = targets[max(0, pos - 1)]
        else:
            if current is None:
                return
            if current not in targets:
                new_target = targets[0]
            else:
                pos = targets.index(current)
                new_target = None if pos >= len(targets) - 1 else targets[pos + 1]

        if new_target is None:
            self.transcript.select(None)
            self._reveal_selected = False
        else:
            self.transcript.select(new_target[0], new_target[1])
            self._reveal_selected = True
            self.follow_tail = False
        self.invalidate()

    def scroll_lines(self, delta: int) -> None:
        """Scroll the transcript by ``delta`` lines (negative = older/up)."""
        max_top = max(0, self._total_lines - self._viewport_height)
        base = max_top if self.follow_tail else self.scroll_top
        new_top = max(0, min(max_top, base + delta))
        self.scroll_top = new_top
        if delta < 0:
            # An explicit scroll up always stops following, even when the
            # transcript fits the viewport or is already at the top. Otherwise
            # output arriving after pressing Enter would snap the view back to
            # the bottom and auto-select new blocks, so the wheel would look
            # like it switches the selection instead of scrolling.
            self.follow_tail = False
            self.transcript.auto_select = False
        else:
            self.follow_tail = new_top >= max_top
            if not self.follow_tail:
                self.transcript.auto_select = False
        # An explicit scroll cancels any pending snap-to-selection.
        self._reveal_selected = False
        self.invalidate()

    def scroll_page(self, direction: int) -> None:
        self.scroll_lines(direction * max(1, self._viewport_height - 1))

    def scroll_to_top(self) -> None:
        self.scroll_lines(-(10**9))

    def scroll_to_bottom(self) -> None:
        self.scroll_lines(10**9)

    def _hint_text(self) -> str:
        selected = self.transcript.selected is not None
        if self.wheel_as_arrows:
            return (
                WHEEL_AS_ARROWS_BLOCK_HINT_TEXT
                if selected
                else WHEEL_AS_ARROWS_INPUT_HINT_TEXT
            )
        return BLOCK_HINT_TEXT if selected else INPUT_HINT_TEXT

    def _status_fragments(self):
        text = ""
        if self.get_status is not None:
            text = self.get_status()
        if not text:
            hint = self._hint_text()
            max_top = max(0, self._total_lines - self._viewport_height)
            if not self.follow_tail and self.scroll_top < max_top:
                first = self.scroll_top + 1
                last = min(
                    self._total_lines,
                    self.scroll_top + self._viewport_height,
                )
                text = (
                    f"↑ lines {first}-{last}/{self._total_lines}  "
                    f"PgUp/PgDn/wheel scroll · End bottom · {hint}"
                )
            else:
                text = hint
        badge = ""
        if self.get_badge is not None:
            try:
                badge = self.get_badge()
            except Exception:
                badge = ""
        if badge:
            text = f"[{badge}] {text}"
        return [("class:status", text)]

    def _make_mouse_handler(self, target: tuple[int, str] | None):
        def handler(event: MouseEvent):
            if event.event_type == MouseEventType.SCROLL_UP:
                self.scroll_lines(-SCROLL_STEP)
                return None
            if event.event_type == MouseEventType.SCROLL_DOWN:
                self.scroll_lines(SCROLL_STEP)
                return None
            if (
                event.event_type == MouseEventType.MOUSE_UP
                and target is not None
                and event.button != MouseButton.NONE
            ):
                index, part = target
                self.transcript.toggle(index, part)
                self._reveal_selected = True
                self.follow_tail = False
                self.invalidate()
                return None
            return NotImplemented

        return handler

    def _render_viewport(self) -> list:
        size = self.app.output.get_size()
        rows = size.rows or 24
        columns = size.columns or 80
        width = max(20, columns - 1)
        height = max(1, rows - 2)

        lines = self.transcript.render_lines(width)
        total = len(lines)
        max_top = max(0, total - height)

        if self.follow_tail:
            self.scroll_top = max_top
        else:
            self.scroll_top = min(self.scroll_top, max_top)

        if self._reveal_selected:
            selected = self.transcript.selected
            if selected is not None:
                key = (selected, self.transcript.selected_part)
                span = self.transcript.target_ranges.get(key)
                if span is None and 0 <= selected < len(self.transcript.block_ranges):
                    span = self.transcript.block_ranges[selected]
                if span is not None:
                    start, end = span
                    block_height = max(1, end - start)
                    if block_height <= height:
                        if start < self.scroll_top:
                            self.scroll_top = start
                        elif end > self.scroll_top + height:
                            self.scroll_top = end - height
                    else:
                        # Tall block: anchor its header at the top so content is visible.
                        self.scroll_top = start
                    self.scroll_top = max(0, min(max_top, self.scroll_top))
            self._reveal_selected = False

        self._total_lines = total
        self._viewport_height = height

        visible = lines[self.scroll_top:self.scroll_top + height]
        targets = self.transcript.line_targets[
            self.scroll_top:self.scroll_top + height
        ]
        while len(visible) < height:
            visible.append([])
            targets.append(None)

        fragments: list = []
        for line_index, (line, target) in enumerate(zip(visible, targets)):
            handler = self._make_mouse_handler(target)
            if line and any(text for _style, text in line):
                for style, text in line:
                    fragments.append((style, text, handler))
            else:
                # Keep empty rows clickable/scrollable for the mouse wheel.
                fragments.append(("", " ", handler))
            if line_index < height - 1:
                fragments.append(("", "\n"))
        return fragments

    def _build_application(self) -> Application:
        output_window = _ScrollableWindow(
            content=FormattedTextControl(
                self._render_viewport,
                focusable=False,
                show_cursor=False,
                get_cursor_position=lambda: Point(0, 0),
            ),
            wrap_lines=False,
            on_scroll=self.scroll_lines,
        )
        status_window = _ScrollableWindow(
            content=FormattedTextControl(self._status_fragments),
            height=1,
            on_scroll=self.scroll_lines,
        )
        input_window = _ScrollableWindow(
            content=_InputBufferControl(
                buffer=self.input_buffer,
                focusable=True,
                on_click=self._select_input,
            ),
            height=1,
            get_line_prefix=lambda *_: [("class:prompt", self.prompt_prefix)],
            on_scroll=self.scroll_lines,
            style=lambda: (
                "class:input-selected"
                if self.transcript.selected is None
                else ""
            ),
        )
        layout = Layout(
            HSplit([output_window, status_window, input_window]),
            focused_element=input_window,
        )
        return Application(
            layout=layout,
            key_bindings=self._kb,
            style=STYLE,
            full_screen=True,
            mouse_support=True,
            erase_when_done=False,
        )

    def invalidate(self) -> None:
        try:
            self.app.invalidate()
        except Exception:
            pass

    async def _spinner_loop(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            status = ""
            if self.get_status is not None:
                try:
                    status = self.get_status()
                except Exception:
                    status = ""
            if status:
                self.invalidate()

    def exit(self) -> None:
        self.app.exit()

    def _windows_console_mouse_mode(self):
        """Return ``(apply, restore)`` callbacks for Windows console mouse mode.

        prompt_toolkit clears ``ENABLE_QUICK_EDIT_MODE`` without setting
        ``ENABLE_EXTENDED_FLAGS``, which some Windows builds ignore. When
        QuickEdit stays enabled the console consumes wheel events to scroll its
        own buffer and the application never receives them. The mode is read
        before the app starts so ``restore`` can put QuickEdit back exactly as
        the user had it.
        """
        if sys.platform != "win32":
            return None
        reader = getattr(self.app.input, "console_input_reader", None)
        handle = getattr(reader, "handle", None)
        if handle is None:
            return None
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            get_mode = kernel32.GetConsoleMode
            get_mode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            get_mode.restype = wintypes.BOOL
            set_mode = kernel32.SetConsoleMode
            set_mode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            set_mode.restype = wintypes.BOOL
        except Exception:
            return None

        if hasattr(handle, "value"):
            handle = handle.value
        mode = wintypes.DWORD()
        if not get_mode(handle, ctypes.byref(mode)):
            return None
        base = mode.value

        def apply() -> None:
            current = wintypes.DWORD()
            if not get_mode(handle, ctypes.byref(current)):
                return
            wanted = (
                current.value | _ENABLE_MOUSE_INPUT | _ENABLE_EXTENDED_FLAGS
            ) & ~_ENABLE_QUICK_EDIT_MODE
            if wanted != current.value:
                set_mode(handle, wanted)

        def restore() -> None:
            current = wintypes.DWORD()
            if not get_mode(handle, ctypes.byref(current)):
                return
            value = current.value & ~(
                _ENABLE_MOUSE_INPUT | _ENABLE_QUICK_EDIT_MODE
            )
            value |= base & (
                _ENABLE_MOUSE_INPUT
                | _ENABLE_QUICK_EDIT_MODE
                | _ENABLE_EXTENDED_FLAGS
            )
            set_mode(handle, value)

        return apply, restore

    async def run_async(self):
        mouse_mode = self._windows_console_mouse_mode()
        spinner = asyncio.create_task(self._spinner_loop())
        run_task = asyncio.create_task(self.app.run_async())
        try:
            if mouse_mode is not None:
                # prompt_toolkit's renderer enables mouse support during the
                # first render; wait for that before adding extended flags.
                apply_mouse, _restore_mouse = mouse_mode
                for _ in range(100):
                    if run_task.done() or getattr(
                        self.app.renderer, "_mouse_support_enabled", False
                    ):
                        break
                    await asyncio.sleep(0.02)
                if not run_task.done():
                    apply_mouse()
            return await run_task
        finally:
            if not run_task.done():
                run_task.cancel()
                await asyncio.gather(run_task, return_exceptions=True)
            spinner.cancel()
            with suppress(asyncio.CancelledError):
                await spinner
            if mouse_mode is not None:
                with suppress(Exception):
                    mouse_mode[1]()


def spinner_frame() -> str:
    frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    return frames[int(time.time() * 10) % len(frames)]
