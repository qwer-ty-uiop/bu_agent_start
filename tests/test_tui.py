"""Tests for the collapsible CLI transcript view and key bindings."""

import asyncio
import ctypes
import io
from contextlib import suppress
from types import SimpleNamespace

from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.win32 import Win32Output
from prompt_toolkit.utils import get_cwidth
from rich.console import Console

from bu_agent_sdk.agent import (
    FinalResponseEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from cli.app import BuAgentCLI
from cli.tui import TranscriptUI, TranscriptView


def _find_handler(ui: TranscriptUI, name: str):
    for binding in ui._kb.bindings:
        if binding.handler.__name__ == name:
            return binding.handler
    raise AssertionError(f"binding {name} not found")


def _fragments_text(fragments) -> str:
    return "".join(fragment[1] for fragment in fragments)


def test_thinking_and_tool_blocks_collapsed_by_default():
    view = TranscriptView()
    view.add_thinking("secret chain of thought")
    view.add_tool_call("call-1", 1, "bash", '{"cmd": "ls"}')
    view.set_tool_result("call-1", "file1\nfile2", False)

    text = _fragments_text(view.render(width=120))
    assert "▸ Thinking" in text
    assert "secret chain of thought" not in text
    assert "▸ Step 1: bash" in text
    assert '{"cmd": "ls"}' not in text
    assert "file1" not in text
    assert view.blocks[0].collapsed is True
    assert view.blocks[1].collapsed is True
    assert view.blocks[1].result_collapsed is True


def test_toggle_expands_and_collapses_block():
    view = TranscriptView()
    index = view.add_thinking("secret chain of thought")

    view.toggle(index)
    assert view.blocks[index].collapsed is False
    expanded = _fragments_text(view.render(width=120))
    assert "▾ Thinking" in expanded
    assert "secret chain of thought" in expanded

    view.toggle(index)
    assert view.blocks[index].collapsed is True
    assert "secret chain of thought" not in _fragments_text(view.render(width=120))


def test_tool_block_expands_in_two_steps():
    view = TranscriptView()
    index = view.add_tool_call("call-1", 2, "read", '{"path": "a.py"}')
    view.set_tool_result("call-1", "print('hi')", False)

    # First toggle reveals the run details (args) but keeps the result folded.
    view.toggle(index)
    text = _fragments_text(view.render(width=120))
    assert "▾ Step 2: read" in text
    assert 'Args: {"path": "a.py"}' in text
    assert "▸ Result · ok · 11 chars" in text
    assert "print('hi')" not in text
    assert view.blocks[index].result_collapsed is True

    # Second toggle on the result reveals the result body.
    view.toggle(index, "result")
    text = _fragments_text(view.render(width=120))
    assert "▾ Result · ok · 11 chars" in text
    assert "print('hi')" in text
    assert view.blocks[index].result_collapsed is False

    # Collapsing the block resets the result back to folded.
    view.toggle(index)
    assert view.blocks[index].collapsed is True
    assert view.blocks[index].result_collapsed is True
    assert "print('hi')" not in _fragments_text(view.render(width=120))


def test_tool_result_target_only_listed_when_block_expanded():
    view = TranscriptView()
    index = view.add_tool_call("call-1", 1, "bash", '{"cmd": "ls"}')
    assert view.fold_targets() == [(index, "block")]

    # A running tool has no result section yet.
    view.toggle(index)
    assert view.fold_targets() == [(index, "block")]

    view.set_tool_result("call-1", "ok", False)
    assert view.fold_targets() == [(index, "block"), (index, "result")]

    view.toggle(index, "result")
    assert view.fold_targets() == [(index, "block"), (index, "result")]

    view.toggle(index)
    assert view.fold_targets() == [(index, "block")]


def test_tool_result_stays_folded_when_expanding_block():
    view = TranscriptView()
    index = view.add_tool_call("call-1", 1, "bash", '{"cmd": "ls"}')
    view.set_tool_result("call-1", "a\nb", False)

    view.select(index, "block")
    view.toggle_selected()
    assert view.blocks[index].collapsed is False
    assert view.blocks[index].result_collapsed is True

    # The result header becomes selectable and Enter toggles the result only.
    view.move_selection(1)
    assert (view.selected, view.selected_part) == (index, "result")
    view.toggle_selected()
    assert view.blocks[index].collapsed is False
    assert view.blocks[index].result_collapsed is False
    assert "a" in _fragments_text(view.render(width=120))


def test_click_on_result_header_toggles_result_only():
    view = TranscriptView()
    index = view.add_tool_call("call-1", 1, "bash", '{"cmd": "ls"}')
    view.set_tool_result("call-1", "result-body", False)
    view.toggle(index)

    fragments = view.render(width=120)
    lines = _fragments_text(fragments).split("\n")
    result_line = next(i for i, line in enumerate(lines) if "Result ·" in line)
    handler = None
    for fragment in fragments:
        if len(fragment) == 3 and "Result ·" in fragment[1]:
            handler = fragment[2]
            break
    assert handler is not None
    event = MouseEvent(
        position=Point(x=0, y=result_line),
        event_type=MouseEventType.MOUSE_UP,
        button=MouseButton.LEFT,
        modifiers=frozenset(),
    )
    assert handler(event) is None
    assert view.blocks[index].collapsed is False
    assert view.blocks[index].result_collapsed is False
    assert view.blocks[index].body == "result-body"


def test_mouse_click_toggles_block():
    view = TranscriptView()
    index = view.add_thinking("hello")
    fragments = view.render(width=120)
    handlers = [f[2] for f in fragments if len(f) == 3 and f[1].strip()]
    assert handlers, "collapsible header should carry a mouse handler"

    event = MouseEvent(
        position=Point(x=0, y=0),
        event_type=MouseEventType.MOUSE_UP,
        button=MouseButton.LEFT,
        modifiers=frozenset(),
    )
    assert handlers[0](event) is None
    assert view.blocks[index].collapsed is False
    assert handlers[0](event) is None
    assert view.blocks[index].collapsed is True


def test_move_selection_only_visits_collapsible_blocks():
    view = TranscriptView()
    view.add_system("system")
    first = view.add_thinking("one")
    view.add_assistant("answer")
    second = view.add_tool_call("c1", 1, "bash", "{}")

    view.selected = None
    view.move_selection(1)
    assert view.selected == first
    view.move_selection(1)
    assert view.selected == second
    view.move_selection(1)
    assert view.selected == second
    view.move_selection(-1)
    assert view.selected == first
    view.move_selection(-1)
    assert view.selected == first

    view.selected = None
    view.move_selection(-1)
    assert view.selected == second


def test_auto_select_does_not_steal_manual_selection():
    view = TranscriptView()
    first = view.add_thinking("one")
    assert view.selected == first
    view.move_selection(-1)
    view.select(first)
    view.add_thinking("two")
    assert view.selected == first

    # A new user turn drops the selected block, but does not re-enable
    # auto-selection on its own (the TUI enables it on submit). This keeps a
    # user's explicit scroll-up choice intact when output streams in.
    view.add_user("hello")
    assert view.selected is None
    newest = view.add_tool_call("c1", 1, "bash", "{}")
    assert view.selected is None

    view.auto_select = True
    newest = view.add_tool_call("c2", 2, "bash", "{}")
    assert view.selected == newest


def test_toggle_selected_defaults_to_last_collapsible():
    view = TranscriptView()
    view.add_thinking("one")
    last = view.add_thinking("two")
    view.toggle_selected()
    assert view.blocks[last].collapsed is False
    assert view.blocks[last - 1].collapsed is True


def test_render_plain_respects_collapsed_state():
    view = TranscriptView()
    index = view.add_thinking("hidden")
    view.add_tool_call("c1", 1, "bash", '{"cmd": "pwd"}')
    view.set_tool_result("c1", "/tmp", False)

    collapsed = view.render_plain()
    assert "▸ Thinking" in collapsed
    assert "hidden" not in collapsed
    assert "▸ Step 1: bash" in collapsed
    assert "/tmp" not in collapsed

    view.toggle(index)
    expanded = view.render_plain()
    assert "▾ Thinking" in expanded
    assert "  │ hidden" in expanded


def test_enter_toggles_when_input_empty_and_submits_when_not():
    view = TranscriptView()
    index = view.add_thinking("abc")
    submitted: list[str] = []
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view, on_submit=submitted.append)
        submit = _find_handler(ui, "_submit")

        submit(None)
        assert view.blocks[index].collapsed is False
        assert submitted == []

        ui.input_buffer.text = "hello"
        submit(None)
        assert submitted == ["hello"]
        assert ui.input_buffer.text == ""
        assert view.blocks[index].collapsed is False


def test_ctrl_c_clears_input_then_interrupts():
    view = TranscriptView()
    interrupted: list[int] = []
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view, on_interrupt=lambda: interrupted.append(1))
        interrupt = _find_handler(ui, "_interrupt")

        ui.input_buffer.text = "draft"
        interrupt(None)
        assert ui.input_buffer.text == ""
        assert interrupted == []

        interrupt(None)
        assert interrupted == [1]


def test_ctrl_d_invokes_exit_callback():
    view = TranscriptView()
    exited: list[int] = []
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view, on_exit=lambda: exited.append(1))
        exit_handler = _find_handler(ui, "_exit")
        exit_handler(None)
        assert exited == [1]


def test_pipe_input_key_interaction():
    async def scenario() -> None:
        view = TranscriptView()
        index = view.add_thinking("abc")
        submitted: list[str] = []
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view, on_submit=submitted.append)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.05)
                pipe_input.send_text("\r")
                await asyncio.sleep(0.05)
                assert view.blocks[index].collapsed is False

                pipe_input.send_text("hi\r")
                await asyncio.sleep(0.05)
                assert submitted == ["hi"]
                assert ui.input_buffer.text == ""

                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


class _FakeStream:
    def __init__(self) -> None:
        self._events = [
            ThinkingEvent(content="let me think"),
            ToolCallEvent(tool_call_id="c1", tool="bash", args={"cmd": "ls"}),
            ToolResultEvent(
                tool_call_id="c1", tool="bash", result="a.py\nb.py", is_error=False
            ),
            TextEvent(content="Done."),
            FinalResponseEvent(content="Done."),
        ]
        self._iterator = iter(self._events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    async def aclose(self) -> None:
        return None


class _FakeAgent:
    def __init__(self) -> None:
        self.messages = [object()]
        self.tools = [SimpleNamespace(name="bash")]
        self.llm = SimpleNamespace(model="fake-model")
        self.token_cost = SimpleNamespace(usage_history=[])
        self.system_prompt = None

    def query_stream(self, _text: str) -> _FakeStream:
        return _FakeStream()


def test_run_agent_populates_collapsed_blocks():
    cli = BuAgentCLI(
        agent=_FakeAgent(),
        context=SimpleNamespace(
            working_dir="F:/tmp",
            root_dir="F:/tmp",
            conversation_id="conv-test-tui",
        ),
    )
    buffer = io.StringIO()
    cli._console = Console(file=buffer, width=100, force_terminal=False)

    asyncio.run(cli._run_agent("hello"))

    blocks = cli._transcript.blocks
    kinds = [block.kind for block in blocks]
    assert kinds == ["user", "thinking", "tool", "assistant"]
    assert blocks[0].body == "hello"
    assert blocks[1].collapsed is True
    assert blocks[1].body == "let me think"
    assert blocks[2].collapsed is True
    assert blocks[2].body == "a.py\nb.py"
    assert blocks[2].meta == "ok · 9 chars"
    assert blocks[3].body == "Done."
    assert blocks[3].meta == ""

    output = buffer.getvalue()
    assert "▸ Thinking" in output
    assert "▸ Step 1: bash" in output
    assert "let me think" not in output
    assert "a.py" not in output
    assert "Done." in output


def _long_view() -> TranscriptView:
    view = TranscriptView()
    for i in range(30):
        view.add_tool_call(f"c{i}", i + 1, "bash", '{"cmd": "echo hi"}')
        view.set_tool_result(f"c{i}", "line\n" * 5, False)
    return view


def _mouse_event(event_type: MouseEventType) -> MouseEvent:
    return MouseEvent(
        position=Point(x=0, y=0),
        event_type=event_type,
        button=MouseButton.NONE,
        modifiers=frozenset(),
    )


def test_viewport_scrolls_and_reveals_selected_block():
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        total = ui._total_lines
        height = ui._viewport_height
        assert total > height
        # Start at the top so the welcome panel is visible on short terminals.
        assert ui.follow_tail is False
        assert ui.scroll_top == 0

        ui.scroll_to_bottom()
        assert ui.follow_tail is True
        assert ui.scroll_top == total - height

        ui.scroll_page(-1)
        assert ui.scroll_top == 0
        assert ui.follow_tail is False

        ui.scroll_to_bottom()
        assert ui.follow_tail is True
        assert ui.scroll_top == total - height

        # Selecting a block above the viewport scrolls it into view.
        view.select(0)
        ui._reveal_selected = True
        ui.follow_tail = False
        ui._render_viewport()
        start, _end = view.block_ranges[0]
        assert ui.scroll_top <= start < ui.scroll_top + ui._viewport_height
        assert ui.follow_tail is False


def test_mouse_wheel_scrolls_viewport():
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        ui.scroll_to_bottom()
        ui._render_viewport()
        bottom = ui.scroll_top
        assert bottom > 0
        fragments = ui._render_viewport()
        handler = next(
            fragment[2]
            for fragment in fragments
            if len(fragment) == 3 and fragment[1].strip()
        )

        assert handler(_mouse_event(MouseEventType.SCROLL_UP)) is None
        ui._render_viewport()
        assert ui.scroll_top < bottom
        assert ui.follow_tail is False

        assert handler(_mouse_event(MouseEventType.SCROLL_DOWN)) is None
        ui._render_viewport()
        assert ui.scroll_top == bottom
        assert ui.follow_tail is True


def test_pageup_pagedown_bindings_scroll():
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        total = ui._total_lines
        height = ui._viewport_height
        bottom = total - height
        page_up = _find_handler(ui, "_page_up")
        page_down = _find_handler(ui, "_page_down")

        page_up(None)
        assert ui.scroll_top == 0

        page_down(None)
        assert ui.scroll_top == bottom
        assert ui.follow_tail is True

        page_up(None)
        assert ui.scroll_top == 0
        assert ui.follow_tail is False

        page_down(None)
        assert ui.scroll_top == bottom
        assert ui.follow_tail is True


def test_up_down_keys_reveal_selected_block():
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        select_prev = _find_handler(ui, "_select_prev")
        select_next = _find_handler(ui, "_select_next")

        for _ in range(40):
            select_prev(None)
        assert view.selected == 0
        ui._render_viewport()
        start, _end = view.block_ranges[0]
        assert ui.scroll_top <= start < ui.scroll_top + ui._viewport_height

        select_next(None)
        assert view.selected == 1
        ui._render_viewport()
        start, _end = view.block_ranges[1]
        assert ui.scroll_top <= start < ui.scroll_top + ui._viewport_height


def test_pipe_input_mouse_wheel_scrolls():
    async def scenario() -> None:
        view = _long_view()
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                ui.scroll_to_bottom()
                await asyncio.sleep(0.1)
                bottom = ui.scroll_top
                assert bottom > 0

                pipe_input.send_text("\x1b[<64;1;1M")  # SGR wheel up
                await asyncio.sleep(0.1)
                assert ui.scroll_top < bottom
                assert ui.follow_tail is False

                pipe_input.send_text("\x1b[<65;1;1M")  # SGR wheel down
                await asyncio.sleep(0.1)
                assert ui.scroll_top == bottom
                assert ui.follow_tail is True

                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


class _FakeWin32Output(Win32Output):
    """Minimal Win32Output stand-in with configurable console cursor row."""

    def __init__(self, cursor_y: int = 100, rows: int = 40, columns: int = 80):
        object.__setattr__(self, "_dummy", DummyOutput())
        object.__setattr__(self, "_cursor_y", cursor_y)
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_columns", columns)

    def __getattribute__(self, name):
        if name in (
            "_dummy",
            "_cursor_y",
            "_rows",
            "_columns",
            "__class__",
            "__dict__",
            "get_size",
            "get_win32_screen_buffer_info",
            "get_default_color_depth",
        ):
            return object.__getattribute__(self, name)
        dummy = object.__getattribute__(self, "_dummy")
        if hasattr(dummy, name):
            return getattr(dummy, name)
        return object.__getattribute__(self, name)

    def get_size(self):
        return Size(
            rows=object.__getattribute__(self, "_rows"),
            columns=object.__getattribute__(self, "_columns"),
        )

    def get_default_color_depth(self):
        return object.__getattribute__(self, "_dummy").get_default_color_depth()

    def get_win32_screen_buffer_info(self):
        cursor_y = object.__getattribute__(self, "_cursor_y")
        rows = object.__getattribute__(self, "_rows")
        columns = object.__getattribute__(self, "_columns")
        return SimpleNamespace(
            dwCursorPosition=SimpleNamespace(X=0, Y=cursor_y),
            srWindow=SimpleNamespace(
                Top=0, Left=0, Right=columns - 1, Bottom=rows - 1
            ),
            dwSize=SimpleNamespace(X=columns, Y=200),
            wAttributes=15,
        )


def _send_windows_mouse(pipe_input, payload: str) -> None:
    pipe_input._buffer.append(KeyPress(Keys.WindowsMouseEvent, payload))
    ctypes.windll.kernel32.SetEvent(pipe_input._event)


def test_handle_windows_mouse_event_scrolls_and_ignores_bad_payloads():
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        ui.scroll_to_bottom()
        ui._render_viewport()
        bottom = ui.scroll_top
        view.select(5)
        collapsed = [block.collapsed for block in view.blocks]
        # Pipe input has no console handle; the helper must fail gracefully.
        assert ui._windows_console_mouse_mode() is None

        # Scroll events never depend on coordinates and never change selection.
        ui._handle_windows_mouse_event("NONE;SCROLL_UP;9999;9999")
        assert ui.scroll_top < bottom
        assert ui.follow_tail is False
        assert view.selected == 5
        assert [block.collapsed for block in view.blocks] == collapsed

        ui._handle_windows_mouse_event("NONE;SCROLL_DOWN;0;0")
        assert ui.scroll_top == bottom
        assert ui.follow_tail is True
        assert view.selected == 5
        assert [block.collapsed for block in view.blocks] == collapsed

        # Malformed or out-of-range payloads are ignored without raising.
        for payload in (
            "",
            "NONE",
            "NONE;SCROLL_UP",
            "NONE;SCROLL_UP;not-a-number;1",
            "NONE;MOUSE_UP;-1;9999",
            "LEFT;NOT_AN_EVENT;0;0",
        ):
            ui._handle_windows_mouse_event(payload)
        assert ui.scroll_top == bottom
        assert view.selected == 5
        assert [block.collapsed for block in view.blocks] == collapsed


def test_windows_mouse_wheel_scrolls_without_changing_selection_or_focus():
    async def scenario() -> None:
        view = _long_view()
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                view.select(5)
                ui.scroll_to_bottom()
                await asyncio.sleep(0.1)
                bottom = ui.scroll_top
                assert bottom > 0
                collapsed = [block.collapsed for block in view.blocks]
                rows = ui.app.output.get_size().rows

                # Wheel over the transcript scrolls the page, keeps selection.
                _send_windows_mouse(pipe_input, "NONE;SCROLL_UP;5;5")
                await asyncio.sleep(0.1)
                assert ui.scroll_top < bottom
                assert ui.follow_tail is False
                assert view.selected == 5
                assert view.selected_part == "block"
                assert [block.collapsed for block in view.blocks] == collapsed

                _send_windows_mouse(pipe_input, "NONE;SCROLL_DOWN;5;5")
                await asyncio.sleep(0.1)
                assert ui.scroll_top == bottom
                assert ui.follow_tail is True
                assert view.selected == 5

                # Wheel over the input line or status line still only scrolls;
                # it must not move focus or toggle blocks.
                for y in (0, rows - 2, rows - 1):
                    _send_windows_mouse(pipe_input, f"NONE;SCROLL_UP;0;{y}")
                    await asyncio.sleep(0.1)
                    assert ui.scroll_top < bottom
                    assert view.selected == 5
                    assert [block.collapsed for block in view.blocks] == collapsed
                    assert ui.app.layout.current_buffer is ui.input_buffer
                    assert ui.input_buffer.text == ""
                    ui.scroll_to_bottom()
                    await asyncio.sleep(0.1)

                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_wheel_up_after_submit_stops_follow_before_output_overflows():
    """Pressing Enter then wheeling up must keep the view and selection stable.

    Right after submitting, the transcript often fits the viewport, so the
    wheel-up used to be a no-op that left follow_tail/auto_select enabled. When
    the new turn's blocks arrived they snapped the view to the bottom and kept
    auto-selecting the newest block, which looked like the wheel was switching
    the selected fold block.
    """

    async def scenario() -> None:
        view = TranscriptView()
        view.add_system("welcome")
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view, on_submit=lambda _text: True)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                ui._render_viewport()
                # The content fits on screen at submit time.
                assert ui._total_lines <= ui._viewport_height
                assert ui.follow_tail is False

                pipe_input.send_text("hi")
                await asyncio.sleep(0.05)
                pipe_input.send_text("\r")
                await asyncio.sleep(0.1)
                assert ui.input_buffer.text == ""
                assert ui.follow_tail is True
                assert view.auto_select is True

                # Wheel up while there is nothing to scroll yet must still stop
                # following new output and auto-selection.
                _send_windows_mouse(pipe_input, "NONE;SCROLL_UP;1;1")
                await asyncio.sleep(0.1)
                assert ui.follow_tail is False
                assert view.auto_select is False
                assert view.selected is None

                # The turn's blocks stream in and overflow the viewport.
                view.add_user("hi")
                for i in range(30):
                    view.add_tool_call(f"c{i}", i + 1, "bash", "{}")
                    view.set_tool_result(f"c{i}", "out\n" * 3, False)
                await asyncio.sleep(0.15)
                assert ui._total_lines > ui._viewport_height
                assert ui.follow_tail is False
                assert ui.scroll_top == 0
                assert view.selected is None

                # More wheel ups keep scrolling without changing selection/focus.
                _send_windows_mouse(pipe_input, "NONE;SCROLL_UP;1;1")
                await asyncio.sleep(0.1)
                assert view.selected is None
                assert ui.app.layout.current_buffer is ui.input_buffer

                # Scrolling back to the bottom resumes following, without
                # re-enabling auto-selection.
                ui.scroll_to_bottom()
                await asyncio.sleep(0.1)
                assert ui.follow_tail is True
                assert view.auto_select is False
                view.add_tool_call("c-last", 99, "bash", "{}")
                await asyncio.sleep(0.1)
                assert view.selected is None

                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_windows_mouse_click_translates_win32_coordinates():
    async def scenario() -> None:
        view = _long_view()
        output = _FakeWin32Output(cursor_y=100)
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=output
        ):
            ui = TranscriptUI(view)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                cursor = ui.app.renderer._cursor_pos
                assert cursor.y > 0
                ui.scroll_to_top()
                await asyncio.sleep(0.1)

                # Wheel scrolls even though coordinates use the console buffer.
                _send_windows_mouse(pipe_input, "NONE;SCROLL_DOWN;5;50")
                await asyncio.sleep(0.1)
                assert ui.scroll_top > 0
                ui.scroll_to_top()
                await asyncio.sleep(0.1)

                # A click is translated from console buffer coordinates to the
                # layout row and toggles the block under the cursor.
                target_line = next(
                    i for i, target in enumerate(view.line_targets) if target
                )
                target_index, target_part = view.line_targets[target_line]
                assert target_part == "block"
                block = view.blocks[target_index]
                assert block.collapsed is True
                rows_above = 100 - cursor.y
                layout_y = target_line - ui.scroll_top
                _send_windows_mouse(
                    pipe_input, f"LEFT;MOUSE_UP;0;{layout_y + rows_above}"
                )
                await asyncio.sleep(0.1)
                assert block.collapsed is False
                assert view.selected == target_index

                # A button-less MOUSE_UP must not toggle the block again.
                _send_windows_mouse(
                    pipe_input, f"NONE;MOUSE_UP;0;{layout_y + rows_above}"
                )
                await asyncio.sleep(0.1)
                assert block.collapsed is False

                # A wheel event never toggles even with a non-NONE button.
                _send_windows_mouse(pipe_input, "LEFT;SCROLL_UP;0;0")
                await asyncio.sleep(0.1)
                assert block.collapsed is False
                assert ui.scroll_top >= 0

                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_windows_console_mouse_mode_restores_original_flags(monkeypatch):
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        state = {"mode": 0x0040}  # QuickEdit enabled before the app starts

        class _FakeFn:
            argtypes = None
            restype = None

            def __init__(self, fn):
                self._fn = fn

            def __call__(self, *args):
                return self._fn(*args)

        class _FakeKernel32:
            def __init__(self):
                self.GetConsoleMode = _FakeFn(self._get_mode)
                self.SetConsoleMode = _FakeFn(self._set_mode)

            def _get_mode(self, _handle, ptr):
                ptr._obj.value = state["mode"]
                return 1

            def _set_mode(self, _handle, value):
                state["mode"] = value
                return 1

        monkeypatch.setattr(
            ctypes, "WinDLL", lambda *args, **kwargs: _FakeKernel32()
        )
        ui.app.input = SimpleNamespace(
            console_input_reader=SimpleNamespace(handle=123)
        )

        mode = ui._windows_console_mouse_mode()
        assert mode is not None
        apply, restore = mode

        # Renderer enabled mouse input but QuickEdit clearing was ignored.
        state["mode"] = 0x0040 | 0x0010
        apply()
        assert state["mode"] & 0x0080  # ENABLE_EXTENDED_FLAGS
        assert state["mode"] & 0x0010  # ENABLE_MOUSE_INPUT
        assert not state["mode"] & 0x0040  # QuickEdit disabled

        # On exit the renderer clears mouse input; restore brings QuickEdit back.
        state["mode"] &= ~0x0010
        restore()
        assert state["mode"] & 0x0040
        assert not state["mode"] & 0x0010


def test_wrap_uses_display_width_and_strips_ansi():
    lines = TranscriptView._wrap("中" * 30, width=20)
    assert all(get_cwidth(line) <= 20 for line in lines)
    assert "".join(lines) == "中" * 30

    cleaned = TranscriptView._wrap("\x1b[31mhello\x1b[0m\tworld", width=40)
    assert cleaned == ["hello    world"]


def test_submit_rejected_keeps_draft():
    view = TranscriptView()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view, on_submit=lambda _text: False)
        submit = _find_handler(ui, "_submit")
        ui.input_buffer.text = "draft"
        ui.input_buffer.cursor_position = 5
        submit(None)
        assert ui.input_buffer.text == "draft"
        assert ui.input_buffer.cursor_position == 5


def test_help_plain_preserves_argument_brackets():
    cli = BuAgentCLI(
        agent=_FakeAgent(),
        context=SimpleNamespace(
            working_dir="F:/tmp",
            root_dir="F:/tmp",
            conversation_id="conv-test-help",
        ),
    )
    cli._tui = SimpleNamespace(invalidate=lambda: None)
    cli._print_help()
    help_block = cli._transcript.blocks[-1]
    assert "ls [path]" in help_block.body
    assert "/new [name]" in help_block.body
    assert "[blue]" not in help_block.body


def test_query_stream_error_is_reported_and_status_cleared():
    class FailingAgent(_FakeAgent):
        def query_stream(self, _text: str):
            raise RuntimeError("boom")

    cli = BuAgentCLI(
        agent=FailingAgent(),
        context=SimpleNamespace(
            working_dir="F:/tmp",
            root_dir="F:/tmp",
            conversation_id="conv-test-error",
        ),
    )
    buffer = io.StringIO()
    cli._console = Console(file=buffer, width=100, force_terminal=False)

    asyncio.run(cli._run_agent("hello"))

    assert any(
        block.kind == "error" and "boom" in block.body
        for block in cli._transcript.blocks
    )
    assert cli._status_message == ""


def test_tall_block_expand_reveals_header_at_top():
    view = TranscriptView()
    for i in range(10):
        view.add_tool_call(f"c{i}", i + 1, "bash", "{}")
        view.set_tool_result(f"c{i}", "ok", False)
    tall_index = view.add_tool_call("tall", 11, "bash", "{}")
    view.set_tool_result("tall", "x\n" * 100, False)

    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        view.toggle(tall_index)
        view.toggle(tall_index, "result")
        ui._reveal_selected = True
        ui.follow_tail = False
        fragments = ui._render_viewport()
        result_start, _end = view.target_ranges[(tall_index, "result")]
        assert ui.scroll_top == result_start
        first_line = "".join(fragment[1] for fragment in fragments[:1])
        assert "▾ Result" in first_line


def test_spinner_loop_invalidates_while_status_active():
    async def scenario() -> None:
        view = TranscriptView()
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view, get_status=lambda: "Thinking")
            calls: list[int] = []
            ui.invalidate = lambda: calls.append(1)
            task = asyncio.create_task(ui._spinner_loop())
            try:
                await asyncio.sleep(0.25)
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            assert len(calls) >= 1

    asyncio.run(scenario())


def test_up_down_cycle_includes_input_box():
    view = TranscriptView()
    first = view.add_thinking("one")
    second = view.add_thinking("two")
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        up = _find_handler(ui, "_select_prev")
        down = _find_handler(ui, "_select_next")

        assert view.selected == second
        down(None)
        assert view.selected is None  # input box selected
        down(None)
        assert view.selected is None
        up(None)
        assert view.selected == second
        up(None)
        assert view.selected == first


def test_shift_up_down_moves_focus_and_plain_up_down_navigate_history():
    async def scenario() -> None:
        view = TranscriptView()
        first = view.add_thinking("one")
        second = view.add_thinking("two")
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(
                view, on_submit=lambda _text: True, wheel_as_arrows=False
            )
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                # Plain Up/Down never moves the selection focus.
                pipe_input.send_text("\x1b[A\x1b[B")
                await asyncio.sleep(0.1)
                assert view.selected == second

                # Shift+Up/Down cycle fold targets and the input box.
                pipe_input.send_text("\x1b[1;2B")
                await asyncio.sleep(0.1)
                assert view.selected is None  # input box
                pipe_input.send_text("\x1b[1;2A")
                await asyncio.sleep(0.1)
                assert view.selected == second
                pipe_input.send_text("\x1b[1;2A")
                await asyncio.sleep(0.1)
                assert view.selected == first

                # Submitted entries are recorded in the input history.
                for text in ("first", "second"):
                    pipe_input.send_text(text)
                    await asyncio.sleep(0.05)
                    pipe_input.send_text("\r")
                    await asyncio.sleep(0.05)
                assert ui.input_buffer.text == ""

                # Selecting a block and pressing Up recalls the last input and
                # returns focus to the input box.
                pipe_input.send_text("\x1b[1;2A")
                await asyncio.sleep(0.05)
                assert view.selected is not None
                pipe_input.send_text("\x1b[A")
                await asyncio.sleep(0.05)
                assert view.selected is None
                assert ui.input_buffer.text == "second"

                pipe_input.send_text("\x1b[A")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "first"
                pipe_input.send_text("\x1b[B")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "second"
                pipe_input.send_text("\x1b[B")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == ""

                # A typed draft is preserved when browsing back and forth.
                pipe_input.send_text("draft")
                await asyncio.sleep(0.05)
                pipe_input.send_text("\x1b[A")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "second"
                pipe_input.send_text("\x1b[B")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "draft"

                ui.input_buffer.reset()
                await asyncio.sleep(0.05)
                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_typing_moves_selection_back_to_input_box():
    view = TranscriptView()
    index = view.add_thinking("x")
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        assert view.selected == index
        ui.input_buffer.insert_text("hi")
        assert view.selected is None


def test_enter_only_toggles_when_block_selected():
    view = TranscriptView()
    index = view.add_thinking("x")
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        submit = _find_handler(ui, "_submit")

        view.select(None)
        submit(None)
        assert view.blocks[index].collapsed is True

        view.select(index)
        submit(None)
        assert view.blocks[index].collapsed is False


def test_welcome_panel_renders_bordered_box():
    cli = BuAgentCLI(
        agent=_FakeAgent(),
        context=SimpleNamespace(
            working_dir="F:/tmp",
            root_dir="F:/tmp",
            conversation_id="conv-test-welcome",
        ),
    )
    cli._tui = SimpleNamespace(invalidate=lambda: None)
    cli._print_welcome()

    first_block = cli._transcript.blocks[0]
    assert first_block.kind == "panel"
    assert first_block.title == "Welcome"

    lines = cli._transcript.render_lines(width=60)
    start, end = cli._transcript.block_ranges[0]
    panel_lines = lines[start:end]
    top = "".join(text for _style, text in panel_lines[0])
    assert top.startswith("╭─ Welcome ")
    assert top.endswith("╮")
    assert get_cwidth(top) == 60
    assert all(
        get_cwidth("".join(text for _style, text in line)) == 60
        for line in panel_lines
    )
    assert "BU Agent CLI" in "".join(text for _style, text in panel_lines[1])


def test_mouse_wheel_after_expand_scrolls_instead_of_moving_selection():
    view = _long_view()
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        ui.scroll_to_top()
        ui._render_viewport()
        top = ui.scroll_top
        assert top == 0

        # Click the first block header to expand it.
        fragments = ui._render_viewport()
        header_handler = next(
            fragment[2]
            for fragment in fragments
            if len(fragment) == 3 and "Step 1: bash" in fragment[1]
        )
        click = MouseEvent(
            position=Point(x=0, y=0),
            event_type=MouseEventType.MOUSE_UP,
            button=MouseButton.LEFT,
            modifiers=frozenset(),
        )
        assert header_handler(click) is None
        assert view.blocks[0].collapsed is False
        assert view.selected == 0
        assert view.selected_part == "block"

        # Wheel scrolling must move the viewport, not the selection cursor.
        wheel_handler = header_handler
        assert wheel_handler(_mouse_event(MouseEventType.SCROLL_DOWN)) is None
        ui._render_viewport()
        assert ui.scroll_top > top
        assert view.selected == 0
        assert view.selected_part == "block"
        assert view.blocks[0].collapsed is False

        moved = ui.scroll_top
        assert wheel_handler(_mouse_event(MouseEventType.SCROLL_UP)) is None
        ui._render_viewport()
        assert ui.scroll_top < moved
        assert view.selected == 0


def test_wheel_as_scroll_keys_scrolls_instead_of_selecting():
    async def scenario() -> None:
        view = _long_view()
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                ui.scroll_to_top()
                await asyncio.sleep(0.1)
                view.select(0)
                await asyncio.sleep(0.05)
                selected_before = (view.selected, view.selected_part)

                pipe_input.send_text("\x1b[63~")  # ScrollDown key
                await asyncio.sleep(0.1)
                assert ui.scroll_top > 0
                assert (view.selected, view.selected_part) == selected_before

                moved = ui.scroll_top
                pipe_input.send_text("\x1b[62~")  # ScrollUp key
                await asyncio.sleep(0.1)
                assert ui.scroll_top < moved
                assert (view.selected, view.selected_part) == selected_before

                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_wheel_as_arrows_scrolls_and_keeps_input_and_history():
    """In ConPTY terminals the wheel arrives as Up/Down arrow keys.

    Up/Down must scroll the transcript (so the wheel scrolls) without
    touching the input draft or selection, while Ctrl+P/Ctrl+N still navigate
    the submitted history.
    """

    async def scenario() -> None:
        view = _long_view()
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(
                view, on_submit=lambda _text: True, wheel_as_arrows=True
            )
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                for text in ("first", "second"):
                    pipe_input.send_text(text)
                    await asyncio.sleep(0.05)
                    pipe_input.send_text("\r")
                    await asyncio.sleep(0.05)
                assert ui.input_buffer.text == ""

                pipe_input.send_text("draft")
                await asyncio.sleep(0.05)
                ui.scroll_to_bottom()
                await asyncio.sleep(0.1)
                bottom = ui.scroll_top
                assert bottom > 0

                # Wheel up/down = Up/Down arrow keys: scroll, keep the draft.
                pipe_input.send_text("\x1b[A")
                await asyncio.sleep(0.1)
                assert ui.scroll_top < bottom
                assert ui.input_buffer.text == "draft"
                assert ui.input_buffer.cursor_position == len("draft")

                moved = ui.scroll_top
                pipe_input.send_text("\x1b[B")
                await asyncio.sleep(0.1)
                assert ui.scroll_top > moved
                assert ui.input_buffer.text == "draft"

                # Ctrl+P/Ctrl+N still browse the submitted history.
                pipe_input.send_text("\x10")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "second"
                pipe_input.send_text("\x10")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "first"
                pipe_input.send_text("\x0e")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "second"
                pipe_input.send_text("\x0e")
                await asyncio.sleep(0.05)
                assert ui.input_buffer.text == "draft"

                hint = _fragments_text(ui._status_fragments())
                assert "Ctrl+P/N: history" in hint

                ui.input_buffer.reset()
                await asyncio.sleep(0.05)
                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_mouse_wheel_does_not_change_input_text():
    async def scenario() -> None:
        view = _long_view()
        with create_pipe_input() as pipe_input, create_app_session(
            input=pipe_input, output=DummyOutput()
        ):
            ui = TranscriptUI(view, wheel_as_arrows=False)
            task = asyncio.create_task(ui.run_async())
            try:
                await asyncio.sleep(0.1)
                pipe_input.send_text("draft")
                await asyncio.sleep(0.05)
                ui.scroll_to_bottom()
                await asyncio.sleep(0.1)
                bottom = ui.scroll_top
                assert bottom > 0

                pipe_input.send_text("\x1b[<64;1;1M")  # SGR wheel up
                await asyncio.sleep(0.1)
                assert ui.scroll_top < bottom
                assert ui.input_buffer.text == "draft"
                assert ui.input_buffer.cursor_position == len("draft")

                pipe_input.send_text("\x1b[<65;1;1M")  # SGR wheel down
                await asyncio.sleep(0.1)
                assert ui.scroll_top == bottom
                assert ui.input_buffer.text == "draft"

                ui.input_buffer.reset()
                await asyncio.sleep(0.05)
                pipe_input.send_text("\x04")
                await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_mouse_up_without_button_does_not_toggle():
    view = TranscriptView()
    index = view.add_thinking("hello")
    fragments = view.render(width=120)
    handler = next(
        fragment[2]
        for fragment in fragments
        if len(fragment) == 3 and "Thinking" in fragment[1]
    )
    event = MouseEvent(
        position=Point(x=0, y=0),
        event_type=MouseEventType.MOUSE_UP,
        button=MouseButton.NONE,
        modifiers=frozenset(),
    )
    assert handler(event) is NotImplemented
    assert view.blocks[index].collapsed is True


def test_up_down_visits_result_target_after_expanding_tool():
    view = TranscriptView()
    first = view.add_tool_call("c1", 1, "bash", "{}")
    view.set_tool_result("c1", "ok", False)
    second = view.add_thinking("next")
    view.toggle(first)
    with create_pipe_input() as pipe_input, create_app_session(
        input=pipe_input, output=DummyOutput()
    ):
        ui = TranscriptUI(view)
        ui._render_viewport()
        down = _find_handler(ui, "_select_next")
        up = _find_handler(ui, "_select_prev")

        view.select(first, "block")
        down(None)
        assert (view.selected, view.selected_part) == (first, "result")
        down(None)
        assert (view.selected, view.selected_part) == (second, "block")
        down(None)
        assert view.selected is None  # input box
        up(None)
        assert (view.selected, view.selected_part) == (second, "block")
        up(None)
        assert (view.selected, view.selected_part) == (first, "result")
        up(None)
        assert (view.selected, view.selected_part) == (first, "block")
