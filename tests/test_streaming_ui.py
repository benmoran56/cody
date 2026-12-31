import pytest

pytest.importorskip("curses", reason="curses/_curses not available in this environment")

from cody.ui.base import UIEvent
from cody.ui.tui import TuiUI


def test_tui_delta_handles_newlines():
    ui = TuiUI(model="m", base_url="u", cwd=".")
    ui._append_assistant_delta("Hello\n- one\n- two")
    lines = [(line.text, line.role) for line in ui.state.lines]
    assert lines == [
        ("Hello", "assistant_stream"),
        ("- one", "assistant_stream"),
        ("- two", "assistant_stream"),
    ]

    ui._finalize_assistant_message("Hello\n- one\n- two")
    lines = [(line.text, line.role, line.markdown) for line in ui.state.lines]
    assert ("Hello\n- one\n- two", "assistant", True) in lines
    assert not any(role == "assistant_stream" for _, role, _ in lines)


def test_tool_call_puts_streamed_text_blocks_on_separate_lines():
    ui = TuiUI(model="m", base_url="u", cwd=".")
    ui._append_assistant_delta("first block")
    ui._apply_event(UIEvent("tool_call", {"name": "file_read", "arguments": "{}", "id": "c1"}))
    ui._append_assistant_delta("second block")

    lines = [(line.text, line.role) for line in ui.state.lines]
    assert lines == [
        ("first block", "assistant"),
        ("second block", "assistant_stream"),
    ]

    ui._finalize_assistant_message("second block")
    lines = [(line.text, line.role) for line in ui.state.lines]
    assert lines == [
        ("first block", "assistant"),
        ("", "assistant"),
        ("second block", "assistant"),
    ]
