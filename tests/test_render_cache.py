from collections import defaultdict

import pytest

pytest.importorskip("curses", reason="curses/_curses not available in this environment")

from cody.ui.tui import Line, TuiUI


class Screen:
    def __init__(self, h=24, w=80):
        self.h, self.w = h, w

    def erase(self):
        pass

    def addnstr(self, y, x, text, limit, attr=0):
        pass

    def addch(self, y, x, ch, attr=0):
        pass

    def move(self, y, x):
        pass

    def refresh(self):
        pass


def make_ui(w=80):
    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, w)
    return ui


def test_render_cache_reuses_unchanged_rows():
    ui = make_ui()
    ui._add_line("alpha")
    ui._add_markdown_line("# Heading\n\nbody **bold**")

    ui._draw(Screen())
    before = {uid: entry[2] for uid, entry in ui._line_render_cache.items()}
    assert len(before) == len(ui.state.lines)

    ui._draw(Screen())
    after = {uid: entry[2] for uid, entry in ui._line_render_cache.items()}
    assert after.keys() == before.keys()
    assert all(after[uid] is rows for uid, rows in before.items())


def test_render_cache_only_rerenders_streamed_tail():
    ui = make_ui()
    for i in range(50):
        ui._add_line(f"line {i}")
    ui._append_assistant_delta("partial")
    ui._draw(Screen())

    calls = []
    original = ui._render_line_rows

    def counting(line, width):
        calls.append(line.uid)
        return original(line, width)

    ui._render_line_rows = counting
    ui._append_assistant_delta(" more")
    ui._draw(Screen())

    assert calls == [ui.state.lines[-1].uid]


def test_render_cache_invalidates_on_width_change():
    ui = make_ui()
    ui._add_line("a line that wraps differently at another width")
    ui._draw(Screen())

    (uid, entry), = ui._line_render_cache.items()
    old_width = entry[1]
    ui._terminal_size = lambda stdscr=None: (24, 40)
    ui._draw(Screen())

    # Cache entries are (rev, inner_width, rows); a narrower terminal must
    # change the recorded width AND produce freshly wrapped rows. A disjunction
    # here would pass when nothing was invalidated at all.
    new_entry = ui._line_render_cache[uid]
    assert new_entry[1] != old_width
    assert new_entry[2] is not entry[2]


def test_render_cache_prunes_removed_lines():
    ui = make_ui()
    lines = [Line(f"line {i}") for i in range(5)]
    ui.state.lines = lines
    ui._draw(Screen())
    assert set(ui._line_render_cache) == {line.uid for line in lines}

    ui.state.lines = lines[:2]
    ui._draw(Screen())
    assert set(ui._line_render_cache) == {line.uid for line in lines[:2]}


def test_finalized_blocks_are_separated_by_blank_row():
    ui = make_ui()
    ui._finalize_assistant_message("first block")
    ui._finalize_assistant_message("second block")

    assert [(line.text, line.role) for line in ui.state.lines] == [
        ("first block", "assistant"),
        ("", "assistant"),
        ("second block", "assistant"),
    ]
