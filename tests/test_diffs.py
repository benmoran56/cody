"""Tests for inline diff rendering (feature 6, Part 1).

Covers the pure diff computation in cody.tools.diff and the registry-level
emit wiring that turns edit-tool calls into tool_diff UIEvents.
"""

from cody.tools.diff import make_diff
from cody.tools import ToolRegistry
from cody.ui.base import UIEvent
from pathlib import Path


# --- make_diff ---------------------------------------------------------------


def test_unchanged_returns_none():
    assert make_diff("a.txt", "same\n", "same\n") is None


def test_simple_replace_counts():
    d = make_diff("a.txt", "l1\nl2\nl3\n", "l1\nl2X\nl3\n")
    assert d is not None
    assert d["path"] == "a.txt"
    assert d["added"] == 1
    assert d["removed"] == 1
    assert len(d["hunks"]) == 1


def test_pure_insertion():
    d = make_diff("a.txt", "a\nb\n", "a\nb\nc\n")
    assert d["added"] == 1
    assert d["removed"] == 0
    assert any("|+c" in line for line in d["hunks"][0]["lines"])


def test_pure_deletion():
    d = make_diff("a.txt", "a\nb\nc\n", "a\nc\n")
    assert d["added"] == 0
    assert d["removed"] == 1
    assert any("|-b" in line for line in d["hunks"][0]["lines"])


def test_new_file_is_all_added():
    d = make_diff("new.txt", "", "hello\nworld\n")
    assert d["added"] == 2
    assert d["removed"] == 0
    assert d["hunks"][0]["gap_before"] is False


def test_distant_changes_split_into_hunks_with_gap():
    before = "\n".join(f"ctx{i}" for i in range(20))
    after = before.replace("ctx2", "CHANGED2").replace("ctx17", "CHANGED17")
    d = make_diff("b.txt", before, after)
    assert len(d["hunks"]) == 2
    assert d["hunks"][0]["gap_before"] is False
    assert d["hunks"][1]["gap_before"] is True
    assert d["added"] == 2
    assert d["removed"] == 2


def test_adjacent_changes_stay_one_hunk():
    before = "a\nb\nc\nd\ne\nf\ng\nh\ni\nj\n"
    after = before.replace("b", "B").replace("d", "D")
    d = make_diff("x.txt", before, after)
    # b and d are 1 line apart -> within context -> one hunk
    assert len(d["hunks"]) == 1


def test_line_numbers_present():
    d = make_diff("a.txt", "l1\nl2\n", "l1\nl2 changed\n")
    line = d["hunks"][0]["lines"][-1]  # the +line
    # pre-rendered lines carry a right-aligned line number
    assert "|" in line
    assert "+l2 changed" in line


def test_removed_line_uses_old_line_number():
    # Delete 'b' (old line 2) while adding 'z' at the top: the removed line must
    # be numbered by its position in the OLD file, not the shifted new-file one.
    before = "a\nb\nc\n"
    after = "z\na\nc\n"  # 'z' added before, 'b' removed (was old line 2)
    d = make_diff("x.txt", before, after)
    removed = [ln for ln in d["hunks"][0]["lines"] if "|-" in ln]
    assert removed, "expected a removed line"
    # old line 2 was 'b'; the removed line must show number 2, not a shifted value.
    assert removed[0].lstrip().startswith("2 |-b"), removed[0]


def test_insertion_at_top_numbered_in_new_file():
    d = make_diff("a.txt", "b\n", "a\nb\n")
    added = [ln for ln in d["hunks"][0]["lines"] if "|+a" in ln]
    assert added
    # 'a' is new line 1 in the new file.
    assert added[0].lstrip().startswith("1 |+a"), added[0]


# --- registry emit wiring ----------------------------------------------------


def _registry(tmp_path: Path, events: list):
    return ToolRegistry(cwd=tmp_path, mode="build", emit=events.append)


def test_file_edit_emits_tool_diff(tmp_path: Path):
    (tmp_path / "a.txt").write_text("line1\nline2\nline3\n")
    events: list = []
    reg = _registry(tmp_path, events)
    result = reg.dispatch("file_edit", {"path": "a.txt", "old_string": "line2", "new_string": "line2 CHANGED"})
    assert result.startswith("Replaced ")
    assert len(events) == 1
    ev = events[0]
    assert ev.type == "tool_diff"
    diff = ev.data["diff"]
    assert diff["path"] == "a.txt"
    assert diff["added"] == 1
    assert diff["removed"] == 1


def test_file_edit_failure_emits_nothing(tmp_path: Path):
    (tmp_path / "a.txt").write_text("line1\n")
    events: list = []
    reg = _registry(tmp_path, events)
    result = reg.dispatch("file_edit", {"path": "a.txt", "old_string": "nope", "new_string": "x"})
    assert result.startswith("Error:")
    assert events == []


def test_file_write_overwrite_emits_diff(tmp_path: Path):
    (tmp_path / "c.txt").write_text("old\n")
    events: list = []
    reg = _registry(tmp_path, events)
    result = reg.dispatch("file_write", {"path": "c.txt", "content": "new\ncontent\n"})
    assert result.startswith("Wrote ")
    assert len(events) == 1
    assert events[0].data["diff"]["added"] == 2


def test_file_write_new_file_emits_diff(tmp_path: Path):
    events: list = []
    reg = _registry(tmp_path, events)
    reg.dispatch("file_write", {"path": "fresh.txt", "content": "hello\n"})
    assert len(events) == 1
    assert events[0].data["diff"]["removed"] == 0


def test_file_write_append_emits_nothing(tmp_path: Path):
    (tmp_path / "c.txt").write_text("one\n")
    events: list = []
    reg = _registry(tmp_path, events)
    reg.dispatch("file_write", {"path": "c.txt", "content": "two\n", "append": True})
    assert events == []


def test_apply_patch_emits_per_file_diffs(tmp_path: Path):
    (tmp_path / "b.txt").write_text("x\ny\nz\n")
    (tmp_path / "a.txt").write_text("line1\nline2\nline3\n")
    events: list = []
    reg = _registry(tmp_path, events)
    result = reg.dispatch(
        "apply_patch",
        {
            "edits": [
                {"path": "b.txt", "old_string": "y", "new_string": "Y"},
                {"path": "a.txt", "old_string": "line3", "new_string": "line3!"},
            ]
        },
    )
    assert result.startswith("Applied ")
    paths = {e.data["diff"]["path"] for e in events}
    assert paths == {"b.txt", "a.txt"}


def test_no_emit_sink_is_safe(tmp_path: Path):
    (tmp_path / "a.txt").write_text("line1\n")
    reg = ToolRegistry(cwd=tmp_path, mode="build")  # no emit
    result = reg.dispatch("file_edit", {"path": "a.txt", "old_string": "line1", "new_string": "line1X"})
    assert result.startswith("Replaced ")


def test_emit_is_tool_diff_event_type(tmp_path: Path):
    (tmp_path / "a.txt").write_text("a\n")
    events: list = []
    reg = _registry(tmp_path, events)
    reg.dispatch("file_edit", {"path": "a.txt", "old_string": "a", "new_string": "b"})
    assert isinstance(events[0], UIEvent)