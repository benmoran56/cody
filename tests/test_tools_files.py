import os
import shutil

from cody.tools import ToolRegistry
from pathlib import Path

import pytest

import cody.tools.files as files_module
from cody.runtime.cancel import AgentCancelled, CancelToken
from cody.tools.files import (
    MAX_READ_BYTES,
    file_copy,
    file_delete,
    file_edit,
    file_info,
    glob_paths,
    grep_paths,
    list_dir,
    file_move,
    file_read,
    file_read_batch,
    resolve_workspace_path,
    file_write,
)


def test_write_and_read_file(tmp_path: Path):
    file_write(tmp_path, "hello.txt", "hello\nworld\n")
    out = file_read(tmp_path, "hello.txt")
    assert "1: hello" in out
    assert "2: world" in out


def test_write_file_append(tmp_path: Path):
    file_write(tmp_path, "log.txt", "first\n")
    msg = file_write(tmp_path, "log.txt", "second\n", append=True)
    assert "Appended 7 characters" in msg
    assert (tmp_path / "log.txt").read_text(encoding="utf-8") == "first\nsecond\n"

    reg = ToolRegistry(tmp_path)
    reg.dispatch("file_write", {"path": "log.txt", "content": "third\n", "append": True})
    assert (tmp_path / "log.txt").read_text(encoding="utf-8") == "first\nsecond\nthird\n"


def test_edit_file_unique(tmp_path: Path):
    file_write(tmp_path, "a.txt", "one two two")
    msg = file_edit(tmp_path, "a.txt", "one", "ONE")
    assert "Replaced 1" in msg
    assert file_read(tmp_path, "a.txt").startswith("1: ONE two two")


def test_edit_file_ambiguous_requires_replace_all(tmp_path: Path):
    file_write(tmp_path, "a.txt", "x x")
    with pytest.raises(ValueError):
        file_edit(tmp_path, "a.txt", "x", "y")
    msg = file_edit(tmp_path, "a.txt", "x", "y", replace_all=True)
    assert "Replaced 2" in msg


def test_path_escape_blocked(tmp_path: Path):
    with pytest.raises(ValueError):
        resolve_workspace_path(tmp_path, "../escape.txt")


def test_read_escape_allowed_with_allow_outside(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside-read.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    try:
        # Default reads stay workspace-scoped.
        with pytest.raises(ValueError, match="escapes workspace"):
            file_read(tmp_path, str(outside))
        with pytest.raises(ValueError, match="escapes workspace"):
            file_read(tmp_path, f"../{outside.name}")
        # allow_outside accepts both absolute and escaping relative paths.
        assert "1: SECRET" in file_read(tmp_path, str(outside), allow_outside=True)
        assert "1: SECRET" in file_read(tmp_path, f"../{outside.name}", allow_outside=True)
    finally:
        outside.unlink(missing_ok=True)


def test_file_read_batch_allow_outside(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside-batch.txt"
    outside.write_text("BATCH\n", encoding="utf-8")
    try:
        out = file_read_batch(tmp_path, [{"path": str(outside)}], allow_outside=True)
        assert "1: BATCH" in out
        out = file_read_batch(tmp_path, [{"path": str(outside)}])
        assert "escapes workspace" in out
    finally:
        outside.unlink(missing_ok=True)


def test_registry_plan_reads_outside_workspace_build_does_not(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside-reg.txt"
    outside.write_text("OUTSIDE\n", encoding="utf-8")
    try:
        plan_reg = ToolRegistry(tmp_path, mode="plan")
        build_reg = ToolRegistry(tmp_path, mode="build")
        assert "1: OUTSIDE" in plan_reg.dispatch("file_read", {"path": str(outside)})
        assert "1: OUTSIDE" in plan_reg.dispatch(
            "file_read_batch", {"files": [{"path": str(outside)}]}
        )
        assert "escapes workspace" in build_reg.dispatch("file_read", {"path": str(outside)})
        # A model-supplied allow_outside cannot loosen the BUILD-mode gate.
        assert "escapes workspace" in build_reg.dispatch(
            "file_read", {"path": str(outside), "allow_outside": True}
        )
        # Plan-mode specs advertise the outside-workspace capability.
        plan_desc = next(
            s["function"]["description"]
            for s in plan_reg.specs()
            if s["function"]["name"] == "file_read"
        )
        assert "outside the workspace" in plan_desc
        build_desc = next(
            s["function"]["description"]
            for s in build_reg.specs()
            if s["function"]["name"] == "file_read"
        )
        assert "outside the workspace" not in build_desc
    finally:
        outside.unlink(missing_ok=True)


def test_glob_and_grep(tmp_path: Path):
    (tmp_path / "a.py").write_text("print('hello')\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("hello world\n", encoding="utf-8")
    reg = ToolRegistry(tmp_path)
    g = reg.dispatch("glob", {"pattern": "**/*.py"})
    assert "a.py" in g
    r = reg.dispatch("grep", {"pattern": "hello", "include": "*.py"})
    assert "a.py:1:" in r


def test_glob_grep_skip_generated_dirs(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("hello\n", encoding="utf-8")
    (tmp_path / "build").mkdir()
    (tmp_path / "build/a.py").write_text("hello\n", encoding="utf-8")
    reg = ToolRegistry(tmp_path)
    g = reg.dispatch("glob", {"pattern": "**/*.py"})
    assert "src/a.py" in g
    assert "build/a.py" not in g
    r = reg.dispatch("grep", {"pattern": "hello"})
    assert "src/a.py:1:" in r
    assert "build/a.py" not in r


def test_list_dir(tmp_path: Path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "d").mkdir()
    reg = ToolRegistry(tmp_path)
    out = reg.dispatch("list_dir", {"path":"."})
    assert "[file]" in out
    assert "[dir]" in out


def test_file_scans_respect_cancel_token(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    token = CancelToken()
    token.cancel()
    reg = ToolRegistry(tmp_path)
    reg.cancel_token = token
    with pytest.raises(AgentCancelled):
        reg.dispatch("glob", {"pattern": "**/*.txt"})
    with pytest.raises(AgentCancelled):
        reg.dispatch("grep", {"pattern": "hello"})
    with pytest.raises(AgentCancelled):
        reg.dispatch("list_dir", {"path": "."})


def test_direct_file_scan_functions_accept_cancel_token(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    token = CancelToken()
    token.cancel()
    with pytest.raises(AgentCancelled):
        glob_paths(tmp_path, "*", cancel_token=token)
    with pytest.raises(AgentCancelled):
        grep_paths(tmp_path, "hello", cancel_token=token)
    with pytest.raises(AgentCancelled):
        list_dir(tmp_path, cancel_token=token)


def test_read_file_offset_works_beyond_first_200kb(tmp_path: Path):
    lines = [f"line {i:05d} " + ("x" * 40) for i in range(1, 6001)]
    target = tmp_path / "big.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert target.stat().st_size > MAX_READ_BYTES

    out = file_read(tmp_path, "big.txt", offset=5900, limit=2)

    assert "5900: line 05900 " in out
    assert "5901: line 05901 " in out


def test_read_file_caps_very_long_output(tmp_path: Path):
    target = tmp_path / "long.txt"
    target.write_text("z" * (MAX_READ_BYTES + 5_000), encoding="utf-8")

    out = file_read(tmp_path, "long.txt")

    assert "truncated" in out
    assert len(out) <= MAX_READ_BYTES + 200


def test_edit_file_preserves_crlf_and_permissions(tmp_path: Path):
    target = tmp_path / "win.txt"
    target.write_bytes(b"one\r\ntwo\r\n")
    target.chmod(0o640)

    out = file_edit(tmp_path, "win.txt", "one", "ONE")

    assert "Replaced 1" in out
    assert target.read_bytes() == b"ONE\r\ntwo\r\n"
    assert target.stat().st_mode & 0o777 == 0o640


def test_edit_file_rejects_empty_old_string(tmp_path: Path):
    target = tmp_path / "a.txt"
    target.write_text("content\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must not be empty"):
        file_edit(tmp_path, "a.txt", "", "x")

    assert target.read_text(encoding="utf-8") == "content\n"


def test_edit_file_rejects_invalid_utf8(tmp_path: Path):
    target = tmp_path / "binary.txt"
    target.write_bytes(b"\xffold")

    with pytest.raises(ValueError, match="not valid UTF-8"):
        file_edit(tmp_path, "binary.txt", "old", "new")

    assert target.read_bytes() == b"\xffold"


def test_search_and_list_show_symlink_alias(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "file.txt").write_text("hello\n", encoding="utf-8")
    (tmp_path / "alias.txt").symlink_to(real / "file.txt")

    assert "alias.txt" in list_dir(tmp_path)
    assert glob_paths(tmp_path, "*.txt") == ["alias.txt"]
    hits = grep_paths(tmp_path, "hello")
    assert {hit["path"] for hit in hits} == {"alias.txt", "real/file.txt"}


def test_searches_skip_symlinks_escaping_workspace(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    try:
        (tmp_path / "escape.txt").symlink_to(outside)

        assert "escape.txt" not in list_dir(tmp_path)
        assert glob_paths(tmp_path, "*.txt") == []
        assert grep_paths(tmp_path, "SECRET") == []
    finally:
        outside.unlink(missing_ok=True)


def test_searches_allow_explicitly_targeted_skipped_dir(tmp_path: Path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "a.py").write_text("hello\n", encoding="utf-8")

    assert glob_paths(tmp_path, "*.py", path="build") == ["build/a.py"]
    hits = grep_paths(tmp_path, "hello", path="build")
    assert [hit["path"] for hit in hits] == ["build/a.py"]
    assert "build/a.py" in list_dir(tmp_path, path="build")


def test_delete_file(tmp_path: Path):
    target = tmp_path / "a.txt"
    target.write_text("hello\n", encoding="utf-8")
    msg = file_delete(tmp_path, "a.txt")
    assert "Deleted" in msg
    assert not target.exists()


def test_delete_file_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        file_delete(tmp_path, "nope.txt")


def test_delete_file_dir_raises(tmp_path: Path):
    (tmp_path / "d").mkdir()
    with pytest.raises(IsADirectoryError):
        file_delete(tmp_path, "d")


def test_delete_file_plan_only_enforces_allowed_paths(tmp_path: Path):
    # A non-plan file outside .cody is rejected by the plan-allow guard.
    target = tmp_path / "scratch.txt"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="PLAN mode can only"):
        file_delete(tmp_path, "scratch.txt", plan_only=True)
    assert target.exists()

    # Path escapes are blocked before the guard runs.
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="escapes workspace"):
            file_delete(tmp_path, "../outside.txt", plan_only=True)
    finally:
        outside.unlink(missing_ok=True)

    # Allowed plan files can be deleted.
    (tmp_path / ".cody").mkdir()
    plan = tmp_path / ".cody" / "plans" / "plan.md"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text("# Plan\n", encoding="utf-8")
    msg = file_delete(tmp_path, ".cody/plans/plan.md", plan_only=True)
    assert "Deleted" in msg
    assert not plan.exists()


def test_grep_finds_matches_in_files_larger_than_read_cap(tmp_path: Path):
    target = tmp_path / "big.txt"
    target.write_text("x" * (MAX_READ_BYTES + 100) + "\nNEEDLE\n", encoding="utf-8")

    matches = grep_paths(tmp_path, "NEEDLE")

    assert matches == [{"path": "big.txt", "line": 2, "text": "NEEDLE"}]

    reg = ToolRegistry(tmp_path)
    rendered = reg.dispatch("grep", {"pattern": "NEEDLE"})
    assert "big.txt:2: NEEDLE" in rendered


def test_search_prunes_skipped_dirs_before_walking(monkeypatch, tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("needle\n", encoding="utf-8")
    for skipped in ("build", "venv", ".git", "node_modules", ".cody/sessions"):
        directory = tmp_path / skipped
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "x.py").write_text("needle\n", encoding="utf-8")

    real_walk = os.walk
    visited: list[Path] = []

    def spy(root, *args, **kwargs):
        visited.append(Path(root))
        yield from real_walk(root, *args, **kwargs)

    monkeypatch.setattr(files_module.os, "walk", spy)

    hits = grep_paths(tmp_path, "needle")
    assert [hit["path"] for hit in hits] == ["src/a.py"]
    visited_parts = {part for root in visited for part in root.parts}
    assert not visited_parts & {"build", "venv", ".git", "node_modules", "sessions"}


def test_search_excludes_session_transcripts_but_allows_explicit_path(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / ".cody" / "sessions").mkdir(parents=True)
    (tmp_path / ".cody" / "sessions" / "s.json").write_text('{"text": "needle"}', encoding="utf-8")
    (tmp_path / ".cody" / "progress.md").write_text("needle\n", encoding="utf-8")

    hits = grep_paths(tmp_path, "needle")
    assert [hit["path"] for hit in hits] == [".cody/progress.md", "src/a.py"]

    explicit = grep_paths(tmp_path, "needle", path=".cody/sessions")
    assert [hit["path"] for hit in explicit] == [".cody/sessions/s.json"]

    assert glob_paths(tmp_path, "**/*.json") == []
    assert glob_paths(tmp_path, "**/*.json", path=".cody/sessions") == [".cody/sessions/s.json"]
    assert glob_paths(tmp_path, "**/*.md") == [".cody/progress.md"]


def test_glob_recursive_patterns_match_pathlib_semantics(tmp_path: Path):
    for rel in ("a.py", "b.py", "a.txt", "b/a.py", "b/c/a.py", "lib/x.py", "src/x/b.py"):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")

    all_py = ["a.py", "b.py", "b/a.py", "b/c/a.py", "lib/x.py", "src/x/b.py"]
    assert glob_paths(tmp_path, "**/*.py") == all_py
    assert glob_paths(tmp_path, "./**/*.py") == all_py
    assert glob_paths(tmp_path, "**/a.py") == ["a.py", "b/a.py", "b/c/a.py"]
    assert glob_paths(tmp_path, "src/**/*.py") == ["src/x/b.py"]
    assert glob_paths(tmp_path, "?.py") == ["a.py", "b.py"]
    assert glob_paths(tmp_path, "[ab].py") == ["a.py", "b.py"]
    assert glob_paths(tmp_path, "**") == sorted([
        "a.py", "b.py", "a.txt", "b/a.py", "b/c/a.py", "lib/x.py", "src/x/b.py",
    ])


def test_glob_prunes_nested_skipped_dirs(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "src" / "build").mkdir()
    (tmp_path / "src" / "build" / "b.py").write_text("x", encoding="utf-8")

    assert glob_paths(tmp_path, "src/**/*.py") == ["src/a.py"]
    assert glob_paths(tmp_path, "**/*.py", path="src") == ["src/a.py"]
    assert glob_paths(tmp_path, "**/*.py", path="src/build") == ["src/build/b.py"]


def test_glob_non_recursive_patterns_skip_generated_dirs(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "a.py").write_text("x", encoding="utf-8")

    assert glob_paths(tmp_path, "*/*.py") == ["src/a.py"]


def test_search_does_not_follow_symlinked_directory_escape(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside-dir"
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET\n", encoding="utf-8")
    (tmp_path / "escape").symlink_to(outside, target_is_directory=True)
    try:
        assert grep_paths(tmp_path, "SECRET") == []
        assert glob_paths(tmp_path, "**/*.txt") == []
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_grep_returns_deterministic_early_matches(tmp_path: Path):
    (tmp_path / "a.txt").write_text("needle\nneedle\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("needle\n", encoding="utf-8")

    hits = grep_paths(tmp_path, "needle", limit=2)

    assert [(hit["path"], hit["line"]) for hit in hits] == [("a.txt", 1), ("a.txt", 2)]


def test_grep_include_filter_avoids_opening_other_files(monkeypatch, tmp_path: Path):
    (tmp_path / "a.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("needle\n", encoding="utf-8")

    real_open = Path.open
    opened: list[str] = []

    def spy(self, *args, **kwargs):
        opened.append(self.name)
        if self.name == "b.txt":
            raise AssertionError("filtered file should not be opened")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)

    hits = grep_paths(tmp_path, "needle", include="*.py")

    assert [hit["path"] for hit in hits] == ["a.py"]
    assert "b.txt" not in opened


def test_glob_recursive_patterns_are_relative_to_search_path(tmp_path: Path):
    for rel in ("src/a.py", "src/sub/b.py", "src/sub/deep/c.py", "other/d.py"):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")

    # Patterns are anchored at the supplied path, matching pathlib semantics.
    assert glob_paths(tmp_path, "sub/**/*.py", path="src") == ["src/sub/b.py", "src/sub/deep/c.py"]
    assert glob_paths(tmp_path, "sub/*.py", path="src") == ["src/sub/b.py"]
    assert glob_paths(tmp_path, "**/*.py", path="src") == ["src/a.py", "src/sub/b.py", "src/sub/deep/c.py"]
    # A pattern that re-includes the path prefix looks below the root, so it does not match.
    assert glob_paths(tmp_path, "src/**/*.py", path="src") == []


def test_file_info_reports_kinds_and_line_counts(tmp_path: Path):
    (tmp_path / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("x", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01")

    out = file_info(tmp_path, ["a.txt", "sub", "bin.dat"], line_count=True)

    assert "[file] a.txt size=8" in out
    assert "binary=no lines=2" in out
    assert "[dir] sub entries=1" in out
    assert "[file] bin.dat" in out
    assert "binary=yes lines=skipped(binary)" in out


def test_file_info_reports_escaping_symlink_without_following(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    (tmp_path / "link.txt").symlink_to(outside)
    try:
        out = file_info(tmp_path, ["link.txt"])
        assert "[symlink] link.txt" in out
        assert "target_inside=no" in out
    finally:
        outside.unlink(missing_ok=True)


def test_file_info_reports_missing_and_escape(tmp_path: Path):
    out = file_info(tmp_path, ["nope.txt", "../escape.txt"])
    assert "nope.txt: error: not found" in out
    assert "escapes workspace" in out


def test_delete_file_removes_escaping_symlink_only(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside-delete.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(outside)
    try:
        msg = file_delete(tmp_path, "link.txt")
        assert "Deleted link.txt" in msg
        assert not link.exists()
        assert outside.read_text(encoding="utf-8") == "SECRET\n"
    finally:
        outside.unlink(missing_ok=True)


def test_move_file_renames_and_creates_parents(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")

    msg = file_move(tmp_path, "a.txt", "nested/b.txt")

    assert msg == "Moved a.txt -> nested/b.txt"
    assert not (tmp_path / "a.txt").exists()
    assert (tmp_path / "nested" / "b.txt").read_text(encoding="utf-8") == "hello\n"


def test_move_file_directory_and_overwrite(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.txt").write_text("a\n", encoding="utf-8")
    file_move(tmp_path, "src", "dst")
    assert (tmp_path / "dst" / "a.txt").read_text(encoding="utf-8") == "a\n"

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "b.txt").write_text("b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        file_move(tmp_path, "src", "dst")
    with pytest.raises(ValueError, match="Cannot overwrite a directory"):
        file_move(tmp_path, "src", "dst", overwrite=True)

    (tmp_path / "file.txt").write_text("new\n", encoding="utf-8")
    (tmp_path / "target.txt").write_text("old\n", encoding="utf-8")
    file_move(tmp_path, "file.txt", "target.txt", overwrite=True)
    assert (tmp_path / "target.txt").read_text(encoding="utf-8") == "new\n"


def test_move_file_rejects_missing_self_and_descendant(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        file_move(tmp_path, "missing.txt", "x.txt")

    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="same path"):
        file_move(tmp_path, "a.txt", "a.txt")

    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "a.txt").write_text("a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="into itself"):
        file_move(tmp_path, "dir", "dir/sub")


def test_copy_file_copies_content_and_preserves_source(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")

    msg = file_copy(tmp_path, "a.txt", "nested/b.txt")

    assert msg == "Copied a.txt -> nested/b.txt"
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello\n"
    assert (tmp_path / "nested" / "b.txt").read_text(encoding="utf-8") == "hello\n"


def test_copy_file_directory_and_overwrite(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.txt").write_text("a\n", encoding="utf-8")
    file_copy(tmp_path, "src", "dst")
    assert (tmp_path / "src" / "a.txt").exists()
    assert (tmp_path / "dst" / "a.txt").exists()

    (tmp_path / "src" / "b.txt").write_text("b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        file_copy(tmp_path, "src", "dst")
    with pytest.raises(ValueError, match="Cannot overwrite a directory"):
        file_copy(tmp_path, "src", "dst", overwrite=True)

    (tmp_path / "file.txt").write_text("new\n", encoding="utf-8")
    (tmp_path / "target.txt").write_text("old\n", encoding="utf-8")
    file_copy(tmp_path, "file.txt", "target.txt", overwrite=True)
    assert (tmp_path / "target.txt").read_text(encoding="utf-8") == "new\n"
    assert (tmp_path / "file.txt").read_text(encoding="utf-8") == "new\n"


def test_mutation_tools_reject_workspace_escapes(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside-copy.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="escapes workspace"):
            file_copy(tmp_path, "../outside-copy.txt", "copied.txt")
        with pytest.raises(ValueError, match="escapes workspace"):
            file_move(tmp_path, "a.txt", "../outside-copy.txt")
        assert (tmp_path / "a.txt").exists()
        assert outside.read_text(encoding="utf-8") == "SECRET\n"
    finally:
        outside.unlink(missing_ok=True)


def test_mutation_tools_are_build_only(tmp_path: Path):
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")

    plan = ToolRegistry(tmp_path, mode="plan")
    assert "not available in PLAN mode" in plan.dispatch("file_delete", {"path": "a.txt"})
    assert "not available in PLAN mode" in plan.dispatch(
        "file_move", {"source": "a.txt", "destination": "b.txt"}
    )

    build = ToolRegistry(tmp_path, mode="build")
    assert "Deleted" in build.dispatch("file_delete", {"path": "a.txt"})
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")
    assert "Moved" in build.dispatch("file_move", {"source": "b.txt", "destination": "c.txt"})
    assert "Copied" in build.dispatch("file_copy", {"source": "c.txt", "destination": "d.txt"})


def test_grep_ignore_case_exclude_and_files_only(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("Needle\n", encoding="utf-8")
    (tmp_path / "src" / "skip.py").write_text("Needle\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("needle\nneedle\n", encoding="utf-8")

    hits = grep_paths(tmp_path, "needle", ignore_case=True, exclude=["skip*", "*.txt"])
    assert [(hit["path"], hit["line"]) for hit in hits] == [("src/a.py", 1)]

    files = grep_paths(tmp_path, "needle", ignore_case=True, files_only=True)
    assert files == ["notes.txt", "src/a.py", "src/skip.py"]


def test_grep_context_merges_ranges_and_marks_matches(tmp_path: Path):
    (tmp_path / "a.txt").write_text("zero\none\nTWO\nthree\nfour\n", encoding="utf-8")

    hits = grep_paths(tmp_path, "TWO", context=1)

    assert [(hit["line"], hit["is_match"]) for hit in hits] == [
        (2, False), (3, True), (4, False),
    ]

    reg = ToolRegistry(tmp_path)
    rendered = reg.dispatch("grep", {"pattern": "TWO", "context": 1})
    assert "a.txt:3: TWO" in rendered
    assert "a.txt-2- one" in rendered
    assert "a.txt-4- three" in rendered

    files = reg.dispatch("grep", {"pattern": "TWO", "output": "files"})
    assert files == "a.txt"


def test_grep_exclude_prunes_directories_before_opening(tmp_path: Path):
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "a.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "vendor").mkdir()
    (tmp_path / "vendor" / "b.py").write_text("needle\n", encoding="utf-8")

    hits = grep_paths(tmp_path, "needle", exclude=["vendor"])

    assert [hit["path"] for hit in hits] == ["keep/a.py"]


def test_glob_can_return_directories_and_any(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "sub").mkdir()
    (tmp_path / "src" / "sub" / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "src" / "b.py").write_text("x", encoding="utf-8")

    assert glob_paths(tmp_path, "**", entry_type="dir") == ["src", "src/sub"]
    assert glob_paths(tmp_path, "**/*", entry_type="any") == [
        "src", "src/b.py", "src/sub", "src/sub/a.py",
    ]
    assert glob_paths(tmp_path, "**/*", entry_type="file") == ["src/b.py", "src/sub/a.py"]


def test_new_tool_arguments_are_validated(tmp_path: Path):
    reg = ToolRegistry(tmp_path)

    assert "type must be 'file', 'dir', or 'any'" in reg.dispatch(
        "glob", {"pattern": "*", "type": "weird"}
    )
    assert "paths must contain at least one item" in reg.dispatch(
        "file_info", {"paths": []}
    )
    assert "line_count must be a boolean" in reg.dispatch(
        "file_info", {"paths": ["."], "line_count": "yes"}
    )
    assert "output must be 'content' or 'files'" in reg.dispatch(
        "grep", {"pattern": "x", "output": "count"}
    )
    assert "exclude must contain at most 10 items" in reg.dispatch(
        "grep", {"pattern": "x", "exclude": ["a"] * 11}
    )
    assert "context must be <=" in reg.dispatch(
        "grep", {"pattern": "x", "context": 11}
    )
    assert "files must contain at least one item" in reg.dispatch(
        "file_read_batch", {"files": []}
    )
    assert "max_chars must be >=" in reg.dispatch(
        "file_read_batch", {"files": [{"path": "a"}], "max_chars": 10}
    )
def _make_note(tmp_path: Path, rel: str = ".cody/progress.md", size: int = 4096) -> Path:
    note = tmp_path / rel
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("x" * size + "\n", encoding="utf-8")
    return note


def test_write_file_refuses_note_overwrite_without_read(tmp_path: Path):
    note = _make_note(tmp_path)
    with pytest.raises(ValueError, match="file_read"):
        file_write(tmp_path, ".cody/progress.md", "short chunk\n")
    assert note.read_text(encoding="utf-8") == "x" * 4096 + "\n"
    assert not (tmp_path / ".cody" / "backups").exists()


def test_write_file_refuses_note_overwrite_without_flag(tmp_path: Path):
    note = _make_note(tmp_path)
    with pytest.raises(ValueError, match="overwrite=true"):
        file_write(tmp_path, ".cody/progress.md", "replaced\n", read_paths={note.resolve()})
    assert note.read_text(encoding="utf-8") == "x" * 4096 + "\n"
    assert not (tmp_path / ".cody" / "backups").exists()


def test_write_file_note_overwrite_allowed_with_read_and_flag(tmp_path: Path):
    note = _make_note(tmp_path)
    file_write(tmp_path, ".cody/progress.md", "replaced\n",
               read_paths={note.resolve()}, overwrite=True)
    assert note.read_text(encoding="utf-8") == "replaced\n"
    assert list((tmp_path / ".cody" / "backups").glob("progress.*.md"))


def test_write_file_append_never_guarded(tmp_path: Path):
    note = _make_note(tmp_path)
    file_write(tmp_path, ".cody/progress.md", "more\n", append=True)
    assert note.read_text(encoding="utf-8").endswith("more\n")
    assert not (tmp_path / ".cody" / "backups").exists()


def test_write_file_gate_is_size_independent(tmp_path: Path):
    # The old shrink-ratio rule is gone: even a small note is gated.
    note = _make_note(tmp_path, size=100)
    with pytest.raises(ValueError, match="file_read"):
        file_write(tmp_path, ".cody/progress.md", "tiny\n")
    assert note.read_text(encoding="utf-8") == "x" * 100 + "\n"


def test_write_file_regular_files_never_guarded(tmp_path: Path):
    (tmp_path / "big.txt").write_text("x" * 4096 + "\n", encoding="utf-8")
    file_write(tmp_path, "big.txt", "gone\n")
    assert (tmp_path / "big.txt").read_text(encoding="utf-8") == "gone\n"


def test_write_file_guards_plan_note_targets_too(tmp_path: Path):
    # plan_write delegates to file_write(plan_only=True); the guard must apply.
    _make_note(tmp_path, rel=".cody/plans/old.md", size=4096)
    with pytest.raises(ValueError, match="file_read"):
        file_write(tmp_path, ".cody/plans/old.md", "fresh\n", plan_only=True)
    _make_note(tmp_path, rel=".cody/project.md", size=4096)
    with pytest.raises(ValueError, match="file_read"):
        file_write(tmp_path, ".cody/project.md", "tiny\n")


def test_write_file_backup_pruning_keeps_newest(tmp_path: Path):
    note = _make_note(tmp_path)
    backup_dir = tmp_path / ".cody" / "backups"
    backup_dir.mkdir(parents=True)
    for i in range(12):
        (backup_dir / f"progress.20260101-0000{i:02d}.md").write_text("old\n", encoding="utf-8")
    file_write(tmp_path, ".cody/progress.md", "y" * 4096 + "\n",
               read_paths={note.resolve()}, overwrite=True)
    kept = sorted(p.name for p in backup_dir.glob("progress.*.md"))
    assert len(kept) == 3
    assert "progress.20260101-000000.md" not in kept
    assert "progress.20260101-000011.md" in kept


def test_registry_read_tracker_gates_note_overwrite(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build")
    note = _make_note(tmp_path)
    resolved = note.resolve()
    # Without reading first, even an explicit overwrite is refused.
    out = reg.dispatch("file_write", {"path": ".cody/progress.md",
                                      "content": "replaced\n", "overwrite": True})
    assert "file_read" in out
    assert note.read_text(encoding="utf-8") == "x" * 4096 + "\n"
    # A read satisfies the read requirement and is tracked.
    reg.dispatch("file_read", {"path": ".cody/progress.md", "limit": 1})
    assert resolved in reg._read_paths
    # The explicit flag is still required.
    out = reg.dispatch("file_write", {"path": ".cody/progress.md", "content": "replaced\n"})
    assert "overwrite=true" in out
    # Read + flag: the replacement lands and is backed up.
    out = reg.dispatch("file_write", {"path": ".cody/progress.md",
                                      "content": "replaced\n", "overwrite": True})
    assert out.startswith("Wrote")
    assert note.read_text(encoding="utf-8") == "replaced\n"
    assert list((tmp_path / ".cody" / "backups").glob("progress.*.md"))


def test_registry_read_tracker_is_per_instance(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build")
    note = _make_note(tmp_path)
    reg.dispatch("file_read", {"path": ".cody/progress.md", "limit": 1})
    fresh = ToolRegistry(tmp_path, mode="build")
    out = fresh.dispatch("file_write", {"path": ".cody/progress.md",
                                        "content": "small\n", "overwrite": True})
    assert "file_read" in out
    assert note.read_text(encoding="utf-8") == "x" * 4096 + "\n"


def test_registry_batch_read_tracks_paths(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build")
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")
    reg.dispatch("file_read_batch", {"files": [{"path": "a.txt"}, {"path": "b.txt"},
                                               {"path": "missing.txt"}]})
    assert (tmp_path / "a.txt").resolve() in reg._read_paths
    assert (tmp_path / "b.txt").resolve() in reg._read_paths


# --- clean cutover: legacy *_file names are gone (no alias shim) -------------------------


def test_legacy_file_tool_names_are_gone(tmp_path: Path):
    # The rename to file_* is a clean cutover: old names are neither
    # advertised nor dispatchable (user decision, no backwards compat).
    reg = ToolRegistry(tmp_path, mode="build")
    names = {spec["function"]["name"] for spec in reg.specs()}
    for legacy in ("read_file", "read_files", "write_file", "edit_file", "delete_file", "move_file", "copy_file"):
        assert legacy not in names
    for new in ("file_read", "file_read_batch", "file_write", "file_edit", "file_delete", "file_move", "file_copy"):
        assert new in names
    out = reg.dispatch("read_file", {"path": "x.txt"})
    assert out.startswith("Error: unknown tool")
    out = reg.dispatch("file_read", {"path": "nope.txt"})
    assert out.startswith("Error:")