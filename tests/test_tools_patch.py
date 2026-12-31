import json
from pathlib import Path

from cody.runtime.cancel import CancelToken
from cody.tools import ToolRegistry
from cody.tools import patch as patch_module
from cody.tools.patch import apply_patch


def test_apply_patch_updates_multiple_files(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("old\n", encoding="utf-8")
    b.write_text("old\n", encoding="utf-8")

    out = apply_patch(tmp_path, [
        {"path": "a.txt", "old_string": "old", "new_string": "A"},
        {"path": str(b), "old_string": "old", "new_string": "B"},
    ])

    assert out == "Applied 2 replacement(s) across 2 file(s): a.txt, b.txt"
    assert a.read_text(encoding="utf-8") == "A\n"
    assert b.read_text(encoding="utf-8") == "B\n"


def test_apply_patch_supports_sequential_edits_to_one_file(tmp_path: Path):
    target = tmp_path / "a.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")

    out = apply_patch(tmp_path, [
        {"path": "a.txt", "old_string": "alpha", "new_string": "A"},
        {"path": "a.txt", "old_string": "beta", "new_string": "B"},
    ])

    assert out == "Applied 2 replacement(s) across 1 file(s): a.txt"
    assert target.read_text(encoding="utf-8") == "A\nB\n"


def test_apply_patch_replace_all_and_single_match_guard(tmp_path: Path):
    target = tmp_path / "a.txt"
    target.write_text("x x\n", encoding="utf-8")

    err = apply_patch(tmp_path, [{
        "path": "a.txt", "old_string": "x", "new_string": "y",
    }])
    assert "found 2 times" in err
    assert target.read_text(encoding="utf-8") == "x x\n"

    out = apply_patch(tmp_path, [{
        "path": "a.txt", "old_string": "x", "new_string": "y", "replace_all": True,
    }])
    assert "Applied 2 replacement(s)" in out
    assert target.read_text(encoding="utf-8") == "y y\n"


def test_apply_patch_preflight_failure_leaves_files_untouched(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("first\n", encoding="utf-8")
    b.write_text("second\n", encoding="utf-8")

    out = apply_patch(tmp_path, [
        {"path": "a.txt", "old_string": "first", "new_string": "changed"},
        {"path": "b.txt", "old_string": "missing", "new_string": "changed"},
    ])

    assert "Error: edit 2: old_string not found" in out
    assert a.read_text(encoding="utf-8") == "first\n"
    assert b.read_text(encoding="utf-8") == "second\n"


def test_apply_patch_rolls_back_when_a_later_write_fails(tmp_path: Path, monkeypatch):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("a0\n", encoding="utf-8")
    b.write_text("b0\n", encoding="utf-8")
    real_atomic_write = patch_module._atomic_write
    failed_once = False

    def fake_atomic_write(path: Path, data: bytes, mode: int) -> None:
        nonlocal failed_once
        if path.name == "b.txt" and not failed_once:
            failed_once = True
            raise OSError("simulated write failure")
        real_atomic_write(path, data, mode)

    monkeypatch.setattr(patch_module, "_atomic_write", fake_atomic_write)

    out = apply_patch(tmp_path, [
        {"path": "a.txt", "old_string": "a0", "new_string": "a1"},
        {"path": "b.txt", "old_string": "b0", "new_string": "b1"},
    ])

    assert "Error: failed to write patch" in out
    assert a.read_text(encoding="utf-8") == "a0\n"
    assert b.read_text(encoding="utf-8") == "b0\n"


def test_apply_patch_honors_cancellation_before_and_during_writes(tmp_path: Path, monkeypatch):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("a0\n", encoding="utf-8")
    b.write_text("b0\n", encoding="utf-8")
    edits = [
        {"path": "a.txt", "old_string": "a0", "new_string": "a1"},
        {"path": "b.txt", "old_string": "b0", "new_string": "b1"},
    ]

    pre_token = CancelToken()
    pre_token.cancel()
    assert apply_patch(tmp_path, edits, cancel_token=pre_token) == "[cancelled]"
    assert a.read_text(encoding="utf-8") == "a0\n"

    token = CancelToken()
    real_atomic_write = patch_module._atomic_write

    def fake_atomic_write(path: Path, data: bytes, mode: int) -> None:
        real_atomic_write(path, data, mode)
        if path.name == "a.txt":
            token.cancel()

    monkeypatch.setattr(patch_module, "_atomic_write", fake_atomic_write)

    assert apply_patch(tmp_path, edits, cancel_token=token) == "[cancelled]"
    assert a.read_text(encoding="utf-8") == "a0\n"
    assert b.read_text(encoding="utf-8") == "b0\n"


def test_apply_patch_rejects_paths_outside_workspace(tmp_path: Path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("old\n", encoding="utf-8")
    try:
        out = apply_patch(tmp_path, [{
            "path": str(outside), "old_string": "old", "new_string": "new",
        }])

        assert "Path escapes workspace" in out
        assert outside.read_text(encoding="utf-8") == "old\n"
    finally:
        outside.unlink(missing_ok=True)


def test_apply_patch_respects_project_folder_guard(tmp_path: Path):
    out = apply_patch(tmp_path, [{
        "path": ".cody/note.md", "old_string": "old", "new_string": "new",
    }])
    assert ".cody/ project folder is not initialized" in out

    project = tmp_path / ".cody"
    project.mkdir()
    target = project / "note.md"
    target.write_text("old\n", encoding="utf-8")

    out = apply_patch(tmp_path, [{
        "path": ".cody/note.md", "old_string": "old", "new_string": "new",
    }])
    assert "Applied 1 replacement(s)" in out
    assert target.read_text(encoding="utf-8") == "new\n"


def test_apply_patch_rejects_binary_and_oversized_files(tmp_path: Path, monkeypatch):
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\xff\xfeold")
    out = apply_patch(tmp_path, [{
        "path": "binary.txt", "old_string": "old", "new_string": "new",
    }])
    assert "not valid UTF-8" in out
    assert binary.read_bytes() == b"\xff\xfeold"

    target = tmp_path / "small.txt"
    target.write_text("old", encoding="utf-8")
    monkeypatch.setattr(patch_module, "MAX_FILE_BYTES", 2)
    out = apply_patch(tmp_path, [{
        "path": "small.txt", "old_string": "old", "new_string": "new",
    }])
    assert "File too large" in out
    assert target.read_text(encoding="utf-8") == "old"


def test_apply_patch_registry_validation_and_dispatch(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build")

    assert "edits must be an array" in reg.dispatch("apply_patch", {"edits": "nope"})
    assert "edits must contain at most" in reg.dispatch("apply_patch", {"edits": [{}] * 21})
    assert "edits[0].path must be a string" in reg.dispatch("apply_patch", {
        "edits": [{"path": 42, "old_string": "a", "new_string": "b"}],
    })
    assert "edits[0].replace_all must be a boolean" in reg.dispatch("apply_patch", {
        "edits": [{"path": "a.txt", "old_string": "a", "new_string": "b", "replace_all": "true"}],
    })

    target = tmp_path / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    out = reg.dispatch("apply_patch", json.dumps({
        "edits": [{"path": "a.txt", "old_string": "old", "new_string": "new"}],
    }))
    assert "Applied 1 replacement(s)" in out
    assert target.read_text(encoding="utf-8") == "new\n"

    token = CancelToken()
    token.cancel()
    reg.cancel_token = token
    assert reg.dispatch("apply_patch", {
        "edits": [{"path": "a.txt", "old_string": "new", "new_string": "older"}],
    }) == "[cancelled]"
    assert target.read_text(encoding="utf-8") == "new\n"
