from pathlib import Path

import pytest

from cody.project import ensure_initialized, initialize, is_initialized, load_project_context
from cody.prompts import build_system_prompt
from cody.tools.files import file_write


def test_initialize_creates_templates(tmp_path: Path):
    pdir = initialize(tmp_path)
    assert pdir == tmp_path / ".cody"
    assert (pdir / "project.md").is_file()
    assert (pdir / "progress.md").is_file()
    assert is_initialized(tmp_path)


def test_project_template_seeds_learned_notes(tmp_path: Path):
    pdir = initialize(tmp_path)
    content = (pdir / "project.md").read_text(encoding="utf-8")
    assert "## Learned notes" in content
    assert "prune stale entries" in content


def test_load_project_context(tmp_path: Path):
    initialize(tmp_path)
    (tmp_path / ".cody" / "project.md").write_text("# Project\nUse pytest.\n", encoding="utf-8")
    ctx = load_project_context(tmp_path)
    assert ctx is not None
    assert "Use pytest." in ctx
    prompt = build_system_prompt(tmp_path, project_context=ctx)
    assert "Project context / instructions" in prompt
    assert "Use pytest." in prompt


def test_legacy_context_file_is_ignored(tmp_path: Path):
    initialize(tmp_path)
    (tmp_path / ".cody" / "context.md").write_text("LEGACY CONTEXT", encoding="utf-8")

    ctx = load_project_context(tmp_path)

    assert ctx is not None
    assert "LEGACY CONTEXT" not in ctx


def test_ensure_initialized_init_flag(tmp_path: Path):
    ok = ensure_initialized(tmp_path, init_flag=True)
    assert ok is True
    assert is_initialized(tmp_path)


def test_ensure_initialized_missing_returns_false(tmp_path: Path):
    ok = ensure_initialized(tmp_path, init_flag=False)
    assert ok is False
    assert not is_initialized(tmp_path)


def test_write_to_cody_requires_init(tmp_path: Path):
    with pytest.raises(ValueError, match="not initialized"):
        file_write(tmp_path, ".cody/progress.md", "hello")
