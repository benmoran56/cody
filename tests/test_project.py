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
# ---------------------------------------------------------------------------
# Batch 3 (test audit): AGENTS.md inclusion in project context (M3), and
# annotation of the legacy console init helpers (W4).
# ---------------------------------------------------------------------------


def test_load_project_context_includes_agents_md(tmp_path: Path):
    """AGENTS.md is part of the project context, not just .cody/project.md.

    AGENTS.md documents repo-wide guidance; dropping it would silently change
    the system prompt for every workspace that relies on it.
    """
    (tmp_path / "AGENTS.md").write_text("Use PYTHONPATH=src for tests.\n",
                                        encoding="utf-8")
    ctx = load_project_context(tmp_path)

    assert ctx is not None
    assert "# AGENTS.md" in ctx
    assert "Use PYTHONPATH=src for tests." in ctx
    # It also reaches the assembled system prompt.
    prompt = build_system_prompt(tmp_path, project_context=ctx)
    assert "Use PYTHONPATH=src for tests." in prompt


def test_load_project_context_joins_agents_and_project(tmp_path: Path):
    """Both files contribute, in order (AGENTS.md first, then .cody/project.md)."""
    initialize(tmp_path)
    (tmp_path / "AGENTS.md").write_text("AGENTS RULE", encoding="utf-8")
    (tmp_path / ".cody" / "project.md").write_text("PROJECT RULE", encoding="utf-8")

    ctx = load_project_context(tmp_path)

    assert ctx is not None
    assert "AGENTS RULE" in ctx
    assert "PROJECT RULE" in ctx
    assert ctx.index("AGENTS RULE") < ctx.index("PROJECT RULE")


def test_load_project_context_skips_empty_agents_md(tmp_path: Path):
    """An empty or whitespace-only AGENTS.md contributes no section."""
    (tmp_path / "AGENTS.md").write_text("   \n\n  ", encoding="utf-8")
    ctx = load_project_context(tmp_path)
    assert ctx is None


def test_load_project_context_returns_none_when_nothing_present(tmp_path: Path):
    """No AGENTS.md and no .cody/project.md means no context (None)."""
    assert load_project_context(tmp_path) is None


def test_load_project_context_tolerates_unreadable_agents_md(tmp_path: Path):
    """An OSError reading AGENTS.md is swallowed, not propagated.

    A permission error on one file must not break startup for the whole context.
    """
    agents = tmp_path / "AGENTS.md"
    agents.write_text("RULE", encoding="utf-8")

    def boom(_self, *_a, **_k):
        raise OSError("permission denied")

    original = Path.read_text
    Path.read_text = boom  # type: ignore[method-assign]
    try:
        ctx = load_project_context(tmp_path)
    finally:
        Path.read_text = original  # type: ignore[method-assign]

    assert ctx is None


# --- Legacy console init helpers (kept while cli.py still calls them) -------
# ensure_initialized is legacy: initialization now happens through the TUI
# prompt (AGENTS.md marks these helpers legacy). These tests pin the existing
# behaviour until the helpers are removed, at which point they go too.