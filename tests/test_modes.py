from pathlib import Path

import pytest

from cody.cli import Session
from cody.config import Config
from cody.project import initialize
from cody.prompts import build_system_prompt, mode_reminder
from fake_ui import FakeUI
from cody.llm import LLMClient
from types import SimpleNamespace


class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None, on_reasoning=None, on_stream_reset=None):
        self.calls.append([dict(m) for m in messages])
        return SimpleNamespace(message={"role":"assistant","content":"ok"})


def test_plan_mode_exposes_only_mode_specific_tools(tmp_path: Path):
    cfg = Config()
    ui = FakeUI()
    s = Session(config=cfg, llm=FakeLLM(), cwd=tmp_path, ui=ui, verbose=False)
    assert s.mode == "plan"
    names = [t["function"]["name"] for t in s.agent.tools.specs()]
    assert names == [
        "file_read", "file_read_batch", "image_read", "file_info", "glob", "grep", "list_dir",
        "git_status", "git_diff", "git_log", "git_show",
        "web_search_exa", "web_fetch_exa",
        "plan_write", "plan_edit", "plan_delete", "ask_user", "subagent",
    ]
    assert "file_write" not in names
    assert "file_edit" not in names
    assert "apply_patch" not in names
    assert "file_delete" not in names
    assert "file_move" not in names
    assert "file_copy" not in names
    assert "run_shell" not in names

    (tmp_path / ".cody").mkdir()

    # A hallucinated shell call has no PLAN handler at all.
    hidden_shell = s.agent.tools.dispatch("run_shell", {"command": "printf hi"})
    assert "not available in PLAN mode" in hidden_shell

    # Even a hallucinated general write call is rejected before it reaches a handler.
    hidden = s.agent.tools.dispatch("file_write", {"path": "src/a.py", "content": "x"})
    assert "not available in PLAN mode" in hidden
    hidden_patch = s.agent.tools.dispatch("apply_patch", {"edits": []})
    assert "not available in PLAN mode" in hidden_patch
    assert not (tmp_path / "src").exists()

    # Plan-scoped tools can write planning artifacts only.
    out = s.agent.tools.dispatch("plan_write", {"path": ".cody/plans/plan.md", "content": "# Plan"})
    assert "Wrote" in out
    assert (tmp_path / ".cody/plans/plan.md").exists()

    edited = s.agent.tools.dispatch("plan_edit", {
        "path": ".cody/plans/plan.md",
        "old_string": "# Plan",
        "new_string": "# Revised",
    })
    assert "Replaced 1 occurrence" in edited

    # Plan-scoped delete removes an allowed planning artifact.
    deleted = s.agent.tools.dispatch("plan_delete", {"path": ".cody/plans/plan.md"})
    assert "Deleted" in deleted
    assert not (tmp_path / ".cody/plans/plan.md").exists()

    # Deleting project.md and progress.md is also allowed.
    s.agent.tools.dispatch("plan_write", {"path": ".cody/project.md", "content": "# Project\n"})
    s.agent.tools.dispatch("plan_delete", {"path": ".cody/project.md"})
    assert not (tmp_path / ".cody/project.md").exists()
    s.agent.tools.dispatch("plan_write", {"path": ".cody/progress.md", "content": "# Progress\n"})
    s.agent.tools.dispatch("plan_delete", {"path": ".cody/progress.md"})
    assert not (tmp_path / ".cody/progress.md").exists()

    # Deleting a non-plan file is rejected.
    (tmp_path / ".cody/plans/scratch.md").write_text("x", encoding="utf-8")
    err = s.agent.tools.dispatch("plan_delete", {"path": "scratch.md"})
    assert "PLAN mode can only write" in err
    assert (tmp_path / ".cody/plans/scratch.md").exists()

    ctx = s.agent.tools.dispatch("plan_write", {"path": ".cody/project.md", "content": "# Project\n"})
    assert "Wrote" in ctx
    prog = s.agent.tools.dispatch("plan_write", {"path": ".cody/progress.md", "content": "# Progress\n"})
    assert "Wrote" in prog

    err = s.agent.tools.dispatch("plan_write", {"path": "src/a.py", "content": "x"})
    assert "PLAN mode can only write" in err

    legacy = s.agent.tools.dispatch("plan_write", {"path": ".cody/context.md", "content": "legacy"})
    assert "PLAN mode can only write" in legacy
    assert not (tmp_path / ".cody" / "context.md").exists()

    s.set_mode("build", ui)
    build_names = [t["function"]["name"] for t in s.agent.tools.specs()]
    assert build_names == [
        "file_read", "file_read_batch", "image_read", "file_info", "glob", "grep", "list_dir",
        "git_status", "git_diff", "git_log", "git_show",
        "web_search_exa", "web_fetch_exa",
        "file_write", "file_edit", "apply_patch",
        "file_delete", "file_move", "file_copy", "run_shell",
        "run_tests", "lint", "subagent",
    ]
    assert "plan_write" not in build_names
    assert "plan_edit" not in build_names
    assert "ask_user" not in build_names
    hidden_build = s.agent.tools.dispatch("plan_write", {"path": ".cody/plans/plan.md", "content": "x"})
    assert "not available in BUILD mode" in hidden_build
    hidden_ask = s.agent.tools.dispatch("ask_user", {"question": "ok?"})
    assert "not available in BUILD mode" in hidden_ask

    out2 = s.agent.tools.dispatch("file_write", {"path": "src/a.py", "content": "x"})
    assert "Wrote" in out2


def test_build_shell_runs_without_confirmation(tmp_path: Path):
    ui = FakeUI()
    s = Session(config=Config(), llm=FakeLLM(), cwd=tmp_path, ui=ui, verbose=False)
    s.set_mode("build", ui)

    out = s.agent.tools.dispatch("run_shell", {"command": "printf hi"})

    assert "hi" in out
    assert "denied by user" not in out


def test_mode_switch_repeats_mode_on_next_request(tmp_path: Path):
    ui = FakeUI()
    llm = FakeLLM()
    s = Session(config=Config(), llm=llm, cwd=tmp_path, ui=ui, verbose=False)

    s.set_mode("build", ui)
    s.handle_input("first after switch", ui, run_id=1)

    sent = llm.calls[0]
    assert "You are in BUILD mode." in sent[0]["content"]
    assert sent[-1]["role"] == "user"
    assert sent[-1]["content"] == f"first after switch\n\n{mode_reminder('build')}"
    # The reminder is request-only; stored history stays clean.
    assert not any(
        mode_reminder('build') in str(m.get("content")) for m in s.messages
    )
    assert any(
        m.get("role") == "user" and m.get("content") == "first after switch"
        for m in s.messages
    )

    # Only the first turn after a switch needs the reminder.
    s.handle_input("second", ui, run_id=2)
    second_users = [m for m in llm.calls[1] if m.get("role") == "user"]
    assert second_users[-1]["content"] == "second"
    assert mode_reminder('build') not in str(second_users[-1]["content"])


def test_mode_switch_preserves_session(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    ui = FakeUI()
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    monkeypatch.setattr(LLMClient, "get_props", lambda self: {})
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui, )
    old_id = s.session_id
    s.messages.append({"role":"user","content":"plan this"})
    s.save_current_session()
    s.set_mode("build", ui)
    assert s.session_id == old_id
    assert s.mode == "build"
    assert any(m.get("content") == "plan this" for m in s.messages if m.get("role") == "user")
    assert s.messages[0]["role"] == "system"


def test_plan_prompt_does_not_advertise_general_write_tools(tmp_path: Path):
    prompt = build_system_prompt(tmp_path, mode="plan")
    assert "You are in PLAN mode." in prompt
    assert "Stay in PLAN mode until the user switches modes." in prompt
    assert "Project files you may write" in prompt
    assert "Shell is not available." in prompt
    assert "permission-controlled" not in prompt
    assert "ask_user" in prompt
    assert "git_status" in prompt
    assert "git_diff" in prompt
    assert "file_write" not in prompt
    assert "file_edit" not in prompt
    assert "apply_patch" not in prompt


def test_build_prompt_advertises_apply_patch(tmp_path: Path):
    prompt = build_system_prompt(tmp_path, mode="build")

    assert "apply_patch" in prompt


@pytest.mark.parametrize("mode", ["plan", "build"])
def test_prompt_includes_learned_memory_rules(tmp_path: Path, mode: str):
    prompt = build_system_prompt(tmp_path, mode=mode)
    assert "Learned project memory" in prompt
    assert "`.cody/project.md` is durable project memory" in prompt
    assert "prune stale or superseded entries" in prompt
    assert "Never record secrets" in prompt


@pytest.mark.parametrize("mode", ["plan", "build"])
def test_prompt_carries_vision_pixel_arrival_guidance(tmp_path: Path, mode: str):
    """The trusted system-prompt channel must carry the vision guidance.

    Research (0.98.4): directives in tool results are an untrusted channel and
    get discounted/flagged, so the anti-self-doubt guidance lives in the system
    prompt instead. Sub-agents get the same guidance via build_subagent_prompt.
    """
    prompt = build_system_prompt(tmp_path, mode=mode)
    assert "vision check passed" in prompt
    assert "metadata stub by design" in prompt
    assert "Never claim `image_read` is broken" in prompt


def test_subagent_prompt_carries_vision_pixel_arrival_guidance(tmp_path: Path):
    from cody.prompts import build_subagent_prompt

    prompt = build_subagent_prompt(tmp_path, mode="build")
    assert "vision check passed" in prompt
    assert "metadata stub by design" in prompt
    assert "Never claim `image_read` is broken" in prompt
