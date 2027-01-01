import json
from pathlib import Path

from cody.sessions import (
    SessionMeta,
    delete_session,
    get_session_config_overlay,
    list_sessions,
    load_session,
    new_session_id,
    rename_session,
    save_session,
    sessions_dir,
    set_session_config_overlay,
)
from cody.agent import Agent
from cody.llm import LLMClient
from cody.tools import ToolRegistry
from fake_ui import FakeUI
from cody.cli import Session
from cody.config import Config
from cody.project import initialize
import pytest


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """Keep Session construction off the network for every test in this file.

    Session.__init__ builds an agent, which probes the server for vision
    capability (cli._build_agent -> LLMClient.vision_supported -> get_props ->
    GET /props). These tests use an unroutable base_url on purpose, so that probe
    burns the full connection-retry backoff (1s+2s+4s ≈ 7s per Session) before
    falling through to /v1/models — which is why this file took minutes.
    Stubbing the entry points keeps the tests hermetic and fast.
    """
    from cody import llm as llm_mod

    monkeypatch.setattr(llm_mod.LLMClient, "list_models_raw", lambda self: [])
    monkeypatch.setattr(llm_mod.LLMClient, "get_props",
                        lambda self: {}, raising=False)


def test_save_and_list_sessions(tmp_path: Path):
    initialize(tmp_path)
    sid = new_session_id()
    meta = SessionMeta(id=sid, title="Test", created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model="m", base_url="http://x/v1", mode="plan")
    save_session(tmp_path, meta, [{"role":"system","content":"s"},{"role":"user","content":"hi"}], agent_usage={"context_used":10})
    sessions = list_sessions(tmp_path)
    assert sessions and sessions[0]["id"] == sid
    data = load_session(tmp_path, sid)
    assert data["meta"]["title"] == "Test"
    assert data["messages"][1]["content"] == "hi"


def test_session_config_overlay_round_trip(tmp_path: Path):
    initialize(tmp_path)
    sid = new_session_id()
    meta = SessionMeta(id=sid, title="T", created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model="m", base_url="http://x/v1", mode="plan")
    save_session(tmp_path, meta, [], agent_usage={})
    # Legacy session: no overlay field, getter returns {}.
    assert get_session_config_overlay(tmp_path, sid) == {}
    # Set an overlay.
    assert set_session_config_overlay(tmp_path, sid, {"temperature": 0.2, "stream": False})
    data = load_session(tmp_path, sid)
    assert data["config_overlay"] == {"temperature": 0.2, "stream": False}
    assert get_session_config_overlay(tmp_path, sid) == {"temperature": 0.2, "stream": False}
    # Clear removes the field entirely.
    assert set_session_config_overlay(tmp_path, sid, None)
    data = load_session(tmp_path, sid)
    assert "config_overlay" not in data
    assert get_session_config_overlay(tmp_path, sid) == {}


def test_save_session_preserves_existing_overlay(tmp_path: Path):
    """Regression: save_session rebuilds the file from scratch, so a later
    save (exit, mode switch, /compact, rename) must not silently drop a
    config_overlay saved via set_session_config_overlay."""
    initialize(tmp_path)
    sid = new_session_id()
    meta = SessionMeta(id=sid, title="T", created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model="m", base_url="http://x/v1", mode="plan")
    save_session(tmp_path, meta, [], agent_usage={})
    assert set_session_config_overlay(tmp_path, sid, {"temperature": 0.2})

    # Any subsequent save_session (new messages, new usage, rename) keeps it.
    meta.title = "Renamed"
    meta.updated_at = 3.0
    save_session(tmp_path, meta, [{"role": "user", "content": "hi"}], agent_usage={"context_used": 5})
    data = load_session(tmp_path, sid)
    assert data["config_overlay"] == {"temperature": 0.2}
    assert data["meta"]["title"] == "Renamed"
    assert data["messages"] == [{"role": "user", "content": "hi"}]

    # Clearing still works through set_session_config_overlay(None).
    assert set_session_config_overlay(tmp_path, sid, None)
    save_session(tmp_path, meta, [{"role": "user", "content": "hi again"}])
    assert "config_overlay" not in load_session(tmp_path, sid)


def test_session_config_overlay_missing_session(tmp_path: Path):
    initialize(tmp_path)
    # Setting on a nonexistent session is a no-op (returns False), never raises.
    assert set_session_config_overlay(tmp_path, new_session_id(), {"temperature": 0.2}) is False
    assert get_session_config_overlay(tmp_path, new_session_id()) == {}


def test_session_resume_loads_messages(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    ui = FakeUI()
    # Avoid real network calls for context limit refresh
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui, )
    s.messages.append({"role":"user","content":"hello"})
    s.messages.append({"role":"assistant","content":"world"})
    s.input_history = ["/model", "hello"]
    s.save_current_session()
    sid = s.session_id

    s2 = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui, )
    ok = s2.load_session_by_id(sid, ui)
    assert ok
    assert s2.session_id == sid
    assert any(m.get("content") == "hello" for m in s2.messages)
    assert s2.input_history == ["/model", "hello"]


def test_resume_uses_fresh_context_limit_not_saved_usage(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    ui = FakeUI()
    monkeypatch.setattr(
        LLMClient,
        "list_models_raw",
        lambda self: [{"id": "m", "meta": {"n_ctx": 65536}}],
    )
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    sid = new_session_id()
    meta = SessionMeta(
        id=sid, title="t", created_at=1.0, updated_at=2.0, cwd=str(tmp_path),
        model="m", base_url=cfg.base_url, mode="plan",
    )
    save_session(
        tmp_path,
        meta,
        [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}],
        agent_usage={"context_used": 65402, "context_limit": 98304, "estimated": False},
    )

    s2 = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    assert s2.load_session_by_id(sid, ui)
    assert s2.agent.context_limit == 65536
    assert s2.agent.last_usage["context_limit"] == 65536
    assert abs(s2.agent.last_usage["context_pct"] - 65402 / 65536 * 100.0) < 0.01


def test_resume_applies_session_config_overlay(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m", temperature=1.0)
    ui = FakeUI()
    monkeypatch.setattr(
        LLMClient,
        "list_models_raw",
        lambda self: [{"id": "m", "meta": {"n_ctx": 65536}}],
    )
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    sid = new_session_id()
    meta = SessionMeta(
        id=sid, title="t", created_at=1.0, updated_at=2.0, cwd=str(tmp_path),
        model="m", base_url=cfg.base_url, mode="plan",
    )
    save_session(tmp_path, meta, [{"role": "user", "content": "hi"}], agent_usage={})
    # The session overrides temperature (and only temperature).
    assert set_session_config_overlay(tmp_path, sid, {"temperature": 0.2})

    s2 = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    assert s2.load_session_by_id(sid, ui)
    # Overlay applied on top of the global config...
    assert s2.config.temperature == 0.2
    # ...other fields untouched.
    assert s2.config.model == "m"
    assert s2._session_config_overlay == {"temperature": 0.2}
    # The notice went to the UI.
    assert any("Session config applied" in m for m in ui.infos)


def test_resume_without_overlay_keeps_global_config(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m", temperature=1.0)
    ui = FakeUI()
    monkeypatch.setattr(
        LLMClient,
        "list_models_raw",
        lambda self: [{"id": "m", "meta": {"n_ctx": 65536}}],
    )
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    sid = new_session_id()
    meta = SessionMeta(
        id=sid, title="t", created_at=1.0, updated_at=2.0, cwd=str(tmp_path),
        model="m", base_url=cfg.base_url, mode="plan",
    )
    save_session(tmp_path, meta, [{"role": "user", "content": "hi"}], agent_usage={})

    s2 = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    assert s2.load_session_by_id(sid, ui)
    assert s2.config.temperature == 1.0
    assert s2._session_config_overlay == {}


class ModelRefreshLLM:
    def __init__(self):
        self.model_calls = 0

    def list_models_raw(self):
        self.model_calls += 1
        return [{"id": "m", "meta": {"n_ctx": 4096}}]

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        from types import SimpleNamespace
        return SimpleNamespace(
            message={"role": "assistant", "content": "ok"},
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            elapsed_s=0.1,
            raw={},
        )


def test_each_run_refreshes_context_limit(tmp_path: Path):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    ui = FakeUI()
    llm = ModelRefreshLLM()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui)
    calls_before = llm.model_calls

    s.handle_input("hello", ui)

    assert llm.model_calls == calls_before + 1
    assert s.agent.context_limit == 4096


def test_clear_after_run_persists_session(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    ui = FakeUI()
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui, )
    s.messages.append({"role":"user","content":"hello"})
    s.session_title = "hello"
    s.save_current_session()
    sid = s.session_id
    s._clear_after_run()
    data = load_session(tmp_path, sid)
    assert data["meta"]["title"] == "New session"
    assert len(data["messages"]) == 1
    assert data["messages"][0]["role"] == "system"


def test_delete_and_rename_session(tmp_path: Path, monkeypatch):
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    ui = FakeUI()
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    s.save_current_session()
    sid = s.session_id
    assert rename_session(tmp_path, sid, "Renamed")
    data = load_session(tmp_path, sid)
    assert data["meta"]["title"] == "Renamed"


def _meta(session_id: str, title: str = "A") -> SessionMeta:
    return SessionMeta(
        id=session_id,
        title=title,
        created_at=1.0,
        updated_at=1.0,
        cwd="/tmp",
        model="m",
        base_url="http://localhost:1/v1",
        mode="plan",
    )


def test_delete_and_rename_reject_missing_and_invalid_ids(tmp_path):
    """Missing and malformed ids report False rather than raising.

    delete_session/rename_session funnel _session_path() through a try/except,
    so a traversal id must not escape as an exception, and a merely-absent id
    must be a quiet False (the /sessions picker relies on this).
    """
    save_session(tmp_path, _meta("a1"), [{"role": "user", "content": "hi"}])

    # Absent but well-formed ids.
    assert delete_session(tmp_path, "zzzz") is False
    assert rename_session(tmp_path, "zzzz", "Nope") is False
    # Malformed / traversing ids must not raise.
    assert delete_session(tmp_path, "../escape") is False
    assert delete_session(tmp_path, "") is False
    assert rename_session(tmp_path, "../escape", "Nope") is False
    # The real session is untouched by all of the above.
    assert [s["id"] for s in list_sessions(tmp_path)] == ["a1"]


def test_rename_session_blank_title_keeps_existing(tmp_path):
    """A blank rename keeps the current title instead of blanking it."""
    save_session(
        tmp_path, _meta("a1", "Keep me"), [{"role": "user", "content": "hi"}]
    )
    assert rename_session(tmp_path, "a1", "   ") is True
    assert list_sessions(tmp_path)[0]["title"] == "Keep me"
    # create another and delete
    s2id = new_session_id()
    meta = SessionMeta(id=s2id, title="x", created_at=1.0, updated_at=1.0, cwd=str(tmp_path), model="m", base_url="u", mode="plan")
    save_session(tmp_path, meta, [{"role":"system","content":"s"}])
    assert delete_session(tmp_path, s2id)
    assert load_session(tmp_path, s2id) is None


class PickerUI(FakeUI):
    def __init__(self):
        super().__init__()
        self.pickers = []
        self.confirm_prompts = []
        self.confirm_result = True

    def pick_option(self, title, options, current=0):
        self.pickers.append((title, list(options), current))
        return 0

    def confirm(self, prompt):
        self.confirm_prompts.append(prompt)
        return True


def _make_session_for_sessions_tests(tmp_path: Path, monkeypatch, ui: FakeUI) -> Session:
    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    return Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)


def test_sessions_delete_current_is_rejected(tmp_path: Path, monkeypatch):
    ui = FakeUI()
    s = _make_session_for_sessions_tests(tmp_path, monkeypatch, ui)
    s.save_current_session()
    sid = s.session_id

    s.handle_input(f"/sessions delete {sid}", ui)

    assert ui.errors == ["Cannot delete the active session. Switch sessions or /new first."]
    assert load_session(tmp_path, sid) is not None


def test_sessions_delete_picker_hides_active_session(tmp_path: Path, monkeypatch):
    ui = PickerUI()
    s = _make_session_for_sessions_tests(tmp_path, monkeypatch, ui)
    s.save_current_session()
    current_id = s.session_id
    other_id = new_session_id()
    meta = SessionMeta(
        id=other_id,
        title="Other",
        created_at=1.0,
        updated_at=3.0,
        cwd=str(tmp_path),
        model="m",
        base_url="u",
        mode="plan",
    )
    save_session(tmp_path, meta, [{"role": "system", "content": "s"}])

    s.handle_input("/sessions delete", ui)

    assert ui.pickers
    title, options, _ = ui.pickers[0]
    assert title == "Delete session"
    assert any(other_id in option for option in options)
    assert not any(current_id in option for option in options)
    assert ui.confirm_prompts == [f"Delete session {other_id}?"]
    assert load_session(tmp_path, other_id) is None
    assert load_session(tmp_path, current_id) is not None


def test_sessions_delete_picker_reports_no_other_sessions(tmp_path: Path, monkeypatch):
    ui = PickerUI()
    s = _make_session_for_sessions_tests(tmp_path, monkeypatch, ui)
    s.save_current_session()

    s.handle_input("/sessions delete", ui)

    assert ui.pickers == []
    assert "No other sessions to delete." in ui.infos

from cody.sessions import validate_session_id, _session_path, save_session, load_session, SessionMeta


def test_validate_session_id_rejects_traversal(tmp_path):
    import pytest
    for bad in ["../x", "..\\x", "a/b", "a\\b", "", ".", "..", " "]:
        with pytest.raises(ValueError):
            validate_session_id(bad)


def test_session_path_stays_inside_sessions_dir(tmp_path):
    import pytest
    with pytest.raises(Exception):
        _session_path(tmp_path, "../../etc/passwd")


def test_clear_resets_history_context_and_transcript(tmp_path: Path, monkeypatch):
    from cody.ui.tui import Line, TuiUI

    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    ui = TuiUI(model="m", base_url=cfg.base_url, cwd=str(tmp_path), verbose=False)
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)

    def seed():
        s.input_history = ["old prompt"]
        ui.state.input_history = ["old prompt"]
        s.agent.last_usage = {"context_used": 5000, "context_limit": 8192,
                              "estimated": False}
        ui.state.ctx_used = 5000
        ui.state.ctx_limit = 8192
        ui.state.ctx_estimated = False
        ui.state.tok_s = 12.0
        ui.state.lines = [Line("old transcript", "user")]

    def assert_reset():
        assert s.input_history == []
        assert ui.state.input_history == []
        assert s.agent.last_usage is None
        assert ui.state.ctx_used == 0
        assert ui.state.ctx_estimated is True
        assert ui.state.tok_s == 0.0

    # _clear_after_run is the post-run reset that /clear delegates to.
    seed()
    s._clear_after_run()
    assert_reset()

    seed()
    ui.state.lines = [Line("old transcript", "user")]
    assert s.handle_input("/clear", ui) is True
    assert_reset()
    assert ui.state.lines == []


def test_new_session_clears_transcript_lines(tmp_path: Path, monkeypatch):
    from cody.ui.tui import Line, TuiUI

    initialize(tmp_path)
    cfg = Config(base_url="http://localhost:1/v1", model="m")
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [])
    ui = TuiUI(model="m", base_url=cfg.base_url, cwd=str(tmp_path), verbose=False)
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)

    ui.state.lines = [Line("old transcript", "user"), Line("old answer", "assistant")]
    s.input_history = ["old prompt"]

    assert s.handle_input("/new", ui) is True

    assert ui.state.lines == []
    assert s.input_history == []
# ---------------------------------------------------------------------------
# Batch 3 (test audit): session-store I/O edge cases (M4).
# ---------------------------------------------------------------------------


def test_load_session_tolerates_corrupt_json(tmp_path: Path):
    """A corrupt session file reads as None instead of raising.

    One damaged session must not break the resume picker or startup.
    """
    d = sessions_dir(tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    (d / "corrupt.json").write_text("{not json", encoding="utf-8")

    assert load_session(tmp_path, "corrupt") is None


def test_load_session_tolerates_non_object_json(tmp_path: Path):
    """Valid JSON that is not an object (e.g. a list) reads as None."""
    d = sessions_dir(tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    (d / "listy.json").write_text("[1, 2, 3]", encoding="utf-8")

    assert load_session(tmp_path, "listy") is None


def test_list_sessions_skips_corrupt_and_non_object(tmp_path: Path):
    """Corrupt files are skipped; the healthy sessions still list."""
    save_session(tmp_path, _meta("good1", "Good one"),
                 [{"role": "user", "content": "hi"}])
    d = sessions_dir(tmp_path)
    (d / "broken.json").write_text("{oops", encoding="utf-8")
    (d / "arrayy.json").write_text("[1,2,3]", encoding="utf-8")

    ids = [m["id"] for m in list_sessions(tmp_path)]

    assert ids == ["good1"]


def test_list_sessions_sorts_by_updated_at_descending(tmp_path: Path):
    """Most recently updated session comes first (the picker relies on this)."""
    for sid, updated in (("old", 100.0), ("newest", 300.0), ("middle", 200.0)):
        meta = _meta(sid, sid)
        meta.updated_at = updated
        save_session(tmp_path, meta, [{"role": "user", "content": "hi"}])

    ids = [m["id"] for m in list_sessions(tmp_path)]

    assert ids == ["newest", "middle", "old"]


def test_list_sessions_falls_back_to_mtime_and_defaults(tmp_path: Path):
    """Missing meta fields are filled from the file and sane defaults.

    A hand-written or partially-written session file still needs to render in
    the picker without KeyError-ing on absent keys.
    """
    d = sessions_dir(tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    (d / "bare.json").write_text(json.dumps({"messages": []}), encoding="utf-8")

    metas = list_sessions(tmp_path)

    assert len(metas) == 1
    m = metas[0]
    assert m["id"] == "bare"                    # falls back to the file stem
    assert m["title"] == "Untitled session"
    assert m["mode"] == "plan"
    assert m["model"] == ""
    assert m["updated_at"] > 0
    assert m["created_at"] == m["updated_at"]


def test_save_session_is_atomic_and_leaves_no_tmp(tmp_path: Path):
    """save_session writes via tmp + replace, leaving no stray temp files."""
    save_session(tmp_path, _meta("a1"), [{"role": "user", "content": "hi"}])

    names = sorted(p.name for p in sessions_dir(tmp_path).iterdir())
    assert names == ["a1.json"], f"unexpected leftover files: {names}"