from pathlib import Path
from types import SimpleNamespace

from cody.cli import Session
from cody.config import Config
from cody.sessions import load_session
from fake_ui import FakeUI


class FakeLLM:
    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None):
        return SimpleNamespace(message={"role":"assistant","content":"ok"}, usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, elapsed_s=0.5, raw={})


def test_context_and_compact_commands(tmp_path: Path):
    ui = FakeUI()
    s = Session(config=Config(), llm=FakeLLM(), cwd=tmp_path, ui=ui, verbose=False)
    # seed usage
    s.agent.last_usage = {"context_used": 1234, "context_limit": 4096, "tok_s": 12.5, "estimated": False}
    msgs = []
    orig_info = ui.info
    try:
        ui.info = lambda m: msgs.append(m)
        s.handle_input('/context', ui)
        assert any('Context:' in m for m in msgs)
        msgs.clear()
        s.handle_input('/compact', ui)
    finally:
        ui.info = orig_info

    # /compact must actually summarise and persist — a non-crash assertion alone
    # would pass even if compaction silently did nothing.
    assert s.agent.last_usage is not None
    summary = [m for m in s.messages
               if m.get("role") == "system"
               and "auto-compacted" in str(m.get("content", ""))]
    assert summary, "compaction produced no anchored summary"
    data = load_session(tmp_path, s.session_id)
    assert data is not None
    assert any("auto-compacted" in str(m.get("content", ""))
               for m in data["messages"] if m.get("role") == "system")


def test_session_caps_agent_context_from_server_discovery(tmp_path: Path, monkeypatch):
    from cody.llm import LLMClient

    monkeypatch.setattr(
        LLMClient,
        "list_models_raw",
        lambda self: [{"id": "m", "meta": {"n_ctx": 262144}}],
    )
    # /props probe must not hit the network (vision detection runs at Session
    # build time).
    monkeypatch.setattr(LLMClient, "get_props", lambda self: {})
    cfg = Config(base_url="http://x/v1", model="m", agent_context=196608)
    ui = FakeUI()
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)

    assert s.agent.context_cap == 196608
    assert s.agent.context_limit == 196608


def test_cap_notice_not_repeated_on_mode_switch(tmp_path: Path, monkeypatch):
    from cody.llm import LLMClient

    monkeypatch.setattr(
        LLMClient,
        "list_models_raw",
        lambda self: [{"id": "m", "meta": {"n_ctx": 262144}}],
    )
    monkeypatch.setattr(LLMClient, "get_props", lambda self: {})
    cfg = Config(base_url="http://x/v1", model="m", agent_context=196608)
    ui = FakeUI()
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)

    def cap_notices() -> list:
        return [
            e for e in ui.events
            if e.type == "info" and "Capping context at 196608" in e.data.get("message", "")
        ]

    # The notice fires once at startup...
    assert len(cap_notices()) == 1
    # ...and stays silent across mode switches (the rebuilt agent inherits the
    # session-level "already announced" state).
    s.set_mode("build", ui)
    assert s.mode == "build"
    assert s.agent.context_limit == 196608
    assert len(cap_notices()) == 1


def test_session_without_cap_uses_full_server_context(tmp_path: Path, monkeypatch):
    from cody.llm import LLMClient

    monkeypatch.setattr(
        LLMClient,
        "list_models_raw",
        lambda self: [{"id": "m", "meta": {"n_ctx": 262144}}],
    )
    monkeypatch.setattr(LLMClient, "get_props", lambda self: {})
    cfg = Config(base_url="http://x/v1", model="m", agent_context=0)
    ui = FakeUI()
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)

    assert s.agent.context_cap == 0
    assert s.agent.context_limit == 262144


def test_compact_saves_session_immediately(tmp_path: Path):
    """/compact persists the compacted history right away — the session
    file reflects the summary without waiting for the next run or exit."""
    ui = FakeUI()
    s = Session(config=Config(), llm=FakeLLM(), cwd=tmp_path, ui=ui, verbose=False)
    s.messages.append({"role": "system", "content": "sys"})
    s.messages.append({"role": "user", "content": "hello"})
    s.messages.append({"role": "assistant", "content": "hi"})
    s.handle_input('/compact', ui)
    files = sorted((tmp_path / ".cody" / "sessions").glob("*.json"))
    assert files, "session file should exist immediately after /compact"
    import json
    data = json.loads(files[0].read_text())
    assert any(
        "auto-compacted" in str(m.get("content", ""))
        for m in data["messages"] if m.get("role") == "system"
    ), "compaction summary should be persisted"
