from pathlib import Path
from types import SimpleNamespace

import pytest

import cody.cli as cli
from cody.config import Config
from cody.llm import LLMError


def test_connect_with_discovery_falls_back(monkeypatch):
    cfg = Config(base_url="http://bad.local:8080/v1", model="")

    class BadClient:
        def __init__(self, base_url, timeout=120.0, connection_retries=3):
            self.base_url = base_url
            self.connection_retries = connection_retries
        def list_models(self):
            if "bad.local" in self.base_url:
                raise LLMError("Failed to connect to http://bad.local:8080/v1: refused")
            return ["m1"]

    monkeypatch.setattr(cli, "LLMClient", BadClient)
    monkeypatch.setattr(cli, "discover_server", lambda configured: SimpleNamespace(base_url="http://backup.local:8080/v1", models=["m1"]))
    llm = cli._connect_with_discovery(cfg)
    assert cfg.base_url == "http://backup.local:8080/v1"
    assert llm.base_url == "http://backup.local:8080/v1"


def test_case_insensitive_command_dispatch(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from cody.cli import Session
    from cody.config import Config
    from cody.llm import LLMClient
    from fake_ui import FakeUI

    cfg = Config(base_url='http://localhost:1/v1', model='m')
    ui = FakeUI()
    monkeypatch.setattr(LLMClient, 'list_models_raw', lambda self: [])
    monkeypatch.setattr(LLMClient, 'get_props', lambda self: {})
    s = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    called = {}
    monkeypatch.setattr(s, 'set_mode', lambda mode, ui: called.setdefault('mode', mode))
    s.handle_input('/BUILD', ui)
    assert called['mode'] == 'build'


def test_non_interactive_without_terminal_errors(tmp_path: Path, monkeypatch):
    class FakeLLM:
        pass

    monkeypatch.setattr(cli, "_connect_with_discovery", lambda cfg, **kwargs: FakeLLM())
    monkeypatch.setattr(cli, "load_config", lambda: Config())
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: False)
    monkeypatch.chdir(tmp_path)

    rc = cli.main()

    assert rc == 1
    assert not (tmp_path / ".cody").is_dir()


class _RefusingClient:
    def __init__(self, base_url, timeout=120.0, connection_retries=3):
        self.base_url = base_url
        self.connection_retries = connection_retries

    def list_models(self):
        raise LLMError(f"Failed to connect to {self.base_url}: connection refused")


def test_connect_with_discovery_manual_url_entry(monkeypatch, capsys):
    # Discovery fails; the user enters a URL manually and it probes OK.
    cfg = Config(base_url="http://bad.local:8080/v1", model="")
    monkeypatch.setattr(cli, "LLMClient", _RefusingClient)
    monkeypatch.setattr(cli, "discover_server", lambda configured: None)

    prompts: list[str] = []
    monkeypatch.setattr(
        cli, "_run_pick_modal",
        lambda cwd, title, prompt, options, default: (prompts.append(prompt), 0)[1],
    )
    monkeypatch.setattr(cli, "_run_text_prompt", lambda cwd, title, prompt, initial="": "http://good.local:9931/v1")
    monkeypatch.setattr(
        cli, "try_probing_candidates",
        lambda urls, timeout: SimpleNamespace(base_url=urls[0], models=["m1"]),
    )

    llm = cli._connect_with_discovery(
        cfg, interactive=True
    )

    assert cfg.base_url == "http://good.local:9931/v1"
    assert llm.base_url == "http://good.local:9931/v1"
    assert any("Enter manually" in " ".join(prompts) or "manually" in p for p in prompts)
    # Nothing goes to stdout: popups are TUI-only, no stale text on exit.
    assert capsys.readouterr().out == ""


def test_connect_with_discovery_manual_entry_cancel_raises(monkeypatch, capsys):
    cfg = Config(base_url="http://bad.local:8080/v1", model="")
    monkeypatch.setattr(cli, "LLMClient", _RefusingClient)
    monkeypatch.setattr(cli, "discover_server", lambda configured: None)
    # User picks "Exit" at the manual-entry popup.
    monkeypatch.setattr(cli, "_run_pick_modal", lambda cwd, title, prompt, options, default: 1)

    with pytest.raises(RuntimeError) as exc:
        cli._connect_with_discovery(
            cfg, interactive=True
        )

    assert "unreachable" in str(exc.value)
    # Unconfigured (no config file, no --base-url): no "Configured" wording.
    assert "Configured" not in str(exc.value)
    assert exc.value.__cause__ is not None  # original connection error preserved
    assert capsys.readouterr().out == ""


def test_connect_with_discovery_unconfigured_popup_omits_configured_text(monkeypatch, capsys):
    # No config file and no --base-url: nothing is configured, so the popup
    # must not claim a "Configured server" was unreachable.
    cfg = Config(base_url="http://bad.local:8080/v1", model="")
    monkeypatch.setattr(cli, "LLMClient", _RefusingClient)
    found = SimpleNamespace(base_url="http://backup.local:8080/v1", models=["m1"])
    monkeypatch.setattr(cli, "discover_server", lambda configured: found)

    seen: list[str] = []
    monkeypatch.setattr(
        cli, "_run_pick_modal",
        lambda cwd, title, prompt, options, default: (seen.append(prompt), 0)[1],
    )

    cli._connect_with_discovery(
        cfg, interactive=True
    )

    assert any("Discovered llama.cpp server" in p and "Configured" not in p for p in seen)
    assert capsys.readouterr().out == ""


def test_connect_with_discovery_configured_popup_keeps_prefix(monkeypatch):
    cfg = Config(base_url="http://bad.local:8080/v1", model="")
    monkeypatch.setattr(cli, "LLMClient", _RefusingClient)
    found = SimpleNamespace(base_url="http://backup.local:8080/v1", models=["m1"])
    monkeypatch.setattr(cli, "discover_server", lambda configured: found)

    seen: list[str] = []
    monkeypatch.setattr(
        cli, "_run_pick_modal",
        lambda cwd, title, prompt, options, default: (seen.append(prompt), 0)[1],
    )

    cli._connect_with_discovery(
        cfg,
        interactive=True, configured=True,
    )

    assert any("Configured server unreachable. Discovered llama.cpp server" in p for p in seen)


def test_connect_with_discovery_success_uses_popup_not_stdout(monkeypatch, capsys):
    cfg = Config(base_url="http://bad.local:8080/v1", model="")
    monkeypatch.setattr(cli, "LLMClient", _RefusingClient)
    found = SimpleNamespace(base_url="http://backup.local:8080/v1", models=["m1"])
    monkeypatch.setattr(cli, "discover_server", lambda configured: found)

    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        cli, "_run_pick_modal",
        lambda cwd, title, prompt, options, default: (seen.append((title, prompt)), 0)[1],
    )

    llm = cli._connect_with_discovery(
        cfg, interactive=True
    )

    assert cfg.base_url == "http://backup.local:8080/v1"
    assert llm.base_url == "http://backup.local:8080/v1"
    assert any("Discovered llama.cpp server" in prompt for _title, prompt in seen)
    assert capsys.readouterr().out == ""


def test_connect_with_discovery_non_interactive_stays_silent(monkeypatch, capsys):
    cfg = Config(base_url="http://bad.local:8080/v1", model="")
    monkeypatch.setattr(cli, "LLMClient", _RefusingClient)
    monkeypatch.setattr(cli, "discover_server", lambda configured: None)

    with pytest.raises(RuntimeError):
        cli._connect_with_discovery(
            cfg, interactive=False
        )

    assert capsys.readouterr().out == ""


def test_resolve_model_reports_via_ui_without_stdout(capsys):
    from fake_ui import FakeUI

    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    ui = FakeUI()
    cfg = Config(base_url="http://x/v1", model="gone")
    selected = cli.resolve_model(LLM(), cfg, ui=ui)

    assert selected == "m1"
    assert any("not found on server" in m for m in ui.infos)
    assert any("Using model: m1" in m for m in ui.infos)
    assert capsys.readouterr().out == ""


def test_resolve_model_without_ui_is_silent(capsys):
    class LLM:
        def list_models(self):
            return ["m1"]

    cfg = Config(base_url="http://x/v1", model="")
    assert cli.resolve_model(LLM(), cfg) == "m1"
    assert capsys.readouterr().out == ""


def test_resolve_model_picks_from_multiple_and_saves(tmp_path, monkeypatch):
    from fake_ui import FakeUI

    class LLM:
        def list_models(self):
            return ["m1", "m2", "m3"]

    picks = []
    saved = []

    def fake_pick(cwd, title, prompt, options, default_idx):
        picks.append((title, prompt, list(options), default_idx))
        return 2

    def fake_save(config):
        saved.append(config.model)
        return "/fake/config.json"

    monkeypatch.setattr(cli, "_run_pick_modal", fake_pick)
    monkeypatch.setattr(cli, "save_config", fake_save)
    ui = FakeUI()
    cfg = Config(base_url="http://x/v1", model="")
    assert cli.resolve_model(LLM(), cfg, ui=ui, cwd=tmp_path) == "m3"
    assert cfg.model == "m3"
    assert picks and picks[0][2] == ["m1", "m2", "m3"]
    assert saved == ["m3"]
    assert any("m3" in m for m in ui.infos)
    assert any("Saved config" in m for m in ui.infos)


def test_resolve_model_cancel_falls_back_without_saving(tmp_path, monkeypatch):
    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    def boom(config):
        raise AssertionError("save_config must not be called")

    # Cancelled/non-TTY pickers return default_idx; we pass -1 as "no choice".
    monkeypatch.setattr(cli, "_run_pick_modal", lambda cwd, title, prompt, options, default_idx: default_idx)
    monkeypatch.setattr(cli, "save_config", boom)
    cfg = Config(base_url="http://x/v1", model="")
    assert cli.resolve_model(LLM(), cfg, ui=None, cwd=tmp_path) == "m1"


def test_resolve_model_single_model_never_prompts(tmp_path, monkeypatch):
    from fake_ui import FakeUI

    def boom(*args, **kwargs):
        raise AssertionError("picker/save must not be called")

    monkeypatch.setattr(cli, "_run_pick_modal", boom)
    monkeypatch.setattr(cli, "save_config", boom)

    class LLM:
        def list_models(self):
            return ["only"]

    cfg = Config(base_url="http://x/v1", model="")
    assert cli.resolve_model(LLM(), cfg, ui=FakeUI(), cwd=tmp_path) == "only"


def test_resolve_model_valid_config_never_prompts(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("picker/save must not be called")

    monkeypatch.setattr(cli, "_run_pick_modal", boom)
    monkeypatch.setattr(cli, "save_config", boom)

    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    cfg = Config(base_url="http://x/v1", model="m2")
    assert cli.resolve_model(LLM(), cfg, ui=None, cwd=tmp_path) == "m2"


def test_resolve_model_stale_config_prompts_and_self_heals(tmp_path, monkeypatch):
    from fake_ui import FakeUI

    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    picks = []
    saved = []

    def fake_pick(cwd, title, prompt, options, default_idx):
        picks.append(prompt)
        return 1

    def fake_save(config):
        saved.append(config.model)
        return "/fake/config.json"

    monkeypatch.setattr(cli, "_run_pick_modal", fake_pick)
    monkeypatch.setattr(cli, "save_config", fake_save)
    ui = FakeUI()
    cfg = Config(base_url="http://x/v1", model="gone")
    assert cli.resolve_model(LLM(), cfg, ui=ui, cwd=tmp_path) == "m2"
    assert any("not found on server" in m for m in ui.infos)
    assert picks == ["Multiple models discovered; choose one"]
    assert saved == ["m2"]


def test_resolve_model_save_failure_does_not_break(tmp_path, monkeypatch):
    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    def fake_save(config):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "_run_pick_modal", lambda cwd, title, prompt, options, default_idx: 1)
    monkeypatch.setattr(cli, "save_config", fake_save)
    cfg = Config(base_url="http://x/v1", model="")
    assert cli.resolve_model(LLM(), cfg, ui=None, cwd=tmp_path) == "m2"


def test_resolve_model_without_cwd_falls_back_silent(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("picker/save must not be called")

    monkeypatch.setattr(cli, "_run_pick_modal", boom)
    monkeypatch.setattr(cli, "save_config", boom)

    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    cfg = Config(base_url="http://x/v1", model="")
    assert cli.resolve_model(LLM(), cfg) == "m1"


def test_resolve_model_stale_wording_omits_fallback_clause_when_picking(tmp_path, monkeypatch):
    from fake_ui import FakeUI

    class LLM:
        def list_models(self):
            return ["m1", "m2"]

    monkeypatch.setattr(cli, "_run_pick_modal", lambda cwd, title, prompt, options, default_idx: 0)
    monkeypatch.setattr(cli, "save_config", lambda config: "/fake/config.json")
    ui = FakeUI()
    cfg = Config(base_url="http://x/v1", model="gone")
    assert cli.resolve_model(LLM(), cfg, ui=ui, cwd=tmp_path) == "m1"
    assert any("not found on server" in m for m in ui.infos)
    assert not any("using discovered model" in m for m in ui.infos)


def test_resolve_model_stale_wording_keeps_fallback_clause_without_picker(tmp_path, monkeypatch):
    from fake_ui import FakeUI

    def boom(*args, **kwargs):
        raise AssertionError("picker/save must not be called")

    monkeypatch.setattr(cli, "_run_pick_modal", boom)
    monkeypatch.setattr(cli, "save_config", boom)

    class LLM:
        def list_models(self):
            return ["only"]

    ui = FakeUI()
    cfg = Config(base_url="http://x/v1", model="gone")
    assert cli.resolve_model(LLM(), cfg, ui=ui, cwd=tmp_path) == "only"
    assert any("not found on server; using discovered model" in m for m in ui.infos)


def test_connect_with_discovery_applies_configured_retries(monkeypatch):
    cfg = Config(base_url="http://x/v1", model="", connection_retries=7)
    seen: list[int] = []

    class Client:
        def __init__(self, base_url, timeout=120.0, connection_retries=3):
            self.base_url = base_url
            self.connection_retries = connection_retries
            seen.append(connection_retries)

        def list_models(self):
            return ["m1"]

    monkeypatch.setattr(cli, "LLMClient", Client)
    monkeypatch.setattr(cli, "discover_server", lambda configured: None)

    llm = cli._connect_with_discovery(cfg)

    assert seen == [7]
    assert llm.connection_retries == 7
