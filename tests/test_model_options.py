from pathlib import Path

import cody.cli as cli
from cody.config import Config


class FakeLLM:
    def __init__(self, models: list[str]):
        self.models = list(models)

    def list_models(self) -> list[str]:
        return list(self.models)

    def list_models_raw(self) -> list[dict[str, object]]:
        return [{"id": m, "meta": {"n_ctx": 8192 if m == "new" else 4096}} for m in self.models]

    def load_model(self, model: str, timeout_s: float = 120.0) -> None:
        self.loaded = model

    def chat(self, **kwargs):
        raise AssertionError("chat should not be called in command tests")


class FakeUI:
    def __init__(self, *, option_choices=(), model_choice=None, text_answers=()):
        self.option_choices = list(option_choices)
        self.model_choice = model_choice
        self.text_answers = list(text_answers)
        self.options_seen: list[list[str]] = []
        self.models_seen: list[list[str]] = []
        self.infos: list[str] = []
        self.errors: list[str] = []
        self.confirm_calls = 0
        self.text_prompts: list[str] = []

    def pick_option(self, title, options, current=0):
        self.options_seen.append(list(options))
        return self.option_choices.pop(0) if self.option_choices else None

    def pick_model(self, models, current):
        self.models_seen.append(list(models))
        return self.model_choice

    def confirm(self, prompt):
        self.confirm_calls += 1
        return False

    def prompt_text(self, prompt, initial=""):
        self.text_prompts.append(prompt)
        return self.text_answers.pop(0) if self.text_answers else None

    def info(self, message):
        self.infos.append(str(message))

    def error(self, message):
        self.errors.append(str(message))

    def emit(self, event):
        pass


def make_session(tmp_path: Path, config: Config, llm: FakeLLM, ui: FakeUI) -> cli.Session:
    return cli.Session(
        config=config,
        llm=llm,
        cwd=tmp_path,
        ui=ui,
    )


def test_models_switch_is_session_only_and_does_not_prompt(tmp_path: Path, monkeypatch):
    saved: list[str] = []

    def fake_save(config: Config) -> Path:
        saved.append(config.model)
        return Path("config.json")

    monkeypatch.setattr(cli, "save_config", fake_save)
    config = Config(model="old")
    llm = FakeLLM(["old", "new"])
    ui = FakeUI(model_choice="new")
    session = make_session(tmp_path, config, llm, ui)
    assert session.agent.max_output_tokens == 491

    session._handle_models(ui)

    assert session.agent.model == "new"
    assert session.agent.max_output_tokens == 983
    assert config.model == "old"
    assert ui.confirm_calls == 0
    assert saved == []
    assert "for this session" in ui.infos[-1]


def test_options_default_model_persists_without_switching_active_model(tmp_path: Path, monkeypatch):
    saved: list[str] = []

    def fake_save(config: Config) -> Path:
        saved.append(config.model)
        return Path("config.json")

    monkeypatch.setattr(cli, "save_config", fake_save)
    config = Config(model="")
    llm = FakeLLM(["active", "new-default"])
    ui = FakeUI(option_choices=[0, 10], model_choice="new-default")
    session = make_session(tmp_path, config, llm, ui)
    session.agent.model = "active"

    session._handle_config(ui)

    assert config.model == "new-default"
    assert session.agent.model == "active"
    assert saved == ["new-default"]
    assert ui.options_seen[0][0] == "Default model: (auto)"
    assert ui.models_seen == [["active", "new-default"]]
    assert any("Default model set to new-default" in line for line in ui.infos)


def test_options_compaction_settings_apply_to_config_and_agent(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[1, 2, 10], text_answers=["75", "8000"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.compact_threshold == 0.75
    assert config.compact_keep_tokens == 8000
    assert not hasattr(config, "compact_target_tokens")
    assert session.agent.compact_threshold == 0.75
    assert session.agent.compact_keep_tokens == 8000
    assert not hasattr(session.agent, "compact_target_tokens")
    assert any("Auto-compact threshold set to 75%" in line for line in ui.infos)
    assert all("Compact target" not in option for option in ui.options_seen[0])


def test_options_tool_results_clear_applies_to_config_and_agent(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[3, 10], text_answers=["8"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.tool_results_clear_after == 8
    assert session.agent.tool_results_clear_after == 8
    assert any("keep the 8 most recent" in line for line in ui.infos)
    assert any("Clear old tool results: keep 5 recent" in option for option in ui.options_seen[0])
    assert any("Clear old tool results: keep 8 recent" in option for option in ui.options_seen[1])


def test_options_tool_results_clear_zero_disables(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[3, 10], text_answers=["0"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.tool_results_clear_after == 0
    assert session.agent.tool_results_clear_after == 0
    assert any("Tool result clearing disabled" in line for line in ui.infos)


def test_options_agent_context_applies_to_config_and_agent(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[4, 10], text_answers=["65536"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.agent_context == 65536
    assert session.agent.context_cap == 65536
    assert any("Agent context set to 65536 tokens" in line for line in ui.infos)
    assert any("Agent context: 196608 tokens" in option for option in ui.options_seen[0])


def test_options_agent_context_zero_means_server_limit(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[4, 10], text_answers=["0"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.agent_context == 0
    assert session.agent.context_cap == 0
    assert any("Agent context set to server limit" in line for line in ui.infos)


def test_options_output_size_percent_applies_to_config_and_agent(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[5, 10], text_answers=["25"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.output_size_percent == 25
    assert session.agent.output_size_percent == 25
    assert any("Output size set to 25% of context" in line for line in ui.infos)


def test_options_connection_retries_apply_to_config_and_llm(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[7, 10], text_answers=["5"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.connection_retries == 5
    assert llm.connection_retries == 5
    assert any("Connection retries set to 5" in line for line in ui.infos)


def test_options_temperature_applies_to_config_and_agent(tmp_path: Path):
    config = Config()
    llm = FakeLLM(["m"])
    ui = FakeUI(option_choices=[6, 10], text_answers=["0.7"])
    session = make_session(tmp_path, config, llm, ui)

    session._handle_config(ui)

    assert config.temperature == 0.7
    assert session.agent.temperature == 0.7
    assert any("Temperature set to 0.7" in line for line in ui.infos)
    assert any("Temperature: 1.0" in option for option in ui.options_seen[0])
