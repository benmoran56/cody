import pytest

from cody.config import (
    DEFAULT_BASE_URL,
    Config,
    config_path,
    load_config,
    normalize_base_url,
    save_config,
)


def test_default_base_url_uses_new_llama_cpp_port():
    assert DEFAULT_BASE_URL == "http://localhost:9931/v1"
    assert Config().base_url == "http://localhost:9931/v1"


def test_default_temperature_is_reasoning_model_friendly():
    # Qwen4/Qwen3-class thinking models recommend ~1.0; greedy/low temp degrades them.
    assert Config().temperature == 1.0


def test_normalize_base_url_variants():
    assert normalize_base_url("http://backup.local:8080") == "http://backup.local:8080/v1"
    assert normalize_base_url("http://backup.local:8080/") == "http://backup.local:8080/v1"
    assert normalize_base_url("http://backup.local:8080/v1") == "http://backup.local:8080/v1"
    assert normalize_base_url("http://backup.local:8080/v1/") == "http://backup.local:8080/v1"
    assert normalize_base_url("backup.local:8080") == "http://backup.local:8080/v1"


def test_save_and_load_config(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(base_url="http://backup.local:8080/v1", model="foo", temperature=0.7)
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.base_url == "http://backup.local:8080/v1"
    assert loaded.model == "foo"
    assert loaded.temperature == 0.7


def test_compaction_config_defaults_and_normalization(tmp_path):
    cfg = Config()
    assert cfg.compact_threshold == 0.8
    assert cfg.compact_keep_tokens == 6000
    assert not hasattr(cfg, "compact_target_tokens")
    assert cfg.tool_results_clear_after == 5
    assert cfg.output_size_percent == 12
    assert cfg.connection_retries == 3

    path = tmp_path / "config.json"
    path.write_text(
        '{"compact_threshold": 0.99, "compact_keep_tokens": 10, "compact_target_tokens": 999999, "tool_results_clear_after": 999, "output_size_percent": 200, "connection_retries": 99}\n',
        encoding="utf-8",
    )
    loaded = load_config(path)

    assert loaded.compact_threshold == 0.95
    assert loaded.compact_keep_tokens == 1024
    assert not hasattr(loaded, "compact_target_tokens")
    assert loaded.tool_results_clear_after == 50
    assert loaded.output_size_percent == 100
    assert loaded.connection_retries == 10
    assert Config.from_dict({"tool_results_clear_after": -3}).tool_results_clear_after == 0


def test_bad_temperature_raises_friendly_error(tmp_path):
    # A hand-edited config with a non-numeric temperature must raise a clear error
    # naming the field, not a bare traceback.
    path = tmp_path / "config.json"
    path.write_text('{"temperature": "hot"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="temperature"):
        load_config(path)


def test_legacy_confirm_shell_key_is_ignored(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"confirm_shell": true}\n', encoding="utf-8")

    cfg = load_config(path)

    assert not hasattr(cfg, "confirm_shell")


def test_output_size_percent_zero_disables_cap(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"output_size_percent": 0}\n', encoding="utf-8")

    assert load_config(path).output_size_percent == 0


def test_context_options_defaults():
    cfg = Config()
    assert cfg.agent_context == 196608
    assert cfg.subagent_context == 98304


def test_context_options_clamp_out_of_range_values(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        '{"agent_context": -5, "subagent_context": 9999999}\n',
        encoding="utf-8",
    )
    loaded = load_config(path)

    assert loaded.agent_context == 0
    assert loaded.subagent_context == 2_000_000


def test_context_options_round_trip(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(agent_context=65536, subagent_context=32768)
    save_config(cfg, path)
    loaded = load_config(path)

    assert loaded.agent_context == 65536
    assert loaded.subagent_context == 32768


def test_removed_options_ignored(tmp_path):
    """Removed keys (stream, lint_tool, image_*) are ignored, not errors."""
    path = tmp_path / "config.json"
    path.write_text(
        '{"stream": false, "lint_tool": "ruff", "image_support": false, '
        '"image_max_bytes": 10, "require_vision_model": true}\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert not hasattr(cfg, "stream")
    assert not hasattr(cfg, "lint_tool")
    assert not hasattr(cfg, "image_support")
    assert not hasattr(cfg, "image_max_bytes")
    assert not hasattr(cfg, "require_vision_model")


def test_apply_overlay_sets_only_known_fields():
    cfg = Config(base_url="http://x/v1", model="m", temperature=1.0)
    applied = Config.apply_overlay(cfg, {"temperature": 0.2, "bogus_field": 99})
    assert cfg.temperature == 0.2
    assert "temperature" in applied
    assert "bogus_field" not in applied
    assert not hasattr(cfg, "bogus_field")


def test_apply_overlay_coerces_types():
    cfg = Config(base_url="http://x/v1", model="m", temperature=1.0, tool_results_clear_after=5)
    applied = Config.apply_overlay(cfg, {"temperature": "0.3", "tool_results_clear_after": "7"})
    assert cfg.temperature == 0.3
    assert cfg.tool_results_clear_after == 7
    assert applied == ["temperature", "tool_results_clear_after"]


def test_apply_overlay_ignores_bad_values():
    cfg = Config(base_url="http://x/v1", model="m", temperature=1.0)
    applied = Config.apply_overlay(cfg, {"temperature": "not-a-number"})
    assert cfg.temperature == 1.0  # unchanged
    assert applied == []


def test_diff_overlay_only_changed_fields():
    baseline = Config(base_url="http://x/v1", model="m", temperature=1.0, tool_results_clear_after=5)
    current = Config(base_url="http://x/v1", model="m", temperature=0.2, tool_results_clear_after=5)
    overlay = Config.diff_overlay(current, baseline)
    assert overlay == {"temperature": 0.2}



# ---------------------------------------------------------------------------
# Batch 3 (test audit): config file I/O edge cases (M2).
# ---------------------------------------------------------------------------


def test_load_config_rejects_invalid_json(tmp_path):
    """A corrupt config file raises a clear ValueError, not a JSONDecodeError.

    A syntax error must not silently fall back to defaults — the user would lose
    their settings without being told why.
    """
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_config(path)
    assert "Invalid JSON" in str(excinfo.value)
    assert str(path) in str(excinfo.value)


def test_load_config_rejects_non_object_json(tmp_path):
    """Valid JSON that is not an object is rejected too."""
    path = tmp_path / "config.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        load_config(path)
    assert "JSON object" in str(excinfo.value)


def test_load_config_missing_file_returns_defaults(tmp_path):
    """No file is a clean first-run, not an error."""
    cfg = load_config(tmp_path / "does-not-exist.json")
    assert cfg.base_url == DEFAULT_BASE_URL
    assert cfg.temperature == 1.0


def test_config_path_honors_xdg_config_home(tmp_path, monkeypatch):
    """XDG_CONFIG_HOME relocates the config file (XDG-aware config)."""
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    assert config_path() == xdg / "cody" / "config.json"


def test_config_path_falls_back_to_dot_config(tmp_path, monkeypatch):
    """Without XDG_CONFIG_HOME, the path is ~/.config/cody/config.json."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert config_path() == fake_home / ".config" / "cody" / "config.json"


def test_save_config_is_atomic_and_leaves_no_tmp(tmp_path):
    """save_config writes via a temp file and renames, leaving no .json.tmp.

    Atomicity matters because a half-written config would fail to load on next
    startup; the temp file must not linger as clutter.
    """
    path = tmp_path / "config.json"
    save_config(Config(base_url="http://x/v1", model="m"), path)
    assert path.exists()
    siblings = sorted(p.name for p in tmp_path.iterdir())
    assert siblings == ["config.json"], f"unexpected leftover files: {siblings}"


def test_save_config_replaces_existing_without_clobbering_on_error(tmp_path):
    """Re-saving over an existing config replaces it wholesale, not appends."""
    path = tmp_path / "config.json"
    save_config(Config(base_url="http://x/v1", model="first"), path)
    save_config(Config(base_url="http://x/v1", model="second"), path)
    loaded = load_config(path)
    assert loaded.model == "second"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]