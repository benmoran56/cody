import pytest

from cody.config import DEFAULT_BASE_URL, Config, load_config, normalize_base_url, save_config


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



