from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "http://localhost:9931/v1"


@dataclass
class Config:
    base_url: str = DEFAULT_BASE_URL
    model: str = ""
    temperature: float = 1.0
    compact_threshold: float = 0.8
    compact_keep_tokens: int = 6000
    # Replace tool results older than the newest N with short placeholders in
    # the request-only view (stored sessions keep full output). 0 = off.
    tool_results_clear_after: int = 5
    output_size_percent: int = 12
    connection_retries: int = 3
    # Working context ceiling for the PLAN/BUILD agent (0 = server limit only).
    # The server-reported context size remains the hard limit; this only lowers it.
    agent_context: int = 192 * 1024
    # Context ceiling for sub-agents (0 = inherit the parent's limit).
    subagent_context: int = 96 * 1024
    # Step cap per sub-agent run before it must report partial results.
    subagent_max_steps: int = 20
    # Save completed sub-agent transcripts under .cody/sessions/subagents/.
    subagent_transcripts: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        allowed = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in allowed}
        cfg = cls(**filtered)
        cfg.base_url = normalize_base_url(cfg.base_url)
        cfg.model = str(cfg.model or "").strip()
        cfg.temperature = _normalize_float("temperature", cfg.temperature)
        cfg.compact_threshold = min(0.95, max(0.5, float(cfg.compact_threshold)))
        cfg.compact_keep_tokens = max(1024, int(cfg.compact_keep_tokens))
        cfg.tool_results_clear_after = min(50, max(0, int(cfg.tool_results_clear_after)))
        cfg.output_size_percent = min(100, max(0, int(cfg.output_size_percent)))
        cfg.connection_retries = min(10, max(0, int(cfg.connection_retries)))
        cfg.agent_context = max(0, min(2_000_000, int(cfg.agent_context)))
        cfg.subagent_context = max(0, min(2_000_000, int(cfg.subagent_context)))
        cfg.subagent_max_steps = min(200, max(1, int(cfg.subagent_max_steps)))
        cfg.subagent_transcripts = bool(cfg.subagent_transcripts)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def apply_overlay(cfg: "Config", overlay: dict[str, Any]) -> list[str]:
        """Apply an overlay (only known keys) onto cfg in place.

        Returns the list of field names that were applied (used for the
        resume notice and the save diff). Unknown keys are ignored — a
        stale or foreign overlay must not corrupt the config.
        """
        applied: list[str] = []
        for key, value in overlay.items():
            if not hasattr(cfg, key):
                continue
            current = getattr(cfg, key)
            try:
                if isinstance(current, bool):
                    coerced = bool(value)
                elif isinstance(current, int) and not isinstance(current, bool):
                    coerced = int(value)
                elif isinstance(current, float):
                    coerced = float(value)
                else:
                    coerced = value
            except (TypeError, ValueError):
                continue
            setattr(cfg, key, coerced)
            applied.append(key)
        return applied

    @staticmethod
    def diff_overlay(cfg: "Config", baseline: "Config") -> dict[str, Any]:
        """Fields where cfg differs from baseline (the session overlay)."""
        out: dict[str, Any] = {}
        for key, value in cfg.to_dict().items():
            if getattr(baseline, key, None) != value:
                out[key] = value
        return out


def config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "cody" / "config.json"


def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    if not path.exists():
        return Config()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a JSON object")
    return Config.from_dict(data)


def save_config(config: Config, path: Path | None = None) -> Path:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _normalize_float(field: str, value: Any) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Config field '{field}' must be a number, got {value!r}")
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"Config field '{field}' must be a finite number, got {value!r}")
    return f


def normalize_base_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return DEFAULT_BASE_URL
    url = url.rstrip("/")
    # Accept host, host/v1, host/v1/
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "http://" + url
    if not url.endswith("/v1"):
        # If user passed just host:port, append /v1
        url = url + "/v1"
    return url
