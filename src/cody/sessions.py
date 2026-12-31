from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .project import project_dir


SESSIONS_DIR = "sessions"


@dataclass
class SessionMeta:
    id: str
    title: str
    created_at: float
    updated_at: float
    cwd: str
    model: str
    base_url: str
    mode: str


def sessions_dir(cwd: Path) -> Path:
    return project_dir(cwd) / SESSIONS_DIR


import re
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_session_id(session_id: str) -> str:
    sid = str(session_id or "").strip()
    if not sid or sid in {".", ".."} or not _SESSION_ID_RE.fullmatch(sid):
        raise ValueError("Invalid session id")
    return sid


def _session_path(cwd: Path, session_id: str) -> Path:
    sid = validate_session_id(session_id)
    root = sessions_dir(cwd).resolve()
    path = (root / f"{sid}.json").resolve()
    if root != path.parent:
        raise ValueError("Invalid session id path")
    return path


def ensure_sessions_dir(cwd: Path) -> Path:
    p = sessions_dir(cwd)
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_session_id() -> str:
    return time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]


def default_title(messages: list[dict[str, Any]] | None = None) -> str:
    if messages:
        for m in messages:
            if m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, str) and c.strip():
                    t = " ".join(c.strip().split())
                    return (t[:60] + "…") if len(t) > 60 else t
    return "New session"


def save_session(cwd: Path, meta: SessionMeta, messages: list[dict[str, Any]], agent_usage: dict[str, Any] | None = None, input_history: list[str] | None = None) -> Path:
    ensure_sessions_dir(cwd)
    meta.id = validate_session_id(meta.id)
    path = _session_path(cwd, meta.id)
    data = {
        "version": 1,
        "meta": asdict(meta),
        "messages": messages,
        "agent_usage": agent_usage or None,
        "input_history": list(input_history or []),
    }
    # Preserve the session's config overlay (written by
    # set_session_config_overlay): save_session rebuilds the file from
    # scratch, so without this a later save would silently drop a saved
    # overlay. Clearing goes through set_session_config_overlay(None).
    existing = load_session(cwd, meta.id)
    if existing and isinstance(existing.get("config_overlay"), dict):
        data["config_overlay"] = existing["config_overlay"]
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_session(cwd: Path, session_id: str) -> dict[str, Any] | None:
    try:
        path = _session_path(cwd, session_id)
    except Exception:
        return None
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def list_sessions(cwd: Path) -> list[dict[str, Any]]:
    d = sessions_dir(cwd)
    if not d.is_dir():
        return []
    out = []
    for p in d.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        meta["id"] = meta.get("id") or p.stem
        meta["updated_at"] = float(meta.get("updated_at") or p.stat().st_mtime)
        meta["created_at"] = float(meta.get("created_at") or meta["updated_at"])
        meta["title"] = str(meta.get("title") or "Untitled session")
        meta["mode"] = str(meta.get("mode") or "plan")
        meta["model"] = str(meta.get("model") or "")
        out.append(meta)
    out.sort(key=lambda m: float(m.get("updated_at", 0)), reverse=True)
    return out


def latest_session(cwd: Path) -> dict[str, Any] | None:
    sessions = list_sessions(cwd)
    return sessions[0] if sessions else None


def delete_session(cwd: Path, session_id: str) -> bool:
    try:
        path = _session_path(cwd, session_id)
    except Exception:
        return False
    if not path.exists():
        return False
    try:
        path.unlink()
        return True
    except Exception:
        return False


def rename_session(cwd: Path, session_id: str, title: str) -> bool:
    try:
        path = _session_path(cwd, session_id)
    except Exception:
        return False
    data = load_session(cwd, session_id)
    if not data:
        return False
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    meta["title"] = title.strip() or meta.get("title") or "Untitled session"
    meta["updated_at"] = time.time()
    data["meta"] = meta
    return _write_session_data(path, data)


def _write_session_data(path: Path, data: dict[str, Any]) -> bool:
    """Atomically write session data (tmp + replace)."""
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        return True
    except Exception:
        return False


def set_session_config_overlay(cwd: Path, session_id: str, overlay: dict[str, Any] | None) -> bool:
    """Store (or clear, when overlay is None) the session's config overlay.

    The overlay holds only the fields that differ from the global config at
    resume time; it is applied on top of the freshly-loaded global config
    when the session resumes.
    """
    try:
        path = _session_path(cwd, session_id)
    except Exception:
        return False
    data = load_session(cwd, session_id)
    if not data:
        return False
    if overlay is None:
        data.pop("config_overlay", None)
    else:
        data["config_overlay"] = overlay
    return _write_session_data(path, data)


def get_session_config_overlay(cwd: Path, session_id: str) -> dict[str, Any]:
    data = load_session(cwd, session_id)
    if not data:
        return {}
    overlay = data.get("config_overlay")
    return overlay if isinstance(overlay, dict) else {}

