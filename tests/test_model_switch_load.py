"""POST /models/load on /models switch (0.99.2).

The TUI picker only updated local state; a router-mode server with
``--no-models-autoload`` never actually switched models. ``load_model``
now loads the model eagerly and the picker refuses to commit on failure.
"""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from cody.cli import Session, _preload_model
from cody.config import Config
from cody.llm import HTTPStatusError, LLMClient, LLMError


class _FakeUI:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.errors: list[str] = []

    def info(self, text, **kw) -> None:
        self.infos.append(str(text))

    def error(self, text, **kw) -> None:
        self.errors.append(str(text))

    def emit(self, event) -> None:
        pass

    def pick_model(self, models, current):
        return None


def _client(monkeypatch, routes: dict[str, object]) -> tuple[LLMClient, list]:
    """Stub urlopen with a route table: path -> response body or exception."""
    calls: list = []

    class FakeResp:
        def __init__(self, body: dict):
            self.body = json.dumps(body).encode("utf-8")
            self.headers = {"Content-Type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            return self.body

    def fake_urlopen(req, timeout=120.0):
        path = req.full_url
        calls.append((req.method or "GET", path, req.data))
        # base_url is http://srv:8080/v1, so paths arrive as /v1/...
        entry = routes.get(path.replace("http://srv:8080/v1", ""), {})
        if isinstance(entry, Exception):
            raise entry
        return FakeResp(entry)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return LLMClient("http://srv:8080/v1"), calls


def test_load_model_posts_router_endpoint(monkeypatch):
    client, calls = _client(monkeypatch, {
        "/models/load": {"success": True},
        "/models": {"data": [{"id": "m2", "status": {"value": "loaded"}}]},
    })
    client.load_model("m2")
    methods = [(m, p) for m, p, _ in calls]
    assert ("POST", "http://srv:8080/v1/models/load") in methods
    assert ("GET", "http://srv:8080/v1/models") in methods
    load_body = [c[2] for c in calls if "load" in c[1]][0]
    assert json.loads(load_body) == {"model": "m2"}


def test_load_model_polls_until_loaded(monkeypatch):
    bodies = [
        {"data": [{"id": "m2", "status": {"value": "loading"}}]},
        {"data": [{"id": "m2", "status": {"value": "loaded"}}]},
    ]
    calls = {"n": 0}

    def fake_urlopen(req, timeout=120.0):
        path = req.full_url.replace("http://srv:8080/v1", "")

        class FakeResp:
            headers = {"Content-Type": "application/json"}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def read(self):
                if path == "/models":
                    body = bodies[min(calls["n"], len(bodies) - 1)]
                    calls["n"] += 1
                else:
                    body = {"success": True}
                return json.dumps(body).encode()

        return FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = LLMClient("http://srv:8080/v1")
    client.load_model("m2")  # must not raise; returns once loaded
    assert calls["n"] >= 2  # loading -> loaded, not a single fetch


def test_load_model_failed_status_raises(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=120.0: _Resp({"data": [{"id": "m2", "status": {"value": "failed"}}]}),
    )
    client = LLMClient("http://srv:8080/v1")
    with pytest.raises(LLMError, match="failed"):
        client.load_model("m2")


class _Resp:
    headers = {"Content-Type": "application/json"}

    def __init__(self, body):
        self._body = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def read(self):
        return self._body


def _http_error(url, code, reason):
    """Build an HTTPError whose body read is safe (real ones read from a
    socket; None would break ``e.read()`` inside _request)."""
    err = urllib.error.HTTPError(url, code, reason, {}, None)
    err.read = lambda: b""
    return err


def test_load_model_404_is_single_model_success(monkeypatch):
    """A single-model server has no /models/load route; the loaded model
    stands, so 404 is success — and no polling should happen."""
    def fake_urlopen(req, timeout=120.0):
        raise _http_error(req.full_url, 404, "Not Found")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LLMClient("http://srv:8080/v1")
    client.load_model("m2")  # must not raise


def test_load_model_http_error_raises(monkeypatch):
    def fake_urlopen(req, timeout=120.0):
        raise _http_error(req.full_url, 500, "Internal Server Error")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LLMClient("http://srv:8080/v1")
    with pytest.raises(LLMError, match="Failed to load model 'm2'"):
        client.load_model("m2")


def test_load_model_clears_props_cache(monkeypatch):
    """After a successful load the /props cache must be dropped so the
    post-switch capability detection describes the NEW model."""
    client, _ = _client(monkeypatch, {
        "/models/load": {"success": True},
        "/models": {"data": [{"id": "m2", "status": {"value": "loaded"}}]},
    })
    client._props_cache = {"old": True}
    client.load_model("m2")
    assert client._props_cache is None


# --- _handle_models: commit only after a successful load ----------------


def _session(tmp_path: Path, monkeypatch) -> tuple[Session, _FakeUI]:
    cfg = Config()
    cfg.base_url = "http://srv:8080/v1"
    cfg.model = "m1"
    ui = _FakeUI()
    monkeypatch.setattr(LLMClient, "list_models_raw", lambda self: [
        {"id": "m1", "status": {"value": "loaded"}},
        {"id": "m2", "status": {"value": "loaded"}},
    ])
    monkeypatch.setattr(LLMClient, "get_props", lambda self: {})
    session = Session(config=cfg, llm=LLMClient(cfg.base_url), cwd=tmp_path, ui=ui)
    return session, ui


def test_models_switch_aborts_on_load_failure(monkeypatch, tmp_path):
    session, ui = _session(tmp_path, monkeypatch)
    monkeypatch.setattr(
        session.llm, "load_model",
        lambda model, timeout_s=120.0: (_ for _ in ()).throw(LLMError("boom")),
    )
    monkeypatch.setattr(ui, "pick_model", lambda models, current: "m2")
    session._handle_models(ui)
    assert session.agent.model == "m1"
    assert ui.errors and "boom" in ui.errors[0]


def test_models_switch_commits_after_load(monkeypatch, tmp_path):
    session, ui = _session(tmp_path, monkeypatch)
    loaded = []
    monkeypatch.setattr(session.llm, "load_model", lambda model, timeout_s=120.0: loaded.append(model))
    monkeypatch.setattr(ui, "pick_model", lambda models, current: "m2")
    monkeypatch.setattr(session, "_refresh_modalities", lambda u: None)
    monkeypatch.setattr(session, "_refresh_context_limit", lambda a: None)
    session._handle_models(ui)
    assert loaded == ["m2"]
    assert session.agent.model == "m2"
    # config.model is the global default; a /models switch is per-session
    # (persisted via session meta, restored on resume), so it stays "m1".
    assert session.config.model == "m1"


# --- startup preload -------------------------------------------------------


def test_preload_model_failure_is_a_notice_not_fatal(monkeypatch):
    ui = _FakeUI()
    # load_model probes POST /models/load, then polls GET /models — both go
    # through the network; a connection error must surface as a notice.
    # Probes are single-attempt (no retry ladder), so this stays fast even
    # though connection_retries is nonzero.
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=120.0: (_ for _ in ()).throw(
            urllib.error.URLError("down")
        ),
    )
    client = LLMClient("http://srv:8080/v1")
    _preload_model(client, "m1", ui)  # must not raise
    assert ui.infos and "preload" in ui.infos[0].lower()