import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cody.runtime.cancel import AgentCancelled, CancelToken
from cody.tools import ToolRegistry
from cody.tools import web as webtools
from cody.tools.web import ExaMCPClient, MAX_OUTPUT_CHARS, WebError


def _sse(payload: dict) -> str:
    return "event: message\ndata: " + json.dumps(payload) + "\n\n"


class FakeExa:
    """Local stand-in for https://mcp.exa.ai/mcp."""

    def __init__(self):
        self.requests: list[dict] = []
        self.session_id = "fake-session-123"
        self.text = "Result text"
        self.sse = True
        self.fail_status: int | None = None
        self.fail_statuses: list[int] = []
        self.require_session = True
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                fake.requests.append({
                    "payload": payload,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
                method = payload.get("method")

                if method == "initialize":
                    self._send(200, {
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "fake-exa", "version": "0"},
                        },
                    }, extra_headers={"mcp-session-id": fake.session_id})
                elif method == "notifications/initialized":
                    self._send(202, None)
                elif method == "tools/call":
                    if fake.fail_statuses:
                        status = fake.fail_statuses.pop(0)
                        detail = "session not found" if status == 404 else "boom"
                        self._send(status, {"error": detail})
                        return
                    if fake.fail_status is not None:
                        status = fake.fail_status
                        fake.fail_status = None
                        detail = "session not found" if status == 404 else "boom"
                        self._send(status, {"error": detail})
                        return
                    if fake.require_session and self.headers.get("Mcp-Session-Id") != fake.session_id:
                        self._send(404, {"error": "session not found"})
                        return
                    params = payload.get("params") or {}
                    args = params.get("arguments") or {}
                    text = fake.text
                    if callable(text):
                        text = text(params.get("name"), args)
                    self._send(200, {
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "result": {"content": [{"type": "text", "text": text}]},
                    })
                else:
                    self._send(400, {"error": f"unknown method {method}"})

            def _send(self, status: int, obj, extra_headers: dict | None = None):
                if obj is None:
                    body = b""
                elif fake.sse:
                    body = _sse(obj).encode("utf-8")
                else:
                    body = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                content_type = "text/event-stream" if fake.sse and obj is not None else "application/json"
                self.send_header("Content-Type", content_type)
                for key, value in (extra_headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/mcp"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class StubClient:
    def __init__(self):
        self.searches: list[tuple] = []
        self.fetches: list[tuple] = []
        self.search_text = "search output"
        self.fetch_text = "fetch output"

    def search(self, query, objective, num_results, *, cancel_token=None):
        self.searches.append((query, objective, num_results))
        return self.search_text

    def fetch(self, urls, max_characters, *, cancel_token=None):
        self.fetches.append((list(urls), max_characters))
        return self.fetch_text


@pytest.fixture(autouse=True)
def _isolate_fetch_cache():
    """The module-level fetch cache must not leak between tests."""
    webtools._clear_fetch_cache()
    yield
    webtools._clear_fetch_cache()


def test_search_handshake_arguments_and_public_headers(monkeypatch):
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    with FakeExa() as fake:
        client = ExaMCPClient(fake.url)
        text = client.search("page describing asyncio", "find the official docs page", 2)

    assert text == "Result text"
    methods = [request["payload"].get("method") for request in fake.requests]
    assert methods == ["initialize", "notifications/initialized", "tools/call"]

    call = fake.requests[-1]
    assert call["payload"]["params"] == {
        "name": "web_search_exa",
        "arguments": {
            "query": "page describing asyncio",
            "objective": "find the official docs page",
            "numResults": 2,
        },
    }
    assert call["headers"]["mcp-session-id"] == fake.session_id
    assert call["headers"]["user-agent"].startswith("cody/")
    assert call["headers"]["accept"] == "application/json, text/event-stream"
    assert "x-api-key" not in call["headers"]
    assert "authorization" not in call["headers"]


def test_optional_api_key_is_forwarded(monkeypatch):
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    with FakeExa() as fake:
        client = ExaMCPClient(fake.url, api_key="secret-key")
        client.search("q", "o", 1)

    assert fake.requests[-1]["headers"]["x-api-key"] == "secret-key"


def test_fetch_batches_urls_and_parameters():
    with FakeExa() as fake:
        fake.text = lambda name, args: name + ":" + ",".join(args["urls"])
        client = ExaMCPClient(fake.url)
        text = client.fetch(["https://example.com/a", "https://example.com/b"], 500)

    assert text == "web_fetch_exa:https://example.com/a,https://example.com/b"
    params = fake.requests[-1]["payload"]["params"]
    assert params["name"] == "web_fetch_exa"
    assert params["arguments"] == {
        "urls": ["https://example.com/a", "https://example.com/b"],
        "maxCharacters": 500,
    }


def test_plain_json_responses_are_supported():
    with FakeExa() as fake:
        fake.sse = False
        client = ExaMCPClient(fake.url)
        assert client.search("q", "o", 1) == "Result text"


def test_sse_parser_picks_matching_request_id():
    body = (
        'event: message\n'
        'data:{"jsonrpc":"2.0","method":"notifications/message","params":{"x":1}}\n\n'
        'event: message\n'
        'data:{"jsonrpc":"2.0","id":7,"result":{"content":[{"type":"text","text":"ok"}]}}\n\n'
    )
    response = webtools._decode_response(body, 7)
    assert response["id"] == 7
    assert response["result"]["content"][0]["text"] == "ok"


def test_session_expiry_reinitializes_once():
    with FakeExa() as fake:
        client = ExaMCPClient(fake.url)
        fake.fail_status = 404
        assert client.search("q", "o", 1) == "Result text"

    methods = [request["payload"].get("method") for request in fake.requests]
    assert methods.count("initialize") == 2
    assert methods.count("tools/call") == 2


def test_http_errors_are_readable(monkeypatch):
    # 429 is retried, so the failure must persist across all attempts.
    monkeypatch.setattr(webtools.time, "sleep", lambda _delay: None)
    with FakeExa() as fake:
        fake.fail_statuses = [429] * webtools.RETRY_ATTEMPTS
        client = ExaMCPClient(fake.url)
        with pytest.raises(WebError, match="rate limit"):
            client.search("q", "o", 1)


def test_network_failure_is_reported_as_web_error(monkeypatch):
    sleeps = []
    monkeypatch.setattr(webtools.time, "sleep", sleeps.append)
    client = ExaMCPClient("http://127.0.0.1:1/mcp", timeout=1)
    with pytest.raises(WebError, match="Exa MCP request failed"):
        client.search("q", "o", 1)
    # Connection failures are transient and get retried before giving up.
    assert sleeps == list(webtools.RETRY_BACKOFF_SECONDS)


def _tools_call_count(fake) -> int:
    return sum(
        1 for request in fake.requests
        if request["payload"].get("method") == "tools/call"
    )


def test_transient_http_errors_are_retried(monkeypatch):
    sleeps = []
    monkeypatch.setattr(webtools.time, "sleep", sleeps.append)
    with FakeExa() as fake:
        fake.fail_statuses = [503]
        client = ExaMCPClient(fake.url)
        assert client.search("q", "o", 1) == "Result text"
    assert _tools_call_count(fake) == 2
    assert sleeps == [webtools.RETRY_BACKOFF_SECONDS[0]]


def test_persistent_http_errors_give_up_after_max_attempts(monkeypatch):
    sleeps = []
    monkeypatch.setattr(webtools.time, "sleep", sleeps.append)
    with FakeExa() as fake:
        fake.fail_statuses = [503] * webtools.RETRY_ATTEMPTS
        client = ExaMCPClient(fake.url)
        with pytest.raises(WebError):
            client.search("q", "o", 1)
    assert _tools_call_count(fake) == webtools.RETRY_ATTEMPTS
    assert sleeps == list(webtools.RETRY_BACKOFF_SECONDS)


def test_client_errors_are_not_retried(monkeypatch):
    sleeps = []
    monkeypatch.setattr(webtools.time, "sleep", sleeps.append)
    with FakeExa() as fake:
        fake.fail_statuses = [401]
        client = ExaMCPClient(fake.url)
        with pytest.raises(WebError):
            client.search("q", "o", 1)
    assert _tools_call_count(fake) == 1
    assert sleeps == []


def test_cancellation_during_backoff_aborts_retries(monkeypatch):
    token = CancelToken()
    sleeps = []

    def cancel_then_sleep(delay):
        sleeps.append(delay)
        token.cancel()

    monkeypatch.setattr(webtools.time, "sleep", cancel_then_sleep)
    client = ExaMCPClient("http://127.0.0.1:1/mcp", timeout=1)
    with pytest.raises(AgentCancelled):
        client.search("q", "o", 1, cancel_token=token)
    # One sleep happened, then cancellation was noticed before the next attempt.
    assert len(sleeps) == 1


def test_registry_advertises_web_tools_in_both_modes(tmp_path: Path):
    for mode in ("plan", "build"):
        names = [spec["function"]["name"] for spec in ToolRegistry(tmp_path, mode=mode).specs()]
        assert "web_search_exa" in names
        assert "web_fetch_exa" in names


def test_specs_do_not_trigger_network(monkeypatch, tmp_path: Path):
    def boom():
        raise AssertionError("web client should be created lazily")

    monkeypatch.setattr(webtools, "default_client", boom)
    registry = ToolRegistry(tmp_path)
    assert registry.specs()


def test_registry_dispatches_search_and_fetch(monkeypatch, tmp_path: Path):
    stub = StubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    assert registry.dispatch("web_search_exa", {
        "query": "q",
        "objective": "o",
        "numResults": 3,
    }) == "search output"
    assert stub.searches == [("q", "o", 3)]

    assert registry.dispatch("web_fetch_exa", {
        "urls": ["https://example.com"],
        "maxCharacters": 1200,
    }) == "fetch output"
    assert stub.fetches == [(["https://example.com"], 1200)]


def test_registry_caps_web_output(monkeypatch, tmp_path: Path):
    stub = StubClient()
    stub.search_text = "x" * (MAX_OUTPUT_CHARS + 25)
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    out = registry.dispatch("web_search_exa", {"query": "q", "objective": "o"})
    assert "truncated (25 more chars)" in out
    assert len(out) < MAX_OUTPUT_CHARS + 100


def test_registry_rejects_bad_web_arguments(monkeypatch, tmp_path: Path):
    stub = StubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    missing = registry.dispatch("web_search_exa", {"query": "q"})
    assert "objective must not be empty" in missing

    for arguments, expected in [
        ({"query": "q", "objective": "o", "numResults": 0}, "numResults"),
        ({"query": "q", "objective": "o", "numResults": 11}, "numResults"),
        ({"urls": []}, "at least one URL"),
        ({"urls": ["ftp://example.com"]}, "invalid URL"),
        ({"urls": [f"https://example.com/{i}" for i in range(11)]}, "at most 10"),
        ({"urls": ["https://example.com"], "maxCharacters": 0}, "maxCharacters"),
    ]:
        tool = "web_search_exa" if "query" in arguments else "web_fetch_exa"
        out = registry.dispatch(tool, arguments)
        assert "Error:" in out
        assert expected in out
    assert stub.searches == []
    assert stub.fetches == []


def test_cancelled_token_prevents_network(monkeypatch):
    token = CancelToken()
    token.cancel()
    called = []
    monkeypatch.setattr(webtools, "default_client", lambda: called.append(True))
    with pytest.raises(AgentCancelled):
        webtools.web_search("q", "o", cancel_token=token)
    assert called == []


def test_search_requires_non_empty_query_and_objective(monkeypatch):
    stub = StubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    with pytest.raises(ValueError, match="query"):
        webtools.web_search("  ", "o")
    with pytest.raises(ValueError, match="objective"):
        webtools.web_search("q", "  ")
    assert stub.searches == []


# --- per-URL section-aware truncation ---

def test_split_fetch_sections_detects_url_headers():
    text = (
        "# One\n"
        "URL: https://a.example/\n"
        "\n"
        "body one\n"
        "\n"
        "# Two\n"
        "URL: https://b.example/\n"
        "\n"
        "body two\n"
        "Error fetching https://c.example/: CRAWL_UNKNOWN_ERROR\n"
    )
    sections = webtools._split_fetch_sections(text)
    assert sections is not None
    assert len(sections) == 3
    assert sections[0].startswith("# One")
    assert "body one" in sections[0]
    assert sections[1].startswith("# Two")
    assert sections[2] == "Error fetching https://c.example/: CRAWL_UNKNOWN_ERROR"


def test_split_fetch_sections_falls_back_without_headers():
    assert webtools._split_fetch_sections("just some text") is None
    assert webtools._split_fetch_sections("one URL: https://a.example/ only") is None
    # A single section is indistinguishable from global truncation.
    single = "# One\nURL: https://a.example/\n\nbody\n"
    assert webtools._split_fetch_sections(single) is None


def test_split_search_sections_detects_separators():
    text = (
        "Title: One\n"
        "URL: https://a.example/\n"
        "\n"
        "Highlights:\n"
        "body one\n"
        "---\n"
        "Title: Two\n"
        "URL: https://b.example/\n"
        "\n"
        "Highlights:\n"
        "body two\n"
    )
    sections = webtools._split_search_sections(text)
    assert sections is not None
    assert len(sections) == 2
    assert sections[0].startswith("Title: One")
    assert sections[1].startswith("Title: Two")


def test_split_search_sections_falls_back_without_separators():
    assert webtools._split_search_sections("Title: One\nURL: https://a.example/\n") is None
    assert webtools._split_search_sections("no headers at all") is None


def test_distribute_budget_redistributes_unused_shares():
    # Small sections give their excess to the large one.
    assert webtools._distribute_budget([10, 500, 500], 100) == [10, 45, 45]
    # Equal sections split evenly.
    assert webtools._distribute_budget([100, 100, 100], 90) == [30, 30, 30]
    # Budget smaller than the section count still gives every section a char.
    assert sum(webtools._distribute_budget([100, 100, 100], 2)) == 2
    # No sections.
    assert webtools._distribute_budget([], 100) == []


def test_truncate_section_keeps_note_within_limit():
    section = "x" * 100
    out = webtools._truncate_section(section, 50)
    assert len(out) <= 50
    assert "truncated (50 more chars)" in out
    # Sections that fit are returned unchanged.
    assert webtools._truncate_section("short", 10) == "short"
    # Tiny limits cut without a note.
    assert webtools._truncate_section(section, 3) == "xxx"


def test_fetch_output_keeps_every_url_under_cap(monkeypatch, tmp_path: Path):
    stub = StubClient()
    big_body = "word " * 5000  # ~25k chars
    stub.fetch_text = (
        "# Page One\n"
        "URL: https://example.com/one\n"
        "\n"
        "Short body for page one.\n"
        "\n"
        "# Page Two\n"
        "URL: https://example.com/two\n"
        "\n"
        + big_body
        + "\n"
        "Error fetching https://example.com/three: CRAWL_UNKNOWN_ERROR\n"
    )
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    out = registry.dispatch("web_fetch_exa", {
        "urls": [
            "https://example.com/one",
            "https://example.com/two",
            "https://example.com/three",
        ],
    })

    assert len(out) <= MAX_OUTPUT_CHARS + 100
    # Every requested URL is represented, including the failed one.
    assert "https://example.com/one" in out
    assert "https://example.com/two" in out
    assert "Error fetching https://example.com/three" in out
    # The huge section was truncated individually, not the whole response.
    assert "truncated" in out
    # The short section survived intact.
    assert "Short body for page one." in out


def test_search_output_uses_sections_when_recognizable(monkeypatch, tmp_path: Path):
    stub = StubClient()
    stub.search_text = (
        "Title: One\n"
        "URL: https://a.example/\n"
        "\n"
        "Highlights:\n"
        + "word " * 5000
        + "\n---\n"
        "Title: Two\n"
        "URL: https://b.example/\n"
        "\n"
        "Highlights:\n"
        "short body two\n"
    )
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    out = registry.dispatch("web_search_exa", {"query": "q", "objective": "o"})

    assert len(out) <= MAX_OUTPUT_CHARS + 100
    assert "https://a.example/" in out
    assert "https://b.example/" in out
    assert "short body two" in out
    assert "truncated" in out


def test_unsectioned_output_still_uses_global_truncation(monkeypatch, tmp_path: Path):
    stub = StubClient()
    stub.fetch_text = "x" * (MAX_OUTPUT_CHARS + 25)
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    out = registry.dispatch("web_fetch_exa", {"urls": ["https://example.com"]})
    assert "truncated (25 more chars)" in out
    assert len(out) < MAX_OUTPUT_CHARS + 100


# --- site-specific fetch routing ---

GITHUB_PULLS_JSON = [
    {
        "number": 1234,
        "title": "Fix the widget\nrenderer",
        "user": {"login": "alice"},
        "created_at": "2026-01-02T10:00:00Z",
        "labels": [{"name": "bug"}, {"name": "ui"}],
        "body": "Long body " * 50,
    },
    {
        "number": 1235,
        "title": "Add feature",
        "user": {"login": "bob"},
        "created_at": "2026-01-03T10:00:00Z",
        "labels": [],
        "body": None,
    },
]


def test_github_route_matches_pulls_issues_and_pr_urls():
    for url in [
        "https://github.com/pyglet/pyglet/pulls",
        "https://github.com/pyglet/pyglet/issues",
        "https://github.com/pyglet/pyglet/pull/1234",
        "https://github.com/pyglet/pyglet/pulls/1234",
        "https://www.github.com/pyglet/pyglet/pulls?state=closed",
    ]:
        assert webtools._match_site_route(url) is webtools._fetch_github
    for url in [
        "https://example.com/pulls",
        "https://github.com/pyglet/pyglet",
        "https://github.com/pyglet/pyglet/wiki",
        "https://api.github.com/repos/pyglet/pyglet/pulls",
    ]:
        assert webtools._match_site_route(url) is None


def test_github_pulls_route_formats_compact_list(monkeypatch):
    calls = []

    def fake_get(api_url):
        calls.append(api_url)
        return GITHUB_PULLS_JSON

    monkeypatch.setattr(webtools, "_github_api_get", fake_get)

    def boom():
        raise AssertionError("Exa should not be called for GitHub URLs")

    monkeypatch.setattr(webtools, "default_client", boom)

    out = webtools.web_fetch(["https://github.com/pyglet/pyglet/pulls"])

    assert calls == ["https://api.github.com/repos/pyglet/pyglet/pulls?state=open&per_page=30"]
    assert "# GitHub pull requests: pyglet/pyglet (open)" in out
    assert "URL: https://github.com/pyglet/pyglet/pulls" in out
    # Multi-line titles collapse to one line; labels and dates are compact.
    assert "#1234 Fix the widget renderer (alice, 2026-01-02) [bug, ui]" in out
    assert "#1235 Add feature (bob, 2026-01-03)" in out
    # The long body is excerpted, not dumped in full.
    assert "Long body" in out
    assert "..." in out


def test_github_issues_route_filters_pull_requests(monkeypatch):
    def fake_get(api_url):
        return [
            {"number": 1, "title": "Real issue", "user": {"login": "carol"},
             "created_at": "2026-02-01T00:00:00Z", "labels": [], "body": ""},
            {"number": 2, "title": "Actually a PR", "user": {"login": "dave"},
             "created_at": "2026-02-02T00:00:00Z", "labels": [], "body": "",
             "pull_request": {"url": "x"}},
        ]

    monkeypatch.setattr(webtools, "_github_api_get", fake_get)
    out = webtools.web_fetch(["https://github.com/pyglet/pyglet/issues"])

    assert "#1 Real issue (carol, 2026-02-01)" in out
    assert "Actually a PR" not in out


def test_github_single_pr_route(monkeypatch):
    def fake_get(api_url):
        return {
            "number": 1234,
            "title": "Fix the widget",
            "user": {"login": "alice"},
            "state": "open",
            "created_at": "2026-01-02T10:00:00Z",
            "updated_at": "2026-01-04T10:00:00Z",
            "labels": [{"name": "bug"}],
            "head": {"ref": "fix-widget"},
            "base": {"ref": "main"},
            "body": "Details here.",
        }

    monkeypatch.setattr(webtools, "_github_api_get", fake_get)
    out = webtools.web_fetch(["https://github.com/pyglet/pyglet/pull/1234"])

    assert "# GitHub pull request #1234: Fix the widget" in out
    assert "State: open" in out
    assert "Author: alice" in out
    assert "Labels: bug" in out
    assert "Branch: fix-widget -> main" in out
    assert "Body:\nDetails here." in out


def test_github_list_notes_pagination(monkeypatch):
    items = [
        {"number": i, "title": f"PR {i}", "user": {"login": "u"},
         "created_at": "2026-01-01T00:00:00Z", "labels": [], "body": ""}
        for i in range(1, webtools.GITHUB_PER_PAGE + 1)
    ]
    monkeypatch.setattr(webtools, "_github_api_get", lambda api_url: items)
    out = webtools.web_fetch(["https://github.com/pyglet/pyglet/pulls"])
    assert f"showing the first {webtools.GITHUB_PER_PAGE} open pull requests" in out


def test_github_failure_falls_back_to_exa(monkeypatch):
    def boom(api_url):
        raise webtools.WebError("rate limited")

    monkeypatch.setattr(webtools, "_github_api_get", boom)
    stub = StubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)

    out = webtools.web_fetch(["https://github.com/pyglet/pyglet/pulls"])

    # The GitHub URL was retried through the normal Exa path.
    assert stub.fetches == [(["https://github.com/pyglet/pyglet/pulls"], 3000)]
    assert stub.fetch_text in out


def test_mixed_urls_route_github_and_send_rest_to_exa(monkeypatch):
    def fake_get(api_url):
        return GITHUB_PULLS_JSON

    monkeypatch.setattr(webtools, "_github_api_get", fake_get)
    stub = StubClient()
    stub.fetch_text = "# Example\nURL: https://example.com/\n\nbody text"
    monkeypatch.setattr(webtools, "default_client", lambda: stub)

    out = webtools.web_fetch([
        "https://example.com/",
        "https://github.com/pyglet/pyglet/pulls",
    ])

    # Only the non-GitHub URL went to Exa.
    assert stub.fetches == [(["https://example.com/"], 3000)]
    assert "# GitHub pull requests: pyglet/pyglet (open)" in out
    assert "body text" in out
    # Sections keep the original URL order.
    assert out.index("https://example.com/") < out.index("https://github.com/pyglet/pyglet/pulls")


# --- session fetch cache ---

class EchoStubClient:
    """Stub whose response sections echo each requested URL."""

    def __init__(self):
        self.fetches: list[tuple] = []

    def fetch(self, urls, max_characters, *, cancel_token=None):
        self.fetches.append((list(urls), max_characters))
        return "\n\n".join(
            f"# Page {url}\nURL: {url}\n\nbody for {url}" for url in urls
        )


class PartialErrorStubClient:
    """Stub that fails every URL ending in /bad with an Exa error section."""

    def __init__(self):
        self.fetches: list[tuple] = []

    def fetch(self, urls, max_characters, *, cancel_token=None):
        self.fetches.append((list(urls), max_characters))
        parts = []
        for url in urls:
            if url.endswith("/bad"):
                parts.append(f"Error fetching {url}: CRAWL_UNKNOWN_ERROR")
            else:
                parts.append(f"# Page\nURL: {url}\n\ngood body")
        return "\n\n".join(parts)


def test_repeated_fetch_url_is_served_from_cache(monkeypatch, tmp_path: Path):
    stub = EchoStubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    registry = ToolRegistry(tmp_path)

    first = registry.dispatch("web_fetch_exa", {"urls": ["https://example.com/page"]})
    second = registry.dispatch("web_fetch_exa", {"urls": ["https://example.com/page"]})

    assert first == second
    assert "body for https://example.com/page" in first
    assert len(stub.fetches) == 1


def test_fetch_cache_key_includes_max_characters(monkeypatch):
    stub = EchoStubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)

    webtools.web_fetch(["https://example.com/page"], 1000)
    webtools.web_fetch(["https://example.com/page"], 2000)

    assert stub.fetches == [
        (["https://example.com/page"], 1000),
        (["https://example.com/page"], 2000),
    ]


def test_failed_fetches_are_not_cached(monkeypatch):
    stub = PartialErrorStubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)

    webtools.web_fetch(["https://example.com/ok", "https://example.com/bad"])
    webtools.web_fetch(["https://example.com/ok", "https://example.com/bad"])

    # The successful section was cached; only the failed URL went to Exa again.
    assert stub.fetches == [
        (["https://example.com/ok", "https://example.com/bad"], 3000),
        (["https://example.com/bad"], 3000),
    ]


def test_fetch_cache_is_bounded(monkeypatch):
    stub = EchoStubClient()
    monkeypatch.setattr(webtools, "default_client", lambda: stub)
    urls = [f"https://example.com/{i}" for i in range(webtools.FETCH_CACHE_MAX_ENTRIES + 1)]
    for i in range(0, len(urls), 10):
        webtools.web_fetch(urls[i:i + 10])
    # Oldest entry was evicted; newest is still cached.
    assert webtools._fetch_cache_get(urls[0], 3000) is None
    assert webtools._fetch_cache_get(urls[-1], 3000) is not None


def test_github_route_results_are_cached(monkeypatch):
    calls = []

    def fake_get(api_url):
        calls.append(api_url)
        return GITHUB_PULLS_JSON

    monkeypatch.setattr(webtools, "_github_api_get", fake_get)

    def boom():
        raise AssertionError("Exa should not be called")

    monkeypatch.setattr(webtools, "default_client", boom)

    first = webtools.web_fetch(["https://github.com/pyglet/pyglet/pulls"])
    second = webtools.web_fetch(["https://github.com/pyglet/pyglet/pulls"])

    assert len(calls) == 1
    assert first == second
    assert "#1234 Fix the widget renderer" in second