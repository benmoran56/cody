import json
import pytest

import cody.llm as llm_module
from cody.llm import LLMClient, LLMError, is_retryable_connection_error


class FlakyOperation:
    def __init__(self, failures: int, error: str = "Failed to connect to http://x/v1: refused"):
        self.failures = failures
        self.error = error
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise LLMError(self.error)
        return {"ok": True}


def test_connection_retries_with_doubling_delays(monkeypatch):
    sleeps: list[float] = []
    statuses: list[str] = []
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=3)
    client.on_retry = statuses.append
    operation = FlakyOperation(3)

    assert client._call_with_retries(operation) == {"ok": True}
    assert operation.calls == 4
    assert sleeps == [1.0, 2.0, 4.0]
    assert statuses == [
        "Connection lost; retrying in 1s (1/3)",
        "Connection lost; retrying in 2s (2/3)",
        "Connection lost; retrying in 4s (3/3)",
    ]


def test_connection_retries_stop_after_configured_count(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=2)
    operation = FlakyOperation(5)

    with pytest.raises(LLMError):
        client._call_with_retries(operation)

    assert operation.calls == 3
    assert sleeps == [1.0, 2.0]


def test_non_retryable_errors_fail_immediately(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=3)
    operation = FlakyOperation(1, error="HTTP 404 from http://x/v1/models: missing")

    with pytest.raises(LLMError):
        client._call_with_retries(operation)

    assert operation.calls == 1
    assert sleeps == []


def test_cancel_during_backoff_stops_retries(monkeypatch):
    class CancelToken:
        is_cancelled = False

    token = CancelToken()

    def cancel_during_sleep(seconds, cancel_token):
        cancel_token.is_cancelled = True

    monkeypatch.setattr(llm_module, "_sleep_with_cancel", cancel_during_sleep)
    client = LLMClient("http://x/v1", connection_retries=3)
    operation = FlakyOperation(5)

    with pytest.raises(LLMError, match="CANCELLED"):
        client._call_with_retries(operation, cancel_token=token)

    assert operation.calls == 1


def test_retry_resets_stream_output_once(monkeypatch):
    sleeps: list[float] = []
    resets: list[int] = []
    stream_state = {"saw_output": True}
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=1)
    operation = FlakyOperation(1)

    client._call_with_retries(
        operation,
        stream_state=stream_state,
        on_stream_reset=lambda: resets.append(1),
    )

    assert resets == [1]
    assert stream_state["saw_output"] is False


def test_exhausted_retries_clear_partial_stream_output(monkeypatch):
    # When no retry is possible, a truncated stream must still be cleared so it
    # is not left on screen as a completed answer next to the error.
    sleeps: list[float] = []
    resets: list[int] = []
    stream_state = {"saw_output": True}
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=0)
    operation = FlakyOperation(5)

    with pytest.raises(LLMError):
        client._call_with_retries(
            operation,
            stream_state=stream_state,
            on_stream_reset=lambda: resets.append(1),
        )

    assert resets == [1]
    assert stream_state["saw_output"] is False
    assert sleeps == []


def test_non_retryable_error_keeps_partial_stream_output(monkeypatch):
    # A non-transport error (e.g. an HTTP status error) should not wipe content.
    resets: list[int] = []
    stream_state = {"saw_output": True}
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: None)
    client = LLMClient("http://x/v1", connection_retries=3)
    operation = FlakyOperation(1, error="HTTP 400 from http://x/v1: bad request")

    with pytest.raises(LLMError):
        client._call_with_retries(
            operation,
            stream_state=stream_state,
            on_stream_reset=lambda: resets.append(1),
        )

    assert resets == []
    assert stream_state["saw_output"] is True


def test_non_stream_read_drop_is_wrapped_and_retried(monkeypatch):
    # ``resp.read()`` can raise IncompleteRead/OSError directly when the
    # connection drops after headers. That must become a retryable LLMError.
    sleeps: list[float] = []
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=1)
    calls = {"count": 0}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            calls["count"] += 1
            if calls["count"] == 1:
                raise llm_module.http.client.IncompleteRead(b"", 10)
            return b'{"ok": true}'

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", lambda *a, **k: FakeResp())

    assert client._request("GET", "/models") == {"ok": True}
    assert calls["count"] == 2
    assert sleeps == [1.0]


def test_retryable_error_classification():
    assert is_retryable_connection_error(LLMError("Failed to connect to http://x/v1: refused"))
    assert is_retryable_connection_error(LLMError("Request timed out: http://x/v1"))
    assert is_retryable_connection_error(
        LLMError("Connection lost while reading response from http://x/v1: IncompleteRead(10 bytes read, 5 more expected)")
    )
    assert is_retryable_connection_error(
        LLMError("Connection lost while reading response from http://x/v1: [Errno 32] Broken pipe")
    )
    assert not is_retryable_connection_error(LLMError("HTTP 503 from http://x/v1: unavailable"))
    assert not is_retryable_connection_error(LLMError("HTTP 500 from http://x/v1: unavailable"))
    assert not is_retryable_connection_error(LLMError("HTTP 404 from http://x/v1: missing"))
    # A server-side error that merely mentions "connection" is not a transport drop.
    assert not is_retryable_connection_error(LLMError("HTTP 400 from http://x/v1: connection pool exhausted"))
    assert not is_retryable_connection_error(LLMError("CANCELLED"))


def test_http_5xx_not_retried(monkeypatch):
    # A persistent server-side error (HTTP 500) is not a transient connection failure,
    # so it must fail immediately without burning the retry backoff budget.
    sleeps: list[float] = []
    monkeypatch.setattr(llm_module, "_sleep_with_cancel", lambda seconds, token: sleeps.append(seconds))
    client = LLMClient("http://x/v1", connection_retries=3)
    operation = FlakyOperation(1, error="HTTP 500 from http://x/v1/chat/completions: unavailable")

    with pytest.raises(LLMError):
        client._call_with_retries(operation)

    assert operation.calls == 1
    assert sleeps == []


def test_stream_end_requires_terminal_signal(monkeypatch):
    # Servers may omit the [DONE] sentinel, but the stream still has to end with
    # an explicit terminal signal (finish_reason or final usage chunk). Content
    # followed by a bare EOF is a mid-stream drop and must be retried.
    client = LLMClient("http://x/v1", connection_retries=3)

    class FakeResp:
        def __init__(self, lines):
            self._lines = list(lines)
            self._it = iter(self._lines)
            self.headers = {"Content-Type": "text/event-stream"}

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._it)

        def close(self):
            pass

    content = json.dumps({"choices": [{"delta": {"content": "hi"}}]})
    finish = json.dumps({"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}]})
    usage = json.dumps({
        "choices": [],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    })

    # finish_reason without [DONE] is a clean finish.
    result = client._stream_sse(
        FakeResp([f"data: {content}".encode(), f"data: {finish}".encode()]),
        url="http://x/v1/chat/completions",
    )
    assert result.message["content"] == "hi"

    # A final usage-only chunk without [DONE] is also a clean finish.
    result = client._stream_sse(
        FakeResp([f"data: {content}".encode(), f"data: {usage}".encode()]),
        url="http://x/v1/chat/completions",
    )
    assert result.message["content"] == "hi"

    # Content followed by a bare EOF indicates a dropped connection.
    with pytest.raises(LLMError):
        client._stream_sse(FakeResp([f"data: {content}".encode()]), url="http://x/v1/chat/completions")

    # No content at all before the stream ends: also a connection error.
    with pytest.raises(LLMError):
        client._stream_sse(FakeResp([b"data: {}\n"]), url="http://x/v1/chat/completions")


def test_streaming_chat_returns_accumulated_message(monkeypatch):
    # The streaming request path must return the message accumulated by the SSE
    # parser, not a fresh empty message. Otherwise the TUI shows the streamed
    # answer and then replaces it with "(no text response)" when the run ends.
    client = LLMClient("http://x/v1", connection_retries=0)

    class FakeStream:
        headers = {"Content-Type": "text/event-stream"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            content = json.dumps({"choices": [{"delta": {"content": "hello"}}]})
            tool = json.dumps({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "file_read", "arguments": "{}"},
                        }],
                    },
                }],
            })
            yield f"data: {content}".encode("utf-8")
            yield f"data: {tool}".encode("utf-8")
            finish = json.dumps({"choices": [{"index": 0, "finish_reason": "tool_calls", "delta": {}}]})
            yield f"data: {finish}".encode("utf-8")
            yield b"data: [DONE]"

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", lambda *a, **k: FakeStream())

    result = client.chat(model="m", messages=[], tools=[], stream=True)

    assert result.message["content"] == "hello"
    assert result.message["tool_calls"][0]["id"] == "c1"
    assert result.message["tool_calls"][0]["function"]["name"] == "file_read"
    assert result.raw["finish_reason"] == "tool_calls"
