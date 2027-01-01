import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cody.agent import Agent
from cody.llm import LLMClient, LLMError
from cody.runtime.cancel import CancelToken
from cody.tools import ToolRegistry


def test_context_limit_prefers_runtime_n_ctx():
    models = [{
        "id": "Qwen3.5-4B-Q4_K_M",
        "context_length": 262144,
        "meta": {"n_ctx": 65536, "n_ctx_train": 262144},
        "status": {"args": ["--ctx-size","65536"], "preset": "ctx-size = 65536\n"}
    }]
    agent = Agent(llm=LLMClient('http://localhost:1/v1'), tools=ToolRegistry(Path('.')), model='Qwen3.5-4B-Q4_K_M')
    limit = agent.set_context_limit_from_models(models, 'Qwen3.5-4B-Q4_K_M')
    assert limit == 65536
    assert agent.context_limit == 65536
    assert agent.max_output_tokens == 7864


@pytest.mark.parametrize("max_tokens,expected", [(1024, True), (None, False)])
def test_chat_payload_handles_max_tokens(monkeypatch, max_tokens, expected):
    captured: dict[str, object] = {}
    sse = b"""data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}]}

data: [DONE]

""".splitlines(True)

    class FakeResp:
        headers = {"Content-Type": "text/event-stream"}

        def __iter__(self):
            return iter(sse)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b""

    def fake_urlopen(req, timeout=120.0):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResp()

    monkeypatch.setattr('urllib.request.urlopen', fake_urlopen)
    client = LLMClient('http://example.test/v1')
    client.chat(
        model='m',
        messages=[{'role': 'user', 'content': 'hi'}],
        tools=[],
        max_tokens=max_tokens,
        stream=True,
    )

    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert ("max_tokens" in payload) is expected
    if expected:
        assert payload["max_tokens"] == 1024


def test_usage_prefers_timings_predicted_per_second(tmp_path: Path):
    agent = Agent(llm=LLMClient('http://localhost:1/v1'), tools=ToolRegistry(tmp_path), model='m')
    result = SimpleNamespace(
        usage={"prompt_tokens":10,"completion_tokens":20,"total_tokens":30,"timings":{"predicted_per_second":13.37,"predicted_n":20,"predicted_ms":1496.0}},
        elapsed_s=99.0,
        raw={}
    )
    u = agent._build_usage(result, [{"role":"system","content":"s"},{"role":"assistant","content":"a"}])
    assert abs(u["tok_s"] - 13.37) < 0.001
    assert u["estimated"] is False


def test_stream_parses_reasoning_and_usage(monkeypatch, tmp_path: Path):
    # Simulate SSE: reasoning deltas, content delta, stop, empty choices usage+timings, DONE
    sse = b"""data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null}}],\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}],\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}],\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" there\"}}],\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[{\"finish_reason\":\"stop\",\"index\":0,\"delta\":{}}],\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[],\"object\":\"chat.completion.chunk\",\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":3330,\"total_tokens\":3347},\"timings\":{\"predicted_per_second\":13.374,\"predicted_n\":3330,\"predicted_ms\":248907.028}}

data: [DONE]

""".splitlines(True)

    class FakeResp:
        headers = {"Content-Type": "text/event-stream"}
        def __iter__(self): return iter(sse)
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b""

    monkeypatch.setattr('urllib.request.urlopen', lambda req, timeout=120.0: FakeResp())
    client = LLMClient('http://example.test/v1')
    deltas = []
    reasoning = []
    res = client.chat(model='m', messages=[{'role':'user','content':'hi'}], tools=[], stream=True, on_delta=deltas.append, on_reasoning=reasoning.append)
    assert res.message['content'] == 'Hi there'
    assert res.message['reasoning_content'] == 'think'
    assert deltas == ['Hi', ' there']
    assert reasoning == ['think']
    assert res.raw['finish_reason'] == 'stop'
    assert res.usage['prompt_tokens'] == 17
    assert res.usage['completion_tokens'] == 3330
    assert res.usage['timings']['predicted_per_second'] == 13.374


def test_stream_parses_prompt_progress(monkeypatch):
    sse = b"""data: {\"prompt_progress\":{\"total\":100,\"cache\":20,\"processed\":50,\"time_ms\":1234},\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}],\"object\":\"chat.completion.chunk\"}

data: {\"choices\":[],\"object\":\"chat.completion.chunk\",\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"total_tokens\":6},\"timings\":{\"prompt_n\":5,\"prompt_ms\":10,\"predicted_n\":1,\"predicted_ms\":20}}

data: [DONE]

""".splitlines(True)

    class FakeResp:
        headers = {"Content-Type": "text/event-stream"}
        def __iter__(self): return iter(sse)
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b""

    monkeypatch.setattr('urllib.request.urlopen', lambda req, timeout=120.0: FakeResp())
    client = LLMClient('http://example.test/v1')
    progress = []
    deltas = []
    res = client.chat(model='m', messages=[{'role':'user','content':'hi'}], tools=[], stream=True, on_delta=deltas.append, on_progress=progress.append)
    assert deltas == ['Hi']
    assert progress and progress[0]['total'] == 100
    assert progress[0]['processed'] == 50
    assert res.usage['timings']['prompt_n'] == 5


def test_reasoning_only_stream_drop_resets_and_retries(monkeypatch):
    client = LLMClient('http://example.test/v1', connection_retries=1)
    monkeypatch.setattr('cody.llm._sleep_with_cancel', lambda seconds, cancel_token: None)
    reasoning: list[str] = []
    resets: list[bool] = []
    calls = {'n': 0}

    def fake_once(payload, on_delta=None, on_reasoning=None, cancel_token=None, on_progress=None):
        calls['n'] += 1
        if calls['n'] == 1:
            on_reasoning('partial thought')
            raise LLMError('Connection lost: stream ended before completion')
        return SimpleNamespace(message={'role': 'assistant', 'content': 'ok'})

    monkeypatch.setattr(client, '_chat_stream_once', fake_once)
    result = client._chat_stream(
        {'model': 'm'},
        on_reasoning=reasoning.append,
        on_stream_reset=lambda: resets.append(True),
    )
    assert calls['n'] == 2
    assert resets == [True]
    assert reasoning == ['partial thought']
    assert result.message['content'] == 'ok'


def test_reasoning_content_fallback_when_content_empty():
    from cody.agent import Agent
    from cody.tools import ToolRegistry

    class L:
        def chat(self, **kwargs):
            return SimpleNamespace(message={"role":"assistant","content":"", "reasoning_content":"final answer"}, usage={"prompt_tokens":1,"completion_tokens":1,"total_tokens":2})

    a = Agent(L(), ToolRegistry(Path('.')), model='m', stream=False)
    res = a.run([{"role":"system","content":"s"}])
    assert res.text == "final answer"


def test_non_stream_cancel_interrupts_inflight_request():
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                self.rfile.read(length)
                time.sleep(0.5)
                payload = b'{"choices":[{"message":{"role":"assistant","content":"late"}}]}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception:
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), SlowHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    token = CancelToken()

    def cancel_soon():
        time.sleep(0.05)
        token.cancel()

    threading.Thread(target=cancel_soon, daemon=True).start()
    client = LLMClient(f'http://127.0.0.1:{server.server_port}/v1', timeout=5.0)
    try:
        with pytest.raises(LLMError, match='CANCELLED'):
            client.chat(model='m', messages=[{'role': 'user', 'content': 'hi'}], tools=[], stream=False, cancel_token=token)
    finally:
        server.shutdown()
        server.server_close()
def test_detect_vision_explicit_modalities():
    from cody.llm import _detect_vision

    assert _detect_vision({"modalities": ["text", "image"]}) is True
    assert _detect_vision({"modalities": ["text"]}) is False
    assert _detect_vision({"input_modalities": ["text", "vision"]}) is True


def test_detect_vision_mmproj_present():
    from cody.llm import _detect_vision

    assert _detect_vision({"mmproj": "/models/mmproj.gguf"}) is True
    assert _detect_vision({"mmproj_path": "x.gguf"}) is True
    # Empty/falsy mmproj does not imply vision.
    assert _detect_vision({"mmproj": ""}) is None


def test_detect_vision_architecture_markers():
    from cody.llm import _detect_vision

    assert _detect_vision({"architecture": "llava"}) is True
    assert _detect_vision({"architecture": "qwen2vl"}) is True
    assert _detect_vision({"architecture": "clip"}) is True
    # A plain text architecture yields unknown (not a hard False).
    assert _detect_vision({"architecture": "llama"}) is None


def test_detect_vision_unknown_when_empty():
    from cody.llm import _detect_vision

    assert _detect_vision({}) is None
    assert _detect_vision({"some": "unrelated"}) is None


def test_detect_vision_models_list():
    from cody.llm import _detect_vision

    props = {"models": [{"name": "some-vision-model", "architecture": "mtmd"}]}
    assert _detect_vision(props) is True


def test_get_props_caches_and_degrades(monkeypatch):
    calls = {"n": 0}

    class FakeClient(LLMClient):
        # Probes go through _probe → _request_once (single attempt, no retry
        # ladder); override that so the fake intercepts them without sleeps.
        def _request_once(self, method, path, payload=None, cancel_token=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"architecture": "llava"}
            return {}

    client = FakeClient("http://x/v1")
    assert client.get_props() == {"architecture": "llava"}
    # Second call is cached (no new request).
    assert client.get_props() == {"architecture": "llava"}
    assert calls["n"] == 1
    assert client.vision_supported() is True


def test_get_props_unreachable_returns_empty(monkeypatch):
    class BrokenClient(LLMClient):
        def _request_once(self, method, path, payload=None, cancel_token=None):
            raise LLMError("boom")

    client = BrokenClient("http://x/v1")
    assert client.get_props() == {}
    assert client.vision_supported() is None


def test_vision_supported_router_fallback_to_models_list(monkeypatch):
    """Router mode: /props carries no model info, so detection falls back
    to the loaded-model entry's architecture in /v1/models."""
    class RouterClient(LLMClient):
        def _request_once(self, method, path, payload=None, cancel_token=None):
            if path == "/props":
                return {"role": "router", "max_instances": 1, "n_ctx": 0}
            if path == "/models":
                return {"data": [{
                    "id": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS",
                    "architecture": {"input_modalities": ["text", "image"]},
                }]}
            raise LLMError(f"unexpected {path}")

    client = RouterClient("http://x/v1")
    assert client.vision_supported("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS") is True
    assert client.detected_modalities("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS") == {"text", "image"}
    # A model id that is not listed yields no signal.
    assert client.vision_supported("other-model") is None


def test_vision_supported_router_text_only(monkeypatch):
    class RouterClient(LLMClient):
        def _request_once(self, method, path, payload=None, cancel_token=None):
            if path == "/props":
                return {"role": "router"}
            if path == "/models":
                return {"data": [{
                    "id": "text-model",
                    "architecture": {"input_modalities": ["text"]},
                }]}
            raise LLMError(f"unexpected {path}")

    client = RouterClient("http://x/v1")
    assert client.vision_supported("text-model") is False
    assert client.detected_modalities("text-model") == set()


def test_vision_supported_prefers_props_signal(monkeypatch):
    class Client(LLMClient):
        def _request_once(self, method, path, payload=None, cancel_token=None):
            if path == "/props":
                return {"modalities": ["text", "image"]}
            raise LLMError(f"unexpected {path}")

    client = Client("http://x/v1")
    assert client.vision_supported("any-model") is True


def test_model_capabilities_per_entry(monkeypatch):
    """model_capabilities returns per-model name + capabilities, detecting
    vision PER ENTRY from each /v1/models entry's architecture (not /props,
    which describes only the loaded model)."""
    class Client(LLMClient):
        def _request(self, method, path, payload=None, cancel_token=None):
            if path == "/props":
                return {"role": "router"}
            if path == "/models":
                return {"data": [
                    {"id": "ocr-model",
                     "architecture": {"input_modalities": ["text", "image"]},
                     "meta": {"n_ctx": 4096},
                     "status": {"value": "loaded"}},
                    {"id": "text-model",
                     "architecture": {"input_modalities": ["text"]},
                     "status": {"value": "loading"}},
                ]}
            raise LLMError(f"unexpected {path}")

    client = Client("http://x/v1")
    caps = client.model_capabilities()
    by_name = {c["name"]: c for c in caps}
    assert set(by_name) == {"ocr-model", "text-model"}
    assert by_name["ocr-model"]["vision"] is True
    assert by_name["ocr-model"]["context"] == 4096
    assert by_name["ocr-model"]["loaded"] is True
    assert by_name["text-model"]["vision"] is False
    assert by_name["text-model"]["context"] is None  # no meta.n_ctx reported
    assert by_name["text-model"]["loaded"] is False


def test_model_capabilities_string_architecture(monkeypatch):
    """A bare-string architecture field is still detected (router-safe)."""
    class Client(LLMClient):
        def _request(self, method, path, payload=None, cancel_token=None):
            if path == "/props":
                return {"role": "router"}
            if path == "/models":
                return {"data": [
                    {"id": "vision-str", "architecture": "llama.cpp:vision"},
                ]}
            raise LLMError(f"unexpected {path}")

    client = Client("http://x/v1")
    caps = {c["name"]: c for c in client.model_capabilities()}
    assert caps["vision-str"]["vision"] is True