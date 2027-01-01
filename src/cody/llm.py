from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ChatResult:
    message: dict[str, Any]
    raw: dict[str, Any]
    usage: dict[str, int] | None = None
    elapsed_s: float = 0.0


class LLMError(RuntimeError):
    pass


class HTTPStatusError(LLMError):
    """HTTP-level failure carrying the status code, for callers that branch
    on it (e.g. treating a missing admin route differently from a load
    error)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_retryable_connection_error(err: Exception) -> bool:
    """Return True for transient transport failures that are safe to retry.

    Uses word-boundary matching for ambiguous tokens. HTTP error responses are
    never retried: the server answered, so the failure is not a transport drop,
    even when the error body happens to mention "connection".
    """
    if isinstance(err, LLMError) and str(err).startswith("CANCELLED"):
        return False
    msg = str(err).lower()
    # The server returned an HTTP status; the connection itself worked.
    if re.match(r"^http \d{3}\b", msg):
        return False
    # Patterns that must match as whole words to avoid false positives.
    word_patterns = [
        r"\bconnection\b",
        r"\btimeout\b",
        r"\btimed out\b",
        r"\bunreachable\b",
        r"\broute to host\b",
        r"\bname resolution\b",
    ]
    # Patterns that are specific enough to match as substrings.
    substring_patterns = [
        "failed to connect",
        "network is unreachable",
        "no route to host",
        "temporary failure in name resolution",
        "incomplete read",
        "broken pipe",
    ]
    return any(re.search(p, msg) for p in word_patterns) or any(re.search(p, msg) for p in substring_patterns)


# Architecture strings that indicate a vision/multimodal model (mmproj loaded
# or a native multimodal architecture). Matched case-insensitively as
# substrings against /props values.
_VISION_ARCH_MARKERS = (
    "clip",
    "vision",
    "mtmd",
    "llava",
    "qwen2-vl",
    "qwen2.5-vl",
    "qwen2vl",
    "minicpm-v",
    "pixtral",
    "gemini",
    "paligemma",
    "internvl",
)


def _detect_vision(props: dict[str, Any]) -> bool | None:
    """Heuristic: does the loaded model support image input?

    Returns True/False on a clear signal, None when unknown. llama.cpp's
    /props has no single authoritative vision flag, so we look for:
      * an explicit ``modalities``/``input_modalities`` list mentioning
        "image" or "vision",
      * mmproj-related keys (presence implies a projector is loaded),
      * architecture strings carrying a vision marker.
    Absence of all signals yields None (unknown), never a hard False —
    false negatives are worse than "unknown" here.
    """
    if not isinstance(props, dict):
        return None

    # 1. Explicit modality declarations, if the server provides them.
    for key in ("modalities", "input_modalities", "supported_modalities"):
        value = props.get(key)
        if isinstance(value, list) and value:
            joined = " ".join(str(v).lower() for v in value)
            if "image" in joined or "vision" in joined:
                return True
            return False
        if isinstance(value, str) and value:
            low = value.lower()
            if "image" in low or "vision" in low:
                return True
            return False

    # 2. mmproj presence: a multimodal projector is loaded => vision.
    for key in ("mmproj", "mmproj_path", "multimodal_projector", "projector"):
        if key in props and props[key]:
            return True

    # 3. Architecture / model-name markers.
    blob_parts: list[str] = []
    for key in ("architecture", "arch", "model_path", "model", "name", "dtype"):
        value = props.get(key)
        if isinstance(value, str):
            blob_parts.append(value.lower())
        elif isinstance(value, dict):
            for v in value.values():
                if isinstance(v, str):
                    blob_parts.append(v.lower())
    # Some servers nest the loaded-model info under a "models" list.
    models = props.get("models")
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict):
                for key in ("architecture", "name", "model"):
                    value = entry.get(key)
                    if isinstance(value, str):
                        blob_parts.append(value.lower())
    blob = " ".join(blob_parts)
    if any(marker in blob for marker in _VISION_ARCH_MARKERS):
        return True
    return None


def _sleep_with_cancel(seconds: float, cancel_token: Any) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise LLMError("CANCELLED")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.05, remaining))


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "llama",
        timeout: float = 120.0,
        connection_retries: int = 3,
        on_retry: Callable[[str], None] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.connection_retries = min(10, max(0, int(connection_retries)))
        self.on_retry = on_retry
        self._props_cache: dict[str, Any] | None = None

    def load_model(self, model: str, timeout_s: float = 120.0) -> None:
        """Ask a router-mode server to load ``model`` and block until ready.

        Uses the ``POST /models/load`` management endpoint, then polls
        ``GET /models`` until the entry's ``status.value`` is ``loaded``.
        Single-model servers have no such route and answer 404 — their one
        model is already loaded, so that is reported as success. Raises
        LLMError on a failed load or timeout.
        """
        try:
            self._probe("POST", "/models/load", {"model": model})
        except HTTPStatusError as e:
            if e.status == 404:
                # Single-model mode: no admin routes; the loaded model stands.
                return
            raise LLMError(f"Failed to load model '{model}': {e}") from e
        except LLMError as e:
            if "CANCELLED" in str(e):
                raise
            raise LLMError(f"Failed to load model '{model}': {e}") from e

        # A different model is now loaded: drop the cached /props so the
        # capability detection after a switch describes the NEW model.
        self._props_cache = None

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                items = self.list_models_raw()
            except LLMError as e:
                if "CANCELLED" in str(e):
                    raise
                # Transient listing error mid-load: keep polling.
                items = []
            for item in items:
                if item.get("id") != model:
                    continue
                status = item.get("status")
                value = status.get("value") if isinstance(status, dict) else status
                if value == "loaded":
                    return
                if value in {"failed", "error"}:
                    raise LLMError(f"Failed to load model '{model}': server reports {value!r}")
                break  # still loading (or unknown status): poll again
            time.sleep(0.3)
        raise LLMError(f"Timed out after {int(timeout_s)}s waiting for model '{model}' to load")

    def get_props(self) -> dict[str, Any]:
        """Fetch the server's ``/props`` payload (best-effort, cached).

        Used for capability detection (e.g. whether the loaded model is
        vision-capable). Returns an empty dict when the endpoint is
        unavailable, so callers can degrade gracefully.
        """
        if self._props_cache is None:
            try:
                resp = self._probe("GET", "/props")
                self._props_cache = resp if isinstance(resp, dict) else {}
            except Exception:
                self._props_cache = {}
        return self._props_cache

    def vision_supported(self, model: str = "") -> bool | None:
        """Best-effort detection of whether the loaded model reads images.

        llama.cpp does not advertise vision capability through a single
        authoritative field, so this is a heuristic over ``/props``:
        True/False when a clear signal exists, None when unknown. Callers
        must treat None as "allow, but warn".
        """
        props = self.get_props()
        if props:
            detected = _detect_vision(props)
            if detected is not None:
                return detected
        # Router mode: /props carries no model information at all, so fall
        # back to the loaded-model entries in /v1/models. Current llama.cpp
        # merges each instance's architecture there, including
        # input_modalities (["text", "image"] for multimodal models).
        try:
            entries = self.list_models_raw()
        except LLMError:
            return None
        for item in entries:
            if model and item.get("id") != model:
                continue
            arch = item.get("architecture")
            if isinstance(arch, dict):
                detected = _detect_vision(arch)
                if detected is not None:
                    return detected
        return None

    def detected_modalities(self, model: str = "") -> set[str]:
        """Modality names for the current model (e.g. {"text", "image"}),
        or empty when detection is unavailable or says text-only. Uses the
        same signals as vision_supported(): /props first, then the
        loaded-model entry in /v1/models (router-safe)."""
        if not self.vision_supported(model):
            return set()
        return {"text", "image"}

    def _call_with_retries(
        self,
        operation: Callable[[], Any],
        *,
        cancel_token: Any = None,
        stream_state: dict[str, bool] | None = None,
        on_stream_reset: Callable[[], None] | None = None,
        max_attempts: int | None = None,
    ) -> Any:
        delay = 1.0
        attempt = 0
        retries = self.connection_retries if max_attempts is None else max_attempts
        while True:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                raise LLMError("CANCELLED")
            try:
                return operation()
            except Exception as e:
                if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                    raise LLMError("CANCELLED") from e
                retryable = is_retryable_connection_error(e)
                # Drop partial streamed output as soon as a transport failure is
                # detected, including when retries are exhausted or disabled, so
                # a truncated answer is never left on screen as if it completed.
                if retryable and stream_state is not None and any(stream_state.values()) and on_stream_reset is not None:
                    on_stream_reset()
                    for key in stream_state:
                        stream_state[key] = False
                if attempt >= retries or not retryable:
                    raise
                attempt += 1
                message = f"Connection lost; retrying in {delay:.0f}s ({attempt}/{retries})"
                if self.on_retry is not None:
                    try:
                        self.on_retry(message)
                    except Exception:
                        pass
                _sleep_with_cancel(delay, cancel_token)
                delay *= 2

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None, cancel_token: Any = None) -> dict[str, Any]:
        return self._call_with_retries(
            lambda: self._request_once(method, path, payload, cancel_token),
            cancel_token=cancel_token,
        )

    def _probe(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Best-effort request for startup capability probes (no retry ladder).

        The default retry ladder (1+2+4s backoff) exists to recover a user's
        in-flight chat request; a background probe (vision detection, model
        preload) deciding whether to advertise a feature must not burn
        seconds on an unreachable server, so probes get a single attempt.
        Delegates to ``_request_once`` so subclasses that override
        ``_request`` (tests' fakes) are unaffected — probes never used the
        retry path — while still raising so callers' ``except`` handling
        (cache-empty / notice) applies.
        """
        return self._request_once(method, path, payload)

    def _request_once(self, method: str, path: str, payload: dict[str, Any] | None = None, cancel_token: Any = None) -> dict[str, Any]:
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise LLMError("CANCELLED")
        if cancel_token is not None:
            body = self._request_cancellable(url, method, data, headers, cancel_token)
        else:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")
                raise HTTPStatusError(e.code, f"HTTP {e.code} from {url}: {detail[:500]}") from e
            except urllib.error.URLError as e:
                raise LLMError(f"Failed to connect to {url}: {e.reason}") from e
            except TimeoutError as e:
                raise LLMError(f"Request timed out: {url}") from e
            except (OSError, http.client.HTTPException) as e:
                raise LLMError(f"Connection lost while reading response from {url}: {e}") from e

        if not body.strip():
            return {}
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as e:
            raise LLMError(f"Invalid JSON from {url}: {e}") from e
        if not isinstance(parsed, dict):
            raise LLMError(f"Unexpected response from {url}: expected object")
        return parsed

    def _request_cancellable(self, url: str, method: str, data: bytes | None, headers: dict[str, str], cancel_token: Any) -> str:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in {"http", "https"}:
            raise LLMError(f"Unsupported URL scheme: {parts.scheme}")
        full_path = parts.path or "/"
        if parts.query:
            full_path += "?" + parts.query
        conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parts.hostname, parts.port, timeout=self.timeout)
        stop = threading.Event()

        def watch_cancel() -> None:
            while not stop.wait(0.05):
                if getattr(cancel_token, "is_cancelled", False):
                    try:
                        conn.close()
                    except Exception:
                        pass
                    return

        watcher = threading.Thread(target=watch_cancel, daemon=True, name="cody-llm-cancel")
        watcher.start()
        try:
            conn.request(method, full_path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if getattr(cancel_token, "is_cancelled", False):
                raise LLMError("CANCELLED")
            body = raw.decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise HTTPStatusError(resp.status, f"HTTP {resp.status} from {url}: {body[:500]}")
            return body
        except LLMError:
            raise
        except (OSError, http.client.HTTPException, TimeoutError) as e:
            if getattr(cancel_token, "is_cancelled", False):
                raise LLMError("CANCELLED") from e
            raise LLMError(f"Failed to connect to {url}: {e}") from e
        finally:
            stop.set()
            try:
                conn.close()
            except Exception:
                pass
            watcher.join(timeout=0.5)

    def list_models_raw(self) -> list[dict[str, Any]]:
        resp = self._request("GET", "/models")
        data = resp.get("data", [])
        if not isinstance(data, list):
            raise LLMError("Unexpected /models response: 'data' is not a list")
        return [item for item in data if isinstance(item, dict)]

    def list_models(self) -> list[str]:
        ids: list[str] = []
        for item in self.list_models_raw():
            model_id = item.get("id")
            if model_id:
                ids.append(str(model_id))
        seen: set[str] = set()
        out: list[str] = []
        for mid in ids:
            if mid not in seen:
                seen.add(mid)
                out.append(mid)
        return out

    def model_capabilities(self) -> list[dict[str, Any]]:
        """Per-model name + capabilities for the ``list_models`` tool.

        Vision is detected PER ENTRY from each ``/v1/models`` entry's
        ``architecture`` (via ``_detect_vision``) — NOT from ``/props``,
        which describes only the currently loaded model and would return
        the wrong model's capability for an unloaded one. Context length
        comes from ``meta.n_ctx`` when the entry reports it (may be absent
        for unloaded models). ``loaded`` reflects the entry's status.
        """
        out: list[dict[str, Any]] = []
        for item in self.list_models_raw():
            model_id = item.get("id")
            if not model_id:
                continue
            arch = item.get("architecture")
            if isinstance(arch, dict):
                vision = _detect_vision(arch)
            elif isinstance(arch, str):
                vision = _detect_vision({"architecture": arch})
            else:
                vision = None
            ctx = None
            meta = item.get("meta")
            if isinstance(meta, dict) and isinstance(meta.get("n_ctx"), int):
                ctx = meta["n_ctx"]
            status = item.get("status")
            loaded = None
            if isinstance(status, dict):
                loaded = status.get("value") == "loaded"
            elif isinstance(status, str):
                loaded = status == "loaded"
            out.append({
                "name": str(model_id),
                "vision": vision,
                "context": ctx,
                "loaded": loaded,
            })
        return out

    def chat(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float = 1.0, max_tokens: int | None = None, stream: bool = False, on_delta: Callable[[str], None] | None = None, on_reasoning: Callable[[str], None] | None = None, cancel_token: Any = None, on_progress: Callable[[dict[str, Any]], None] | None = None, on_stream_reset: Callable[[], None] | None = None) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        # OpenAI-compatible max_tokens maps to llama.cpp n_predict. Omit it when
        # no context size is known so callers can keep the server's default.
        if isinstance(max_tokens, int) and max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        t0 = time.monotonic()
        if stream:
            result = self._chat_stream(
                payload,
                on_delta=on_delta,
                on_reasoning=on_reasoning,
                cancel_token=cancel_token,
                on_progress=on_progress,
                on_stream_reset=on_stream_reset,
            )
            result.elapsed_s = max(0.0, time.monotonic() - t0)
            return result
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise LLMError("CANCELLED")
        resp = self._request("POST", "/chat/completions", payload, cancel_token=cancel_token)
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise LLMError("CANCELLED")
        result = self._result_from_response(resp)
        result.elapsed_s = max(0.0, time.monotonic() - t0)
        return result

    @staticmethod
    def _parse_usage(resp: dict[str, Any]) -> dict[str, Any] | None:
        usage = resp.get("usage")
        if not isinstance(usage, dict):
            return None
        out: dict[str, Any] = {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            v = usage.get(k)
            if isinstance(v, (int, float)):
                out[k] = int(v)
        for k in ("prompt_tokens_details", "timings"):
            v = usage.get(k)
            if isinstance(v, dict):
                out[k] = v
        # llama.cpp router/timings sometimes at top-level
        if "timings" not in out and isinstance(resp.get("timings"), dict):
            out["timings"] = resp["timings"]
        return out or None

    def _result_from_response(self, resp: dict[str, Any]) -> ChatResult:
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("Model returned no choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMError("Invalid choice format")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMError("Invalid message format in response")
        raw = dict(resp)
        raw.setdefault("finish_reason", first.get("finish_reason"))
        return ChatResult(message=message, raw=raw, usage=self._parse_usage(resp))

    def _chat_stream(
        self,
        payload: dict[str, Any],
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        cancel_token: Any = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_stream_reset: Callable[[], None] | None = None,
    ) -> ChatResult:
        stream_state = {"saw_output": False, "saw_reasoning": False}

        def wrapped_delta(chunk: str) -> None:
            stream_state["saw_output"] = True
            if on_delta is not None:
                on_delta(chunk)

        def wrapped_reasoning(chunk: str) -> None:
            stream_state["saw_reasoning"] = True
            if on_reasoning is not None:
                on_reasoning(chunk)

        return self._call_with_retries(
            lambda: self._chat_stream_once(
                payload,
                on_delta=wrapped_delta,
                on_reasoning=wrapped_reasoning,
                cancel_token=cancel_token,
                on_progress=on_progress,
            ),
            cancel_token=cancel_token,
            stream_state=stream_state,
            on_stream_reset=on_stream_reset,
        )

    def _stream_sse(self, resp, url: str, on_delta: Callable[[str], None] | None = None, on_reasoning: Callable[[str], None] | None = None, cancel_token: Any = None, on_progress: Callable[[dict[str, Any]], None] | None = None) -> ChatResult:
        """Parse an SSE/x-ndjson stream into a ChatResult.

        Returns the accumulated assistant message plus any parsed usage. A stream
        counts as complete when it ends with the [DONE] sentinel, a chunk carrying
        a ``finish_reason``, or a final usage-only chunk. Ending without any of
        those signals means the connection dropped mid-stream, even if some
        content was already received, so the caller can retry the whole step.
        """
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] | None = None
        saw_terminal = False
        finish_reason = ""
        is_ndjson = "application/x-ndjson" in resp.headers.get("Content-Type", "")
        for raw_line in resp:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                try:
                    resp.close()
                except Exception:
                    pass
                raise LLMError("CANCELLED")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("data:"):
                chunk = line[5:].strip()
            elif is_ndjson:
                chunk = line
            else:
                continue
            if chunk == "[DONE]":
                saw_terminal = True
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                parsed_usage = self._parse_usage(obj)
                if parsed_usage:
                    if usage is None:
                        usage = {}
                    usage.update(parsed_usage)
                pp = obj.get("prompt_progress")
                if isinstance(pp, dict) and on_progress:
                    try:
                        on_progress(pp)
                    except Exception:
                        pass
            choices = obj.get("choices") or [] if isinstance(obj, dict) else []
            if not choices:
                # llama.cpp sends a final usage-only chunk after the finish reason.
                if usage:
                    saw_terminal = True
                continue
            choice = choices[0] or {}
            if choice.get("finish_reason"):
                saw_terminal = True
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if "role" in delta:
                message["role"] = delta["role"]
            # Reasoning deltas are kept on the message for compatibility and as
            # a last-resort answer, but are never streamed as visible content.
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str):
                reasoning_parts.append(reasoning)
                if on_reasoning and reasoning:
                    on_reasoning(reasoning)
            content = delta.get("content")
            if isinstance(content, str):
                content_parts.append(content)
                if on_delta and content:
                    on_delta(content)
            elif isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "text":
                        part = str(p.get("text", ""))
                        content_parts.append(part)
                        if on_delta and part:
                            on_delta(part)
            # llama.cpp and some models emit reasoning/thinking deltas; do not surface as assistant content.
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                entry = tool_calls.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]
        # A stream that ends without [DONE], a finish_reason, or a final usage
        # chunk dropped mid-flight. Raise even when partial content was already
        # streamed so the caller retries the whole step instead of committing a
        # truncated answer.
        if not saw_terminal:
            raise LLMError(f"Connection lost: stream ended before completion at {url}")
        if content_parts:
            message["content"] = "".join(content_parts)
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls:
            message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        return ChatResult(
            message=message,
            raw={"streamed": True, "finish_reason": finish_reason},
            usage=usage,
        )

    def _chat_stream_once(self, payload: dict[str, Any], on_delta: Callable[[str], None] | None = None, on_reasoning: Callable[[str], None] | None = None, cancel_token: Any = None, on_progress: Callable[[dict[str, Any]], None] | None = None) -> ChatResult:
        url = self.base_url + "/chat/completions"
        payload = dict(payload)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        payload["return_progress"] = True
        data = json.dumps(payload).encode("utf-8")
        headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                content_type = resp.headers.get("Content-Type", "")
                if "text/event-stream" not in content_type and "application/x-ndjson" not in content_type:
                    body = resp.read().decode("utf-8", errors="replace")
                    if body.strip():
                        try:
                            return self._result_from_response(json.loads(body))
                        except Exception:
                            pass
                    raise LLMError("Streaming not supported by server response")
                return self._stream_sse(resp, url, on_delta, on_reasoning, cancel_token, on_progress)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise LLMError(f"HTTP {e.code} from {url}: {detail[:500]}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"Failed to connect to {url}: {e.reason}") from e
        except TimeoutError as e:
            raise LLMError(f"Request timed out: {url}") from e
        except (OSError, http.client.HTTPException) as e:
            raise LLMError(f"Connection lost while streaming from {url}: {e}") from e
