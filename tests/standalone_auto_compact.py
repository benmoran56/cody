from __future__ import annotations

import argparse
import re
import signal
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cody.agent import Agent
from cody.config import load_config
from cody.discovery import discover_server, is_unreachable_error
from cody.llm import LLMClient
from cody.ui.base import UIEvent


SUMMARY_MARKER = "Summarize the conversation for context compaction"
COMPACTED_MARKER = "Conversation summary (auto-compacted):"


class RecordingLLM(LLMClient):
    """Real LLM client that snapshots each outbound request for assertions."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any):
        messages = kwargs.get("messages") or []
        self.calls.append(
            {
                "model": kwargs.get("model"),
                "messages": [dict(m) for m in messages],
                "tools": bool(kwargs.get("tools")),
                "stream": bool(kwargs.get("stream")),
            }
        )
        return super().chat(**kwargs)


class NoTools:
    def specs(self) -> list[dict[str, Any]]:
        return []


def parse_args() -> argparse.Namespace:
    config = load_config()
    p = argparse.ArgumentParser(description="Standalone auto-compaction test against a live llama.cpp server")
    p.add_argument("--base-url", default=config.base_url, help="llama.cpp base URL (default: Cody config)")
    p.add_argument("--model", default=config.model, help="Model ID (default: Cody config or first model)")
    p.add_argument("--limit", type=int, default=4096, help="Artificial context limit for the test (default: 4096)")
    p.add_argument("--filler-pairs", type=int, default=40, help="Number of synthetic user/assistant pairs")
    p.add_argument("--no-stream", action="store_true", help="Use non-streaming chat for the final answer")
    p.add_argument("--timeout", type=int, default=180, help="Overall timeout in seconds (default: 180)")
    p.add_argument(
        "--use-server-limit",
        action="store_true",
        help="Use the server-reported context limit instead of --limit (much slower)",
    )
    args = p.parse_args()
    if args.limit < 1024:
        p.error("--limit must be >= 1024")
    if args.filler_pairs < 2:
        p.error("--filler-pairs must be >= 2")
    return args


def connect(args: argparse.Namespace) -> tuple[LLMClient, str]:
    llm = LLMClient(args.base_url)
    try:
        ids = llm.list_models()
    except Exception as e:
        if not is_unreachable_error(e):
            raise
        found = discover_server(args.base_url)
        if not found:
            raise RuntimeError(f"Server unreachable at {args.base_url} and discovery found no server") from e
        llm.base_url = found.base_url
        ids = llm.list_models()
        print(f"Discovered server: {found.base_url}")

    if not ids:
        raise RuntimeError(f"No models reported by {llm.base_url}")
    model = args.model.strip() if args.model else ids[0]
    if model not in ids:
        raise RuntimeError(f"Model {model!r} not found; available: {', '.join(ids)}")
    return llm, model


def build_messages(agent: Agent, threshold: int, pairs: int) -> list[dict[str, str]]:
    # Generate enough synthetic text to cross the threshold using Cody's own estimator.
    target_tokens = int(threshold * 1.25) + 1024
    total_chars = max(8_000, target_tokens * 4)
    per_message = max(256, total_chars // max(1, pairs))
    word = "alpha beta gamma delta epsilon "
    filler = (word * (per_message // len(word) + 1))[:per_message]

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a test assistant. Answer briefly and do not use tools."}
    ]
    for i in range(pairs):
        messages.append({"role": "user", "content": f"Synthetic chunk {i}: {filler}"})
        messages.append({"role": "assistant", "content": f"Recorded chunk {i}."})
    messages.append({"role": "user", "content": "Reply with the single word OK."})
    return messages


def has_system_containing(messages: list[dict[str, Any]], marker: str) -> bool:
    return any(
        m.get("role") == "system" and marker in str(m.get("content", ""))
        for m in messages
    )


def main() -> int:
    args = parse_args()
    alarm_supported = hasattr(signal, "SIGALRM")

    def on_timeout(_signum, _frame) -> None:
        raise TimeoutError(f"standalone auto-compaction test exceeded {args.timeout}s")

    if alarm_supported:
        signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(args.timeout)
    try:
        llm, model = connect(args)
        recording = RecordingLLM(base_url=llm.base_url, api_key=llm.api_key, timeout=llm.timeout)

        agent = Agent(
            llm=recording,
            tools=NoTools(),
            model=model,
            temperature=0.0,
            stream=not args.no_stream,
            context_limit=args.limit,
        )
        if args.use_server_limit:
            limit = agent.set_context_limit_from_models(llm.list_models_raw(), model)
            if not limit:
                raise RuntimeError(f"Could not determine context limit for model {model!r}")
            print(f"Using server-reported context limit: {limit}")

        limit = agent.context_limit
        reserve = max(2048, int(limit * 0.2))
        threshold = max(1024, limit - reserve)
        messages = build_messages(agent, threshold, args.filler_pairs)

        events: list[UIEvent] = []
        agent.on_event = events.append
        initial_len = len(messages)
        initial_tokens = agent._estimate_messages_tokens(messages)

        print(f"base_url={recording.base_url}", flush=True)
        print(f"model={model}", flush=True)
        print(f"limit={limit} threshold={threshold} initial_tokens≈{initial_tokens} messages={initial_len}", flush=True)
        result = agent.run(messages)

        compact_events = [
            e for e in events
            if e.type == "info" and str(e.data.get("message", "")).startswith("Compacted context:")
        ]
        if len(compact_events) != 1:
            raise AssertionError(f"expected exactly 1 compaction info event, got {len(compact_events)}")

        match = re.search(r"Compacted context: ~(\d+) -> ~(\d+) tokens", str(compact_events[0].data["message"]))
        if not match:
            raise AssertionError(f"unexpected compaction message: {compact_events[0].data['message']!r}")
        before, after = int(match.group(1)), int(match.group(2))

        checks: list[str] = []
        if initial_tokens < threshold:
            raise AssertionError(f"initial context {initial_tokens} did not cross threshold {threshold}")
        checks.append(f"initial context crossed threshold ({initial_tokens} >= {threshold})")

        status_hits = [
            e for e in events
            if e.type == "status" and "Compacting context..." in str(e.data.get("message", ""))
        ]
        if not status_hits:
            raise AssertionError("no 'Compacting context...' status event")
        checks.append("emitted Compacting context... status")

        if len(recording.calls) < 2:
            raise AssertionError(f"expected a summary call and a resumed chat call, got {len(recording.calls)}")
        if not has_system_containing(recording.calls[0]["messages"], SUMMARY_MARKER):
            raise AssertionError("first server request was not the compaction summary request")
        checks.append("first server request was the real summary request")

        if sum(has_system_containing(c["messages"], SUMMARY_MARKER) for c in recording.calls) != 1:
            raise AssertionError("summary request was sent more than once")
        checks.append("summary request sent exactly once")

        resumed = recording.calls[1]
        if not has_system_containing(resumed["messages"], COMPACTED_MARKER):
            raise AssertionError("resumed chat request did not include the compacted summary")
        if len(resumed["messages"]) >= initial_len:
            raise AssertionError(f"resumed request did not shrink ({initial_len} -> {len(resumed['messages'])})")
        checks.append(f"resumed request shrank ({initial_len} -> {len(resumed['messages'])} messages)")

        if after >= before:
            raise AssertionError(f"context did not shrink ({before} -> {after})")
        if after >= threshold:
            raise AssertionError(f"context after compaction still at/above threshold ({after} >= {threshold})")
        checks.append(f"token estimate dropped ({before} -> {after})")

        reset_usage = [
            e for e in events
            if e.type == "usage"
            and e.data.get("estimated") is True
            and e.data.get("streaming") is False
            and e.data.get("context_used") == after
        ]
        if not reset_usage:
            raise AssertionError("no usage event reported the reset post-compaction context")
        checks.append("stale server usage reset after compaction")

        if not result.text.strip():
            raise AssertionError("final answer was empty")
        checks.append(f"final answer received: {result.text.strip()[:80]!r}")

        print("\nAUTO-COMPACT SMOKE PASS")
        for check in checks:
            print(f"  - {check}")
        print(f"  - server calls: {len(recording.calls)}")
        return 0
    except Exception as e:
        print(f"\nAUTO-COMPACT SMOKE FAIL: {e}", file=sys.stderr, flush=True)
        return 1
    finally:
        if alarm_supported:
            signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
