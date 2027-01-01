"""Usage/token accounting: prompt-progress prefill, streaming rate,
        tool-schema overhead, and the live token estimate.

        Absorbs the former tests/test_agent_stream_perf.py.

Split out of the former tests/test_agent.py during the test-suite audit
(0.102.x). Shared doubles live in tests/test_agent.py.
"""
from pathlib import Path
from types import SimpleNamespace
from cody.agent import Agent
from cody.llm import ChatResult
from cody.tools import ToolRegistry
from cody.tools import Tool
from test_agent import (  # shared doubles, see that module's docstring
    FakeLLM,
    make_agent,
    StreamingLLM,
)


def test_prompt_progress_emits_prefill_usage(tmp_path: Path):
    # on_progress fires during prompt prefill and must emit a lightweight usage
    # event carrying both the actual prompt size (total) and the prompt
    # processing rate.
    llm = FakeLLM(
        [SimpleNamespace(role="assistant", content="hello", tool_calls=None)],
        prompt_progress={"total": 100, "cache": 0, "processed": 15, "time_ms": 120},
    )
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        stream=True,
        context_limit=8192,
        on_event=events.append,
    )
    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

    assert result.text == "hello"

    prefill_usage = [
        e for e in events
        if e.type == "usage"
        and e.data.get("streaming") is False
        and e.data.get("estimated") is True
        and e.data.get("prompt_tokens") is None
        and e.data.get("completion_tokens") is None
        and e.data.get("total_tokens") is None
    ]
    assert prefill_usage, "prompt_progress did not emit a prefill usage event"

    usage = prefill_usage[0]
    # context_used must equal the server-reported prompt size (total).
    assert usage.data["context_used"] == 100
    # context_limit is propagated from the agent.
    assert usage.data["context_limit"] == agent.context_limit
    # tok/s is the prompt-processing rate: processed / (time_ms / 1000).
    assert abs(usage.data["tok_s"] - 125.0) < 0.001


def test_prompt_progress_reports_prompt_processing_rate(tmp_path: Path):
    # llama.cpp's prompt_progress carries processed/cache/time_ms (there is no
    # n_outputs during prefill). tok/s is new tokens over elapsed time, matching
    # the server log's own "tokens per second".
    events = []
    agent = Agent(
        llm=FakeLLM(
            [SimpleNamespace(role="assistant", content="hello", tool_calls=None)],
            prompt_progress_events=[
                {"total": 100, "cache": 0, "processed": 15, "time_ms": 120},
                {"total": 100, "cache": 20, "processed": 50, "time_ms": 300},
                {"total": 100, "cache": 80, "processed": 90, "time_ms": 100},
            ],
        ),
        tools=ToolRegistry(tmp_path),
        model="test-model",
        stream=True,
        context_limit=8192,
        on_event=events.append,
    )
    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

    assert result.text == "hello"

    prefill_usage = [
        e for e in events
        if e.type == "usage"
        and e.data.get("streaming") is False
        and e.data.get("estimated") is True
        and e.data.get("prompt_tokens") is None
        and e.data.get("completion_tokens") is None
        and e.data.get("total_tokens") is None
    ]
    assert len(prefill_usage) == 3

    # context_used equals the prompt size (total), not prefill throughput.
    assert [u.data["context_used"] for u in prefill_usage] == [100, 100, 100]
    # (processed - cache) / (time_ms / 1000).
    assert abs(prefill_usage[0].data["tok_s"] - 125.0) < 0.001
    assert abs(prefill_usage[1].data["tok_s"] - 100.0) < 0.001
    assert abs(prefill_usage[2].data["tok_s"] - 100.0) < 0.001
    # No prefill usage event leaks the server's time_ms into its payload.
    for u in prefill_usage:
        assert "time_ms" not in u.data


def test_estimated_context_used_includes_tool_schema_overhead(tmp_path: Path):
    # When API usage is missing, the estimated context_used must include the
    # advertised tool-schema overhead so the context% does not read low for
    # tool-capable models. Server-reported usage already includes it, so the
    # estimate is only used as a fallback.
    agent = Agent(
        llm=FakeLLM(
            [SimpleNamespace(role="assistant", content="hello", tool_calls=None)],
            prompt_progress={"total": 100, "cache": 0, "processed": 15, "time_ms": 120},
        ),
        tools=ToolRegistry(tmp_path),
        model="test-model",
        stream=True,
        context_limit=8192,
        on_event=lambda e: None,
    )
    # Register a tool with a non-trivial schema so the overhead is measurable.
    agent.tools.register(
        Tool(
            name="big_tool",
            description="A tool with a long description and several parameters.",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "string", "description": "alpha"},
                    "b": {"type": "string", "description": "beta"},
                    "c": {"type": "string", "description": "gamma"},
                },
                "required": ["a", "b", "c"],
                "additionalProperties": False,
            },
            handler=lambda args: "ok",
        )
    )

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    usage = agent._build_usage(
        SimpleNamespace(
            message=SimpleNamespace(role="assistant", content="hello", tool_calls=None),
            raw={"streamed": True},
            usage=None,
            elapsed_s=0.0,
        ),
        messages,
    )
    assert usage["estimated"] is True

    # The estimate must exceed the raw message-token count by the tool-schema overhead.
    # (The completion is estimated from the full last message dict, so the raw message
    # estimate is a floor; the tool-schema overhead is added on top.)
    overhead = agent._tool_spec_tokens()
    assert overhead > 0
    assert usage["context_used"] >= agent._estimate_messages_tokens(messages) + overhead


def test_streaming_rate_measured_from_first_delta(tmp_path: Path, monkeypatch):
    # Generation tok/s must be measured from the first content delta, not from
    # the start of the step (which would include prompt processing).
    clock = {"t": 0.0}
    monkeypatch.setattr("cody.agent.time.monotonic", lambda: clock["t"])

    class DeltasLLM:
        def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None, on_stream_reset=None):
            for chunk in ("a", "b", "c", "d"):
                clock["t"] += 0.25
                if on_delta is not None:
                    on_delta(chunk)
            return ChatResult(
                message=SimpleNamespace(role="assistant", content="abcd", tool_calls=None),
                raw={"streamed": True},
                usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                elapsed_s=1.0,
            )

    events = []
    agent = Agent(
        llm=DeltasLLM(),
        tools=ToolRegistry(tmp_path),
        model="test-model",
        stream=True,
        context_limit=8192,
        on_event=events.append,
    )
    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

    assert result.text == "abcd"

    streaming = [e for e in events if e.type == "usage" and e.data.get("streaming") is True]
    assert len(streaming) == 4
    # No rate until the meter has at least ~0.5s of generation to measure.
    assert "tok_s" not in streaming[0].data
    assert "tok_s" not in streaming[1].data
    assert streaming[2].data.get("tok_s", 0.0) > 0.0
    assert streaming[3].data.get("tok_s", 0.0) > 0.0


def test_usage_events_are_throttled_but_deltas_are_not(tmp_path: Path):
    chunks = ["word"] * 200
    events = []
    agent = make_agent(tmp_path, StreamingLLM(chunks), events)

    agent.run([{"role": "user", "content": "go"}])

    deltas = [e for e in events if e.type == "assistant_delta"]
    usages = [e for e in events if e.type == "usage" and e.data.get("streaming")]
    assert len(deltas) == len(chunks)
    # Only the first sample (and possibly one later) should get through within
    # this very short burst.
    assert 1 <= len(usages) <= 3


def test_streaming_usage_tracks_completion_and_context(tmp_path: Path):
    chunks = ["abcd"] * 100
    events = []
    agent = make_agent(tmp_path, StreamingLLM(chunks), events)

    agent.run([{"role": "user", "content": "go"}])

    usages = [e for e in events if e.type == "usage" and e.data.get("streaming")]
    assert usages
    first = usages[0].data
    assert first["completion_tokens"] >= 1
    assert first["context_used"] >= first["completion_tokens"]


def test_tool_spec_tokens_are_cached_per_mode(tmp_path: Path):
    agent = make_agent(tmp_path, StreamingLLM([]))
    calls = []
    original = agent.tools.specs

    def counting():
        calls.append(1)
        return original()

    agent.tools.specs = counting
    first = agent._tool_spec_tokens()
    second = agent._tool_spec_tokens()
    assert first == second
    assert len(calls) == 1

    agent.tools.mode = "build" if agent.tools.mode != "build" else "plan"
    agent._tool_spec_tokens()
    assert len(calls) == 2


def test_message_token_estimate_is_additive(tmp_path: Path):
    agent = make_agent(tmp_path, StreamingLLM([]))
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "do the thing"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "file_read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "file body"},
    ]

    total = agent._estimate_messages_tokens(messages)
    assert total == sum(agent._estimate_messages_tokens([msg]) for msg in messages)
