from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from cody.agent import (
    EMPTY_RESPONSE_RETRY_PROMPT,
    MAX_EMPTY_RESPONSE_RETRIES,
    MAX_TEXT_CONTINUATIONS,
    MAX_TOOL_ARGS_RETRIES,
    TEXT_CONTINUATION_PROMPT,
    TOOL_ARGS_REPAIR_PROMPT,
    Agent,
)
from cody.llm import ChatResult
from cody.tools import Tool, ToolRegistry


class FakeLLM:
    def __init__(self, responses, prompt_progress=None, prompt_progress_events=None):
        self.responses = list(responses)
        self.prompt_progress = prompt_progress
        self.prompt_progress_events = prompt_progress_events
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        self.calls.append({"model": model, "messages": [dict(m) for m in messages], "tools": tools, "temperature": temperature, "max_tokens": max_tokens})
        # Simulate a server that reports prompt progress first, then a final
        # assistant message. Agent.run invokes on_progress for each
        # prompt_progress dict, which we replicate here. prompt_progress_events
        # lets a test feed several samples (e.g. growing processed/time_ms) to
        # exercise the live tok/s computation.
        if self.prompt_progress_events is not None:
            for pp in self.prompt_progress_events:
                if on_progress is not None:
                    on_progress(pp)
            return ChatResult(
                message=SimpleNamespace(role="assistant", content="hello", tool_calls=None),
                raw={"streamed": True},
                usage={"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
                elapsed_s=0.0,
            )
        if self.prompt_progress is not None:
            if on_progress is not None:
                on_progress(self.prompt_progress)
            return ChatResult(
                message=SimpleNamespace(role="assistant", content="hello", tool_calls=None),
                raw={"streamed": True},
                usage={"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
                elapsed_s=0.0,
            )
        if self.responses:
            return ChatResult(message=self.responses.pop(0), raw={"streamed": True}, usage=None, elapsed_s=0.0)
        return ChatResult(message=SimpleNamespace(role="assistant", content="done"), raw={"streamed": True}, usage=None, elapsed_s=0.0)


class ScriptedLLM:
    """LLM stub where each outcome is either a response message or an exception."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        self.calls.append({"model": model, "messages": list(messages), "max_tokens": max_tokens})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(message=outcome)


class ResultLLM:
    """LLM stub returning prebuilt results (message + raw finish reason)."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None, on_reasoning=None, on_stream_reset=None):
        self.calls.append([dict(m) for m in messages])
        return self.results.pop(0)


def _truncated_tool_args_error() -> RuntimeError:
    return RuntimeError(
        'HTTP 500 from http://localhost:8080/v1/chat/completions: '
        '{"error":{"message":"Failed to parse tool call arguments as JSON: '
        '[json.exception.parse_error.101] parse error at line 1, column 8364: '
        'syntax error while parsing value - invalid string: missing closing quote"}}'
    )


def test_agent_recovers_from_truncated_tool_args(tmp_path: Path):
    llm = ScriptedLLM([
        _truncated_tool_args_error(),
        SimpleNamespace(role="assistant", content="done", tool_calls=None),
    ])
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        on_event=events.append,
    )
    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "write a file"}])

    assert result.text == "done"
    assert len(llm.calls) == 2
    # The retry saw the repair nudge (with server reason), but it must not leak
    # into persisted history after the run recovers.
    retry_messages = llm.calls[1]["messages"]
    repair_msgs = [m for m in retry_messages if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)]
    assert len(repair_msgs) == 1
    assert "Server error:" in repair_msgs[0]["content"]
    assert "missing closing quote" in repair_msgs[0]["content"].lower()
    assert not any(
        m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)
        for m in result.messages
    )
    assert any(e.type == "info" and "truncated" in str(e.data.get("message", "")) for e in events)
    assert any(e.type == "status" and "Tool call truncated" in str(e.data.get("message", "")) for e in events)


def test_agent_recovers_after_multiple_truncated_tool_args(tmp_path: Path):
    # Recovery should survive more than the old 2-retry cap.
    outcomes = [_truncated_tool_args_error() for _ in range(MAX_TOOL_ARGS_RETRIES)]
    outcomes.append(SimpleNamespace(role="assistant", content="done", tool_calls=None))
    llm = ScriptedLLM(outcomes)
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "write a file"}])

    assert result.text == "done"
    assert len(llm.calls) == MAX_TOOL_ARGS_RETRIES + 1


def test_agent_caps_repeated_truncated_tool_args(tmp_path: Path):
    llm = ScriptedLLM([_truncated_tool_args_error() for _ in range(MAX_TOOL_ARGS_RETRIES + 1)])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "write a file"}]

    with pytest.raises(RuntimeError, match="truncated repeatedly.*smaller chunks"):
        agent.run(messages)

    assert len(llm.calls) == MAX_TOOL_ARGS_RETRIES + 1
    # Repair nudges are transient: they must not leak into history, where they
    # would bias the next user turn (and can survive auto-compaction).
    assert not any(
        m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)
        for m in messages
    )
    assert [m["role"] for m in messages] == ["system", "user"]


def test_agent_strips_repair_messages_after_recovery(tmp_path: Path):
    llm = ScriptedLLM([
        _truncated_tool_args_error(),
        SimpleNamespace(role="assistant", content="done", tool_calls=None),
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "write a file"}]

    result = agent.run(messages)

    assert result.text == "done"
    assert not any(
        m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)
        for m in messages
    )


def _tool_call_message(name: str, arguments: str, call_id: str = "call_1", content: str = "") -> SimpleNamespace:
    return SimpleNamespace(role="assistant", content=content, tool_calls=[{
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }])


def test_agent_does_not_persist_malformed_tool_call(tmp_path: Path):
    # A cut-off file_write call must never enter history: replaying it makes
    # llama.cpp reject every later request while parsing its arguments.
    bad = _tool_call_message("file_write", '{"path":"notes.md","content":"cut off')
    llm = ScriptedLLM([
        bad,
        SimpleNamespace(role="assistant", content="done", tool_calls=None),
    ])
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        on_event=events.append,
    )
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "write a file"}]

    result = agent.run(messages)

    assert result.text == "done"
    assert len(llm.calls) == 2
    assert not any(m.get("tool_calls") for m in messages)
    assert not any(m.get("role") == "tool" for m in messages)
    retry_messages = llm.calls[1]["messages"]
    assert not any(m.get("tool_calls") for m in retry_messages)
    assert any(
        m.get("role") == "user"
        and isinstance(m.get("content"), str)
        and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)
        for m in retry_messages
    )
    assert any(e.type == "status" and "Tool call truncated" in str(e.data.get("message", "")) for e in events)


def test_agent_retries_tool_call_that_hits_output_limit(tmp_path: Path):
    # A tool call can be syntactically valid yet cut off at the output cap.
    # finish_reason=length means "do not dispatch this, retry smaller".
    call = _tool_call_message("file_write", '{"path":"a.txt","content":"x"}')
    first = SimpleNamespace(message=call, raw={"finish_reason": "length"}, usage=None)
    done = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="done", tool_calls=None),
        raw={"finish_reason": "stop"},
        usage=None,
    )
    llm = ResultLLM([first, done])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "write a file"}]

    result = agent.run(messages)

    assert result.text == "done"
    assert len(llm.calls) == 2
    assert not any(m.get("tool_calls") for m in messages)
    assert not (tmp_path / "a.txt").exists()


def test_agent_sanitizes_malformed_tool_call_before_request(tmp_path: Path):
    # Simulate a session saved by the buggy build: an assistant tool call with
    # unterminated arguments plus the tool error that answered it.
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "write the chip"},
        {"role": "assistant", "content": "writing", "tool_calls": [{
            "id": "call_bad",
            "type": "function",
            "function": {"name": "file_write", "arguments": '{"path":"sid.py","content":"cut off'},
        }]},
        {"role": "tool", "tool_call_id": "call_bad", "name": "file_write", "content": "Error: invalid JSON arguments for file_write"},
        {"role": "user", "content": "try again"},
    ]
    llm = ScriptedLLM([SimpleNamespace(role="assistant", content="done", tool_calls=None)])
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        on_event=events.append,
    )

    result = agent.run(messages)

    assert result.text == "done"
    assert len(llm.calls) == 1
    sent = llm.calls[0]["messages"]
    assert not any(m.get("tool_calls") for m in sent)
    assert not any(m.get("role") == "tool" for m in sent)
    assert any(e.type == "info" and "malformed tool call" in str(e.data.get("message", "")) for e in events)
    # The current user turn is preserved.
    assert sent[-1]["content"] == "try again"


def test_sanitize_invalid_tool_calls_keeps_valid_calls():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "good",
            "type": "function",
            "function": {"name": "file_read", "arguments": '{"path":"a.py"}'},
        }]},
        {"role": "tool", "tool_call_id": "good", "content": "ok"},
        {"role": "assistant", "content": "writing", "tool_calls": [{
            "id": "bad",
            "type": "function",
            "function": {"name": "file_write", "arguments": '{"path":"b.py","content":"cut'},
        }]},
        {"role": "tool", "tool_call_id": "bad", "content": "Error: invalid JSON arguments"},
        {"role": "user", "content": "continue"},
    ]

    changed = Agent.sanitize_invalid_tool_calls(messages)

    assert changed is True
    assert [m.get("role") for m in messages] == ["system", "assistant", "tool", "user"]
    assert messages[1]["tool_calls"][0]["id"] == "good"
    assert messages[2]["tool_call_id"] == "good"


def test_mode_reminder_is_request_only(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(role="assistant", content="done", tool_calls=None)])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path, mode="build"), model="test-model")
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    stored_user = messages[-1]

    agent.run(messages, mode_reminder="[Current mode: BUILD. Ignore earlier mode statements.]")

    sent = llm.calls[0]["messages"]
    assert sent[-1]["role"] == "user"
    assert sent[-1]["content"].endswith("[Current mode: BUILD. Ignore earlier mode statements.]")
    # The stored transcript must stay clean so the reminder never persists.
    assert stored_user["content"] == "hi"
    assert all("Ignore earlier mode statements" not in str(m.get("content")) for m in messages)


def test_mode_reminder_targets_latest_user_message(tmp_path: Path):
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "content": "result", "tool_call_id": "t1"},
        {"role": "user", "content": "latest"},
        {"role": "assistant", "content": "", "tool_calls": []},
    ]

    agent = Agent(llm=FakeLLM([]), tools=ToolRegistry(tmp_path), model="test-model")
    out = agent._request_messages(messages, "[Current mode: PLAN]")

    assert out[1]["content"] == "first"
    assert out[4]["content"] == "latest\n\n[Current mode: PLAN]"
    assert out[5] is messages[5]
    assert messages[4]["content"] == "latest"


def test_agent_without_user_message_ignores_mode_reminder(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(role="assistant", content="done", tool_calls=None)])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")
    messages = [{"role": "system", "content": "sys"}]
    snapshot = [dict(m) for m in messages]

    agent.run(messages, mode_reminder="[Current mode: BUILD]")

    assert llm.calls[0]["messages"] == snapshot


def _empty_msg() -> SimpleNamespace:
    return SimpleNamespace(role="assistant", content="", tool_calls=None)


def test_agent_retries_empty_response(tmp_path: Path):
    # A step with no content and no tool calls should be retried once with a
    # nudge instead of ending the run as "(no text response)".
    llm = FakeLLM([
        _empty_msg(),
        SimpleNamespace(role="assistant", content="done", tool_calls=None),
    ])
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        context_limit=8192,
        on_event=events.append,
    )

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    result = agent.run(messages)

    assert result.text == "done"
    assert len(llm.calls) == 2
    # The retry saw the nudge, but it is transient and must not leak into
    # persisted history or bias later turns.
    retry_messages = llm.calls[1]["messages"]
    assert any(
        m.get("role") == "user" and m.get("content") == EMPTY_RESPONSE_RETRY_PROMPT
        for m in retry_messages
    )
    assert not any(
        m.get("role") == "user" and m.get("content") == EMPTY_RESPONSE_RETRY_PROMPT
        for m in messages
    )
    assert not any(
        m.get("role") == "assistant" and not str(m.get("content") or "").strip()
        for m in messages
    )
    assert any(e.type == "info" and "no text" in str(e.data.get("message", "")) for e in events)
    # The retry gets a larger output budget so the model has room to answer.
    assert llm.calls[1]["max_tokens"] > llm.calls[0]["max_tokens"]


def test_agent_gives_up_after_empty_retries(tmp_path: Path):
    llm = FakeLLM([_empty_msg() for _ in range(1 + MAX_EMPTY_RESPONSE_RETRIES)])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    result = agent.run(messages)

    assert result.text == ""
    assert len(llm.calls) == 1 + MAX_EMPTY_RESPONSE_RETRIES
    # The abandoned empty assistant turn must not be persisted, otherwise it
    # biases the next request toward another empty response. The retry nudge is
    # transient too and must not leak into history.
    assert not any(
        m.get("role") == "assistant" and not str(m.get("content") or "").strip()
        for m in messages
    )
    assert not any(
        m.get("role") == "user" and m.get("content") == EMPTY_RESPONSE_RETRY_PROMPT
        for m in messages
    )
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "hi"


def test_agent_empty_retry_streak_resets_after_tool_progress(tmp_path: Path):
    # A long agentic run can hit more than one isolated empty response. A tool
    # call is progress, so the next empty turn deserves its own nudge instead of
    # ending the run because an earlier retry in the same run was consumed.
    tool_call_msg = SimpleNamespace(
        role="assistant",
        content="checking",
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                type="function",
                function=SimpleNamespace(
                    name="file_write",
                    arguments='{"path":"a.txt","content":"hi"}',
                ),
            )
        ],
    )
    llm = FakeLLM([
        _empty_msg(),
        tool_call_msg,
        _empty_msg(),
        SimpleNamespace(role="assistant", content="done", tool_calls=None),
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    result = agent.run(messages)

    assert result.text == "done"
    assert len(llm.calls) == 4
    assert (tmp_path / "a.txt").read_text() == "hi"
    # Two separate nudges were issued, one per empty streak, but each was
    # stripped once progress/resolution made it stale.
    assert any(
        m.get("content") == EMPTY_RESPONSE_RETRY_PROMPT for m in llm.calls[1]["messages"]
    )
    assert any(
        m.get("content") == EMPTY_RESPONSE_RETRY_PROMPT for m in llm.calls[3]["messages"]
    )
    assert not any(
        m.get("role") == "user" and m.get("content") == EMPTY_RESPONSE_RETRY_PROMPT
        for m in messages
    )


def test_agent_uses_reasoning_after_empty_retry(tmp_path: Path):
    # Reasoning-only responses are retried first; if the retry is still empty,
    # the reasoning is the only usable answer and must not be lost as
    # "(no text response)".
    reasoning_msg = SimpleNamespace(
        role="assistant",
        content="",
        reasoning_content="reasoned answer",
        tool_calls=None,
    )
    llm = FakeLLM([reasoning_msg, reasoning_msg])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

    assert result.text == "reasoned answer"
    assert len(llm.calls) == 2
    assert result.messages[-1]["role"] == "assistant"
    assert result.messages[-1]["content"] == "reasoned answer"


def test_agent_retries_output_limit_empty_response(tmp_path: Path):
    class LimitLLM:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                return ChatResult(
                    message=SimpleNamespace(role="assistant", content="", tool_calls=None),
                    raw={"streamed": True, "finish_reason": "length"},
                    usage=None,
                    elapsed_s=0.0,
                )
            return ChatResult(
                message=SimpleNamespace(role="assistant", content="recovered", tool_calls=None),
                raw={"streamed": True, "finish_reason": "stop"},
                usage=None,
                elapsed_s=0.0,
            )

    llm = LimitLLM()
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        context_limit=8192,
        on_event=events.append,
    )

    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

    assert result.text == "recovered"
    assert len(llm.calls) == 2
    assert llm.calls[1]["max_tokens"] > llm.calls[0]["max_tokens"]
    assert any("output limit" in str(e.data.get("message", "")).lower() for e in events)


def test_agent_empty_retry_counter_resets(tmp_path: Path):
    llm = FakeLLM([
        _empty_msg(),
        SimpleNamespace(role="assistant", content="first", tool_calls=None),
        _empty_msg(),
        SimpleNamespace(role="assistant", content="second", tool_calls=None),
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    first = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "a"}])
    second = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "b"}])

    assert first.text == "first"
    assert second.text == "second"
    assert len(llm.calls) == 4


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


def test_agent_tool_loop(tmp_path: Path):
    tool_call_msg = SimpleNamespace(
        role="assistant",
        content=None,
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                type="function",
                function=SimpleNamespace(name="file_write", arguments='{"path":"a.txt","content":"hi"}'),
            )
        ],
    )
    final_msg = SimpleNamespace(role="assistant", content="done", tool_calls=None)

    llm = FakeLLM([tool_call_msg, final_msg])
    tools = ToolRegistry(cwd=tmp_path)
    agent = Agent(llm=llm, tools=tools, model="test-model")

    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "make file"}])

    assert result.text == "done"
    assert (tmp_path / "a.txt").read_text() == "hi"
    assert len(result.messages) == 5
    assert result.messages[3]["role"] == "tool"
    assert result.messages[3]["name"] == "file_write"


def test_max_output_tokens_uses_output_size_percent():
    agent = Agent(
        llm=FakeLLM([]),
        tools=ToolRegistry(Path('.')),
        model="test-model",
        context_limit=8192,
    )

    assert agent.max_output_tokens == 983

    agent.output_size_percent = 25
    assert agent.max_output_tokens == 2048

    agent.output_size_percent = 0
    assert agent.max_output_tokens is None

    agent.output_size_percent = 12
    agent.context_limit = 0
    assert agent.max_output_tokens is None


def test_context_cap_lowers_server_reported_limit(tmp_path: Path):
    events = []
    agent = Agent(
        llm=FakeLLM([]),
        tools=ToolRegistry(tmp_path),
        model="test-model",
        context_cap=196_608,
        on_event=events.append,
    )

    limit = agent.set_context_limit_from_models(
        [{"id": "test-model", "meta": {"n_ctx": 262_144}}], "test-model"
    )

    assert limit == 262_144
    assert agent.context_limit == 196_608
    cap_events = [
        e for e in events
        if e.type == "info" and "Capping context at 196608" in e.data.get("message", "")
    ]
    assert len(cap_events) == 1
    # The notice is one-shot: re-discovery of the same larger limit stays quiet.
    agent.set_context_limit_from_models([{"id": "test-model", "meta": {"n_ctx": 262_144}}], "test-model")
    cap_events = [
        e for e in events
        if e.type == "info" and "Capping context at 196608" in e.data.get("message", "")
    ]
    assert len(cap_events) == 1


def test_context_cap_lets_smaller_server_limit_win(tmp_path: Path):
    agent = Agent(
        llm=FakeLLM([]),
        tools=ToolRegistry(tmp_path),
        model="test-model",
        context_cap=196_608,
    )

    agent.set_context_limit_from_models([{"id": "test-model", "meta": {"n_ctx": 32_768}}], "test-model")

    assert agent.context_limit == 32_768


def test_context_cap_zero_is_uncapped(tmp_path: Path):
    agent = Agent(
        llm=FakeLLM([]),
        tools=ToolRegistry(tmp_path),
        model="test-model",
    )

    agent.set_context_limit_from_models([{"id": "test-model", "meta": {"n_ctx": 262_144}}], "test-model")

    assert agent.context_limit == 262_144


def test_set_context_cap_recaps_current_limit():
    agent = Agent(
        llm=FakeLLM([]),
        tools=ToolRegistry(Path(".")),
        model="test-model",
        context_limit=262_144,
    )

    agent.set_context_cap(196_608)

    assert agent.context_limit == 196_608


def test_context_cap_applied_at_construction_and_output_budget():
    agent = Agent(
        llm=FakeLLM([]),
        tools=ToolRegistry(Path(".")),
        model="test-model",
        context_limit=262_144,
        context_cap=196_608,
    )

    assert agent.context_limit == 196_608
    assert agent.max_output_tokens == 196_608 * 12 // 100


def test_run_sends_max_tokens_from_context_limit(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(role="assistant", content="done", tool_calls=None)])
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="test-model",
        context_limit=8192,
    )

    agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

    assert llm.calls[0]["max_tokens"] == 983


def test_cancel_mid_tool_batch_leaves_matching_tool_results():
    from cody.runtime.cancel import CancelToken

    class CancellingTools:
        def __init__(self):
            self.cancel_token = None
            self.calls = []

        def specs(self):
            return []

        def dispatch(self, name, arguments):
            self.calls.append(name)
            if len(self.calls) == 2:
                self.cancel_token.cancel()
            return f"ok {name}"

    def tool_call(index):
        return SimpleNamespace(
            id=f"c{index}",
            type="function",
            function=SimpleNamespace(name=f"tool{index}", arguments="{}"),
        )

    assistant = SimpleNamespace(
        role="assistant",
        content=None,
        tool_calls=[tool_call(1), tool_call(2), tool_call(3)],
    )
    llm = FakeLLM([assistant])
    tools = CancellingTools()
    agent = Agent(llm=llm, tools=tools, model="m")

    result = agent.run(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        cancel_token=CancelToken(),
    )

    assert result.cancelled is True
    call_ids = [call["id"] for call in result.messages[2]["tool_calls"]]
    result_ids = [msg["tool_call_id"] for msg in result.messages if msg.get("role") == "tool"]
    # Every advertised tool call must have a matching tool result, even when
    # cancellation interrupts the batch after the second dispatch.
    assert result_ids == call_ids
    assert tools.calls == ["tool1", "tool2"]
# --- truncated-text continuation -------------------------------------------------------


def _length_result(text):
    return SimpleNamespace(
        message=SimpleNamespace(role="assistant", content=text, tool_calls=None),
        raw={"finish_reason": "length"},
        usage=None,
    )


def _stop_result(text):
    return SimpleNamespace(
        message=SimpleNamespace(role="assistant", content=text, tool_calls=None),
        raw={"finish_reason": "stop"},
        usage=None,
    )


def test_agent_continues_truncated_text_answer(tmp_path: Path):
    # A text answer cut off by the output cap must continue instead of ending
    # the run with a half sentence.
    llm = ResultLLM([_length_result("The bug is in"), _stop_result(" agent.py line 42.")])
    events = []
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model", on_event=events.append)

    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "explain"}])

    assert result.text == "The bug is in agent.py line 42."
    assert len(llm.calls) == 2
    # The continuation request saw the partial answer plus the nudge.
    second_call = llm.calls[1]
    assert second_call[-1] == {"role": "user", "content": TEXT_CONTINUATION_PROMPT}
    # One clean merged assistant turn; no chunk turns or nudges persist.
    assistants = [m for m in result.messages if m.get("role") == "assistant"]
    assert len(assistants) == 1
    assert assistants[0]["content"] == "The bug is in agent.py line 42."
    assert not any(
        m.get("role") == "user" and m.get("content") == TEXT_CONTINUATION_PROMPT
        for m in result.messages
    )
    # The user saw the continuation status and one final message.
    statuses = [e.data.get("message", "") for e in events if e.type == "status"]
    assert any("continuing" in s.lower() for s in statuses)
    messages_events = [e for e in events if e.type == "assistant_message"]
    assert len(messages_events) == 1
    assert messages_events[0].data["text"] == "The bug is in agent.py line 42."


def test_agent_text_continuation_budget_exhausted(tmp_path: Path):
    # An always-truncating answer must terminate after the bounded budget
    # instead of looping forever, and report the incompleteness.
    llm = ResultLLM([_length_result("chunk") for _ in range(MAX_TEXT_CONTINUATIONS + 1)])
    events = []
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model", on_event=events.append)

    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}])

    assert len(llm.calls) == MAX_TEXT_CONTINUATIONS + 1
    assert result.text == "chunk" * (MAX_TEXT_CONTINUATIONS + 1)
    assistants = [m for m in result.messages if m.get("role") == "assistant"]
    assert len(assistants) == 1
    assert not any(m.get("content") == TEXT_CONTINUATION_PROMPT for m in result.messages)
    infos = [e.data.get("message", "") for e in events if e.type == "info"]
    assert any("could not be continued" in m for m in infos)


def test_agent_continuation_cancel_leaves_no_nudge(tmp_path: Path):
    # Cancelling between chunks must not leave the continuation nudge behind.
    from cody.runtime.cancel import CancelToken

    class CancellingLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            if self.calls == 2:
                kwargs["cancel_token"].cancel()
                raise RuntimeError("CANCELLED by user")
            return _length_result("partial")

    llm = CancellingLLM()
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    result = agent.run(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
        cancel_token=CancelToken(),
    )

    assert result.cancelled is True
    assert not any(
        m.get("role") == "user" and m.get("content") == TEXT_CONTINUATION_PROMPT
        for m in result.messages
    )


def test_image_read_tool_call_attaches_image_on_next_request(tmp_path: Path):
    """Real flow: the model calls image_read, then the next request carries it."""
    import json as _json

    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")

    # Step 1: model calls image_read. Step 2: model produces the final answer.
    call = _tool_call_message("image_read", _json.dumps({"path": "photo.png"}), call_id="c1")
    llm = ScriptedLLM([
        call,
        SimpleNamespace(role="assistant", content="it's a cat", tool_calls=None),
    ])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "what is this?"}]

    agent.run(messages)

    # The second request (after the tool result) must carry the image part.
    assert len(llm.calls) == 2
    sent = llm.calls[1]["messages"]
    # The image attaches to the latest user turn (the request-only view).
    image_msgs = [m for m in sent if isinstance(m.get("content"), list)]
    assert image_msgs, "expected a parts-array message carrying the image"
    types = [p["type"] for p in image_msgs[0]["content"]]
    assert "image_url" in types
    img = next(p for p in image_msgs[0]["content"] if p["type"] == "image_url")
    assert img["image_url"]["url"].startswith("data:image/png;base64,")
    # Stored transcript stays clean (string content, no base64 anywhere).
    # The original user turn (index 1) must remain a plain string.
    assert messages[1]["content"] == "what is this?"
    assert not any("base64" in str(m.get("content", "")) for m in messages)


def test_request_messages_text_only_unchanged_by_images(tmp_path: Path):
    """No pending image => content stays a plain string (no regression)."""
    reg = ToolRegistry(tmp_path, mode="build")
    llm = FakeLLM([SimpleNamespace(role="assistant", content="done", tool_calls=None)])
    agent = Agent(llm=llm, tools=reg, model="test-model")
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    agent.run(messages, mode_reminder="[Current mode: BUILD]")

    sent = llm.calls[0]["messages"]
    assert isinstance(sent[-1]["content"], str)
    assert sent[-1]["content"].endswith("[Current mode: BUILD]")


def test_pending_image_cleared_between_runs(tmp_path: Path):
    """An image attached in one run does not leak into the next turn."""
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")

    llm = FakeLLM([
        SimpleNamespace(role="assistant", content="done", tool_calls=None),
        SimpleNamespace(role="assistant", content="done2", tool_calls=None),
    ])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True)

    # Turn 1: attach an image via the tool, then run.
    reg.dispatch("image_read", {"path": "photo.png"})
    assert reg.pending_images
    agent.run([{"role": "user", "content": "look"}])
    # run() clears the slate at the start of each turn.
    assert reg.pending_images == []

    # Turn 2: no image attached => plain string content.
    agent.run([{"role": "user", "content": "again"}])
    sent = llm.calls[1]["messages"]
    assert isinstance(sent[-1]["content"], str)


def test_attach_time_mmproj_hint_emitted_once(tmp_path: Path):
    """First successful attach emits a one-time mmproj hint (transcript)."""
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")
    reg.dispatch("image_read", {"path": "photo.png"})

    events = []
    llm = FakeLLM([])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True, on_event=events.append)
    assert agent._pending_image_uri() is not None
    hints = [e for e in events if e.type == "info" and "mmproj" in str(e.data.get("message", ""))]
    assert len(hints) == 1, "expected exactly one mmproj hint"

    # A second attach in the same turn does not re-emit it.
    assert agent._pending_image_uri() is not None
    hints = [e for e in events if e.type == "info" and "mmproj" in str(e.data.get("message", ""))]
    assert len(hints) == 1, "mmproj hint must be emitted only once per run"


def test_subagent_child_gets_vision_settings(tmp_path: Path):
    """The child agent inherits the parent's vision capability."""
    from cody.subagents import SubagentRunner

    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")
    llm = FakeLLM([])
    parent = Agent(
        llm=llm,
        tools=reg,
        model="test-model",
        vision_supported=True,
    )
    runner = SubagentRunner(parent, emit=lambda e: None, cwd=tmp_path)
    assert runner._vision_supported() is True


def _spec_names(specs):
    return [s["function"]["name"] for s in specs]


def test_image_read_not_advertised_when_vision_unknown(tmp_path: Path):
    """vision_supported=None hides image_read from the advertised specs."""
    reg = ToolRegistry(tmp_path, mode="build")
    llm = FakeLLM([])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=None)
    assert "image_read" not in _spec_names(agent._advertised_tools())


def test_image_read_advertised_when_vision_supported(tmp_path: Path):
    """vision_supported=True keeps image_read advertised."""
    reg = ToolRegistry(tmp_path, mode="build")
    llm = FakeLLM([])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True)
    assert "image_read" in _spec_names(agent._advertised_tools())


def test_image_read_dispatch_refused_when_vision_not_supported(tmp_path: Path):
    """A stale image_read call on a non-vision agent is refused at dispatch."""
    reg = ToolRegistry(tmp_path, mode="build")
    llm = FakeLLM([])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=False)
    result = agent._handle_tool_call(
        {
            "id": "call1",
            "function": {
                "name": "image_read",
                "arguments": json.dumps({"path": "photo.png"}),
            },
        }
    )
    assert "unavailable" in result["content"]
    assert result["role"] == "tool"


def test_missing_image_file_warns_and_skips(tmp_path: Path):
    """A pending image whose file vanished is skipped with a warning."""
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")
    reg.dispatch("image_read", {"path": "photo.png"})
    # Remove the file after the tool recorded the reference.
    (tmp_path / "photo.png").unlink()

    events = []
    llm = FakeLLM([])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True, on_event=events.append)
    assert agent._pending_image_uri() is None  # skipped, no URI
    warns = [e for e in events if e.type == "info" and "not sent" in str(e.data.get("message", ""))]
    assert warns, "expected a missing-image warning"


def test_image_read_tool_result_says_image_is_in_context(tmp_path: Path):
    """The tool result tells the model the image is already in its context."""
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")
    content = reg.dispatch("image_read", {"path": "photo.png"})
    assert "in your context now" in content
    assert "will be sent to the model with your next response" not in content


def test_pixel_arrival_warning_when_server_drops_image(tmp_path: Path):
    """A request carrying image parts but no token jump warns (silent drop)."""
    import json as _json

    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")

    call = _tool_call_message("image_read", _json.dumps({"path": "photo.png"}), call_id="c1")
    # ResultLLM lets us control the usage the "server" reports. Step 1: the
    # image_read tool call. Step 2: the final answer, with a prompt_tokens
    # count that did NOT jump for the image (server dropped it). Step 3: the
    # A/B probe's text-only twin — identical count, proving the image
    # contributed nothing to the server's prompt.
    drop = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="done", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        elapsed_s=0.0,
    )
    twin = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="twin", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        elapsed_s=0.0,
    )
    llm = ResultLLM([
        SimpleNamespace(message=call),
        drop,
        twin,
    ])
    events = []
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True, on_event=events.append)
    agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "look"}])

    warns = [e for e in events if e.type == "warning" and "dropped the image" in str(e.data.get("message", ""))]
    assert warns, "expected a pixel-arrival warning when the server drops the image"


def test_no_pixel_arrival_warning_when_server_accounts_for_image(tmp_path: Path):
    """A request carrying image parts WITH a token jump does not warn."""
    import json as _json

    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")

    call = _tool_call_message("image_read", _json.dumps({"path": "photo.png"}), call_id="c1")
    # Step 2 reports a prompt_tokens count that DID jump for the image; the
    # A/B probe's text-only twin reports the lower count without the image,
    # so the delta proves the server accounted for it.
    sees = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="done", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005},
        elapsed_s=0.0,
    )
    twin = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="twin", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
        elapsed_s=0.0,
    )
    llm = ResultLLM([
        SimpleNamespace(message=call),
        sees,
        twin,
    ])
    events = []
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True, on_event=events.append)
    agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "look"}])

    warns = [e for e in events if e.type == "warning" and "dropped the image" in str(e.data.get("message", ""))]
    assert not warns, "no warning expected when the server accounts for the image"
    # The passing probe should emit an info confirmation.
    passed = [e for e in events if e.type == "info" and "vision check passed" in str(e.data.get("message", ""))]
    assert passed, "expected a vision-check-passed info event"


def test_strip_image_parts_removes_only_image_parts():
    from cody.agent import _strip_image_parts

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
        ]},
        {"role": "assistant", "content": "plain text turn"},
    ]
    stripped = _strip_image_parts(msgs)
    assert stripped is not None
    # The image part is gone; the text part survives as a plain string.
    assert stripped[1]["content"] == "describe"
    # Non-image messages pass through untouched.
    assert stripped[0] == msgs[0]
    assert stripped[2] == msgs[2]


def test_strip_image_parts_returns_none_when_no_images():
    from cody.agent import _strip_image_parts

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "no images here"},
    ]
    assert _strip_image_parts(msgs) is None


def test_probe_does_not_disturb_context_accounting(tmp_path: Path):
    """The A/B probe must not overwrite last_usage with the twin's numbers."""
    import json as _json

    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")

    call = _tool_call_message("image_read", _json.dumps({"path": "photo.png"}), call_id="c1")
    sees = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="done", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005},
        elapsed_s=0.0,
    )
    twin = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="twin", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
        elapsed_s=0.0,
    )
    llm = ResultLLM([SimpleNamespace(message=call), sees, twin])
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True)
    agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "look"}])

    # last_usage must reflect the real image-carrying request, not the twin.
    assert agent.last_usage is not None
    assert agent.last_usage["prompt_tokens"] == 5000
    # The probe recorded both counts for diagnostics.
    assert agent._image_probe_full == 5000
    assert agent._image_probe_text == 100


def test_probe_runs_only_once_per_run(tmp_path: Path):
    """Multiple image-carrying steps must not re-probe (one extra call total)."""
    import json as _json

    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30)
    reg = ToolRegistry(tmp_path, mode="build")

    call1 = _tool_call_message("image_read", _json.dumps({"path": "photo.png"}), call_id="c1")
    # A raw tool-call dict (not a message) for nesting inside tool_calls.
    call2 = {"id": "c2", "type": "function", "function": {
        "name": "image_read", "arguments": _json.dumps({"path": "photo.png"})}}
    first = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="ok", tool_calls=[call2]),
        raw={"streamed": True},
        usage={"prompt_tokens": 5000, "completion_tokens": 5, "total_tokens": 5005},
        elapsed_s=0.0,
    )
    second = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="done", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 6000, "completion_tokens": 5, "total_tokens": 6005},
        elapsed_s=0.0,
    )
    twin = SimpleNamespace(
        message=SimpleNamespace(role="assistant", content="twin", tool_calls=None),
        raw={"streamed": True},
        usage={"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
        elapsed_s=0.0,
    )
    # Queue order matters: the probe consumes the next queued result, so the
    # twin must sit where the probe will reach it (after step 2's response,
    # before step 3's).
    llm = ResultLLM([SimpleNamespace(message=call1), first, twin, second])
    events = []
    agent = Agent(llm=llm, tools=reg, model="test-model", vision_supported=True, on_event=events.append)
    agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "look"}])

    # Flow: step 1 issues the first image_read (no image in the request yet —
    # pending_images is only populated by the tool dispatch), step 2 carries
    # the image and triggers the A/B probe (1 twin call), step 3 answers.
    # Despite two image-carrying steps, the probe runs exactly once.
    assert len(llm.calls) == 4
    # The probe twin is the request whose content has no image_url parts.
    twin_calls = [c for c in llm.calls if not any(
        isinstance(m.get("content"), list) for m in c)]
    assert len(twin_calls) >= 1, "a text-only twin request must have been made"
    passed = [e for e in events if e.type == "info" and "vision check passed" in str(e.data.get("message", ""))]
    assert len(passed) == 1, "the passing check must be emitted exactly once"


def test_tool_call_arguments_whitespace_only_is_invalid():
    tc = {"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": "   "}}
    assert Agent._tool_call_arguments_valid(tc) is False


def test_sanitize_invalid_tool_calls_removes_whitespace_arguments():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "bad", "type": "function",
            "function": {"name": "run_shell", "arguments": "   "},
        }]},
        {"role": "tool", "tool_call_id": "bad", "name": "run_shell", "content": "oops"},
        {"role": "user", "content": "continue"},
    ]

    changed = Agent.sanitize_invalid_tool_calls(messages)

    assert changed is True
    assert [m.get("role") for m in messages] == ["system", "user"]


def test_step_capped_run_sanitizes_transient_nudges(tmp_path: Path):
    # Force step cap immediately; leftover transient nudges must not leak.
    agent = Agent(llm=FakeLLM([]), tools=ToolRegistry(tmp_path), model="test-model")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "user", "content": TOOL_ARGS_REPAIR_PROMPT + "\n\nServer error: missing closing quote"},
    ]

    result = agent.run(messages, max_steps=0)

    assert result.step_capped is True
    assert not any(
        m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)
        for m in messages
    )
# ---------------------------------------------------------------------------
# Batch 2 (test audit): step-cap mid-run, run() cancellation entry points,
# and non-streaming usage accounting.
# ---------------------------------------------------------------------------


def _tool_call_response(name: str, arguments: str = "{}") -> SimpleNamespace:
    return SimpleNamespace(
        role="assistant",
        content=None,
        reasoning_content=None,
        tool_calls=[{
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }],
        finish_reason="tool_calls",
        usage=None,
        timings=None,
    )


def test_step_cap_during_tool_loop_keeps_history_consistent(tmp_path: Path):
    """A cap that lands mid-run (after real work) still yields a valid result.

    max_steps=0 caps before any step; this caps AFTER a tool call has run, so
    the retained history ends on a tool result and the step_capped flag is set.
    """
    reg = ToolRegistry(tmp_path, mode="build")
    llm = FakeLLM([
        _tool_call_response("file_write", '{"path": "a.txt", "content": "hi"}'),
        SimpleNamespace(role="assistant", content="done", tool_calls=None,
                        reasoning_content=None, finish_reason="stop",
                        usage=None, timings=None),
    ])
    agent = Agent(llm=llm, tools=reg, model="test-model")

    result = agent.run([{"role": "user", "content": "write it"}], max_steps=1)

    assert result.step_capped is True
    # The tool actually ran before the cap landed.
    assert (tmp_path / "a.txt").exists()
    # History is well-formed: the assistant tool_call is answered by a tool result.
    roles = [m["role"] for m in result.messages]
    assert "tool" in roles
    call_ids = {tc["id"] for m in result.messages if m.get("tool_calls")
                for tc in m["tool_calls"]}
    result_ids = {m["tool_call_id"] for m in result.messages if m["role"] == "tool"}
    assert call_ids <= result_ids, "every tool_call must have a matching result"
    # Only one request was made — the cap stopped the loop after step 1.
    assert len(llm.calls) == 1


def test_run_with_pre_cancelled_token_skips_llm(tmp_path: Path):
    """A token cancelled before run() starts never reaches the LLM.

    The contract is AgentResult(cancelled=True), not a raised AgentCancelled:
    the agent swallows cancellation and reports it, so the CLI/TUI can render a
    normal (empty) turn instead of unwinding through an exception.
    """
    from cody.runtime.cancel import CancelToken

    token = CancelToken()
    token.cancel()
    llm = RecordingLLM()
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    result = agent.run([{"role": "user", "content": "hi"}], cancel_token=token)

    assert result.cancelled is True
    assert result.text == ""
    assert llm.calls == 0, "a pre-cancelled run must not contact the LLM"


class RecordingLLM:
    """Counts calls and returns a fixed assistant message with server usage.

    Timings travel inside the usage dict (llm.ChatResult has no timings field),
    matching how the agent reads them (agent.py: usage.get("timings")).
    """

    def __init__(self, usage=None, timings=None, content: str = "done"):
        self.calls = 0
        self.usage = usage
        self.timings = timings
        self.content = content

    def chat(self, **kwargs):
        self.calls += 1
        usage = dict(self.usage) if self.usage else None
        if usage is not None and self.timings is not None:
            usage["timings"] = self.timings
        return ChatResult(
            message=SimpleNamespace(
                role="assistant", content=self.content, tool_calls=None,
                reasoning_content=None, finish_reason="stop",
            ),
            raw={"streamed": False},
            usage=usage,
            elapsed_s=1.0,
        )


def test_run_returns_cancelled_result_when_llm_raises_cancelled(tmp_path: Path):
    """AgentCancelled from the LLM layer becomes a cancelled AgentResult.

    run() catches AgentCancelled even when no cancel_token was supplied (a
    cancelled stream still has to end the run cleanly rather than surface as a
    server error to retry).
    """
    from cody.runtime.cancel import AgentCancelled

    class CancelledLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            raise AgentCancelled("Run cancelled")

    llm = CancelledLLM()
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")

    result = agent.run([{"role": "user", "content": "hi"}])

    assert result.cancelled is True
    assert result.text == ""
    assert llm.calls == 1, "cancellation must not trigger a retry loop"


def test_run_sanitizes_transient_nudges_on_cancellation(tmp_path: Path):
    """Cancellation still strips transient repair nudges from history."""
    from cody.runtime.cancel import AgentCancelled, CancelToken

    class CancelledLLM:
        def chat(self, **kwargs):
            raise AgentCancelled("Run cancelled")

    agent = Agent(llm=CancelledLLM(), tools=ToolRegistry(tmp_path),
                  model="test-model")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "user", "content": TOOL_ARGS_REPAIR_PROMPT + "\n\nServer error"},
    ]

    result = agent.run(messages, cancel_token=CancelToken())

    assert result.cancelled is True
    # AGENTS.md: sanitization runs on cancellation too, not just completion.
    assert not any(m.get("role") == "user"
                   and isinstance(m.get("content"), str)
                   and m["content"].startswith(TOOL_ARGS_REPAIR_PROMPT)
                   for m in messages)


def test_non_streaming_usage_event_reports_server_numbers(tmp_path: Path):
    """A plain (non-streaming) answer emits usage from the server's own counts."""
    events: list = []
    llm = RecordingLLM(
        usage={"prompt_tokens": 120, "completion_tokens": 34, "total_tokens": 154},
        timings={"predicted_n": 34, "predicted_ms": 1700},
    )
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model",
                  on_event=events.append)

    result = agent.run([{"role": "user", "content": "hi"}])

    usage_events = [e for e in events if e.type == "usage"]
    assert usage_events, "a completed run must emit a usage event"
    usage = usage_events[-1].data
    assert usage["streaming"] is False
    assert usage["estimated"] is False, "server-reported usage is not an estimate"
    assert usage["prompt_tokens"] == 120
    assert usage["completion_tokens"] == 34
    assert usage["total_tokens"] == 154
    assert result.usage == usage


def test_non_streaming_estimated_usage_adds_tool_overhead(tmp_path: Path):
    """Without server usage, context_used includes tool-schema overhead."""
    events: list = []
    llm = RecordingLLM()
    reg = ToolRegistry(tmp_path, mode="build")
    agent = Agent(llm=llm, tools=reg, model="test-model", on_event=events.append)

    agent.run([{"role": "user", "content": "hi"}])

    usage = [e for e in events if e.type == "usage"][-1].data
    assert usage["estimated"] is True
    assert usage["streaming"] is False
    overhead = agent._tool_spec_tokens()
    assert usage["context_used"] >= overhead, (
        "estimated context must account for tool-schema overhead"
    )