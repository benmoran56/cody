"""Bounded recovery loops: truncated tool args, empty responses, and
truncated text answers.

Split out of the former tests/test_agent.py during the test-suite audit
(0.102.x). Shared doubles live in tests/test_agent.py.
"""
from pathlib import Path
from types import SimpleNamespace
import pytest
from cody.agent import Agent
from cody.llm import ChatResult
from cody.tools import ToolRegistry
from cody.agent import TOOL_ARGS_REPAIR_PROMPT
from cody.agent import EMPTY_RESPONSE_RETRY_PROMPT
from cody.agent import MAX_EMPTY_RESPONSE_RETRIES
from cody.agent import MAX_TOOL_ARGS_RETRIES
from cody.agent import MAX_TEXT_CONTINUATIONS
from cody.agent import TEXT_CONTINUATION_PROMPT
from test_agent import (  # shared doubles, see that module's docstring
    FakeLLM,
    ScriptedLLM,
    ResultLLM,
    _truncated_tool_args_error,
    _tool_call_message,
    _empty_msg,
    _length_result,
    _stop_result,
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
