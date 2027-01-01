"""Core run loop: tool dispatch, context caps, cancellation, and step
bounding.

Split out of the former tests/test_agent.py during the test-suite audit
(0.102.x). Shared doubles live in tests/test_agent.py.
"""
from pathlib import Path
from types import SimpleNamespace
from cody.agent import Agent
from cody.tools import ToolRegistry
from cody.agent import TOOL_ARGS_REPAIR_PROMPT
from test_agent import (  # shared doubles, see that module's docstring
    FakeLLM,
    _tool_call_response,
    RecordingLLM,
)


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
