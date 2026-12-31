import time
from pathlib import Path
from types import SimpleNamespace

from cody.agent import Agent
from cody.tools import ToolRegistry
from cody.ui.base import UIEvent


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        msg = self.responses.pop(0)
        return SimpleNamespace(message=msg)


class ReasoningLLM:
    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False,
             on_delta=None, on_reasoning=None, cancel_token=None, on_progress=None, on_stream_reset=None):
        if on_reasoning is not None:
            on_reasoning("weighing")
        return SimpleNamespace(message={"role": "assistant", "content": "done"})


def test_agent_emits_reasoning_delta(tmp_path: Path):
    events = []
    agent = Agent(
        llm=ReasoningLLM(),
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=events.append,
    )
    res = agent.run([{"role": "user", "content": "go"}])
    assert res.text == "done"
    assert [e.data["text"] for e in events if e.type == "reasoning_delta"] == ["weighing"]


def test_agent_initial_status_omits_step_number(tmp_path: Path):
    events = []
    agent = Agent(
        llm=FakeLLM([SimpleNamespace(role="assistant", content="done", tool_calls=None)]),
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=events.append,
    )

    agent.run([{"role": "user", "content": "go"}])

    statuses = [str(e.data.get("message", "")) for e in events if e.type == "status"]
    assert statuses
    assert statuses[0] == "Processing..."
    assert all("(step" not in message for message in statuses)


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ReasoningStreamLLM:
    """Streams reasoning chunks on a controllable clock, then finishes."""

    def __init__(self, clock: FakeClock, chunks: list[str]):
        self.clock = clock
        self.chunks = list(chunks)

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False,
             on_delta=None, on_reasoning=None, cancel_token=None, on_progress=None, on_stream_reset=None):
        for chunk in self.chunks:
            self.clock.advance(0.2)
            if on_reasoning is not None:
                on_reasoning(chunk)
        return SimpleNamespace(message={"role": "assistant", "content": "done"})


def test_reasoning_stream_updates_tok_s_and_thinking_status_once(tmp_path: Path, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    events = []
    agent = Agent(
        llm=ReasoningStreamLLM(clock, ["a", "b", "c", "d", "e", "f", "g", "h"]),
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=events.append,
    )

    res = agent.run([{"role": "user", "content": "go"}])

    assert res.text == "done"
    assert len([e for e in events if e.type == "reasoning_delta"]) == 8

    # The step starts as prefill ("Processing"), and the first reasoning chunk
    # switches to "Thinking" exactly once, carrying the step.
    thinking = [e for e in events if e.type == "status" and e.data.get("message") == "Thinking..."]
    assert len(thinking) == 1
    assert thinking[0].data["step"] == 1
    processing = [e for e in events if e.type == "status" and str(e.data.get("message", "")).startswith("Processing")]
    assert processing

    # Reasoning tokens feed the streaming rate meter. The final step-completion
    # usage is not a streaming sample, so filter to streaming events.
    usage = [e.data for e in events if e.type == "usage" and e.data.get("streaming")]
    assert usage and all(u.get("estimated") for u in usage)
    # The 0.5s sample gate hides tok/s until there is a meaningful sample.
    assert "tok_s" not in usage[0]
    rates = [u["tok_s"] for u in usage if "tok_s" in u]
    # 8 chunks at 0.2s spacing, throttled at 0.1s: every chunk after the gate
    # emitted a rate.
    assert len(rates) >= 4
    assert all(r > 0 for r in rates)


class ReasoningAfterContentLLM:
    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False,
             on_delta=None, on_reasoning=None, cancel_token=None, on_progress=None, on_stream_reset=None):
        if on_delta is not None:
            on_delta("here is")
        if on_reasoning is not None:
            on_reasoning(" the answer")
        return SimpleNamespace(message={"role": "assistant", "content": "here is the answer"})


def test_reasoning_after_content_does_not_flip_status_back(tmp_path: Path):
    events = []
    agent = Agent(
        llm=ReasoningAfterContentLLM(),
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=events.append,
    )

    res = agent.run([{"role": "user", "content": "go"}])

    assert res.text == "here is the answer"
    assert not any(
        e.type == "status" and e.data.get("message") == "Thinking..." for e in events
    )
    # Reasoning chunks still feed the shared streaming rate meter.
    usage = [e.data for e in events if e.type == "usage" and e.data.get("streaming")]
    assert usage


def test_agent_emits_events(tmp_path: Path):
    tool_call_msg = SimpleNamespace(
        role="assistant",
        content=None,
        tool_calls=[SimpleNamespace(id="call_1", type="function", function=SimpleNamespace(name="file_write", arguments='{"path":"a.txt","content":"hi"}'))],
    )
    final_msg = SimpleNamespace(role="assistant", content="done", tool_calls=None)
    events = []
    agent = Agent(
        llm=FakeLLM([tool_call_msg, final_msg]),
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=events.append,
    )
    res = agent.run([{"role": "user", "content": "go"}])
    assert res.text == "done"
    types = [e.type for e in events]
    assert "tool_call" in types
    assert "tool_result" in types
    assert "assistant_message" in types


def test_agent_integrates_ask_user_answer(tmp_path: Path):
    tool_call_msg = SimpleNamespace(
        role="assistant",
        content=None,
        tool_calls=[SimpleNamespace(id="ask_1", type="function", function=SimpleNamespace(name="ask_user", arguments='{"question":"Which one?"}'))],
    )
    final_msg = SimpleNamespace(role="assistant", content="done", tool_calls=None)
    events = []
    agent = Agent(
        llm=FakeLLM([tool_call_msg, final_msg]),
        tools=ToolRegistry(cwd=tmp_path, mode="plan", ask_user=lambda _q, _choices=None: "the blue one"),
        model="m",
        on_event=events.append,
    )

    res = agent.run([{"role": "user", "content": "plan this"}])

    assert res.text == "done"
    tool_messages = [m for m in res.messages if m.get("role") == "tool"]
    assert tool_messages[-1]["content"] == "User answer: the blue one"
