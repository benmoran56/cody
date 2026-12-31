from pathlib import Path
from types import SimpleNamespace

from cody.agent import Agent
from cody.tools import ToolRegistry
from cody.ui.base import UIEvent


class StreamingLLM:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False,
             on_delta=None, on_reasoning=None, cancel_token=None, on_progress=None,
             on_stream_reset=None):
        for chunk in self.chunks:
            if on_delta is not None:
                on_delta(chunk)
        return SimpleNamespace(message={"role": "assistant", "content": "".join(self.chunks)})


def make_agent(tmp_path: Path, llm, events=None):
    return Agent(
        llm=llm,
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=(events.append if events is not None else None),
    )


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
