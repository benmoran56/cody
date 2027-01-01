"""Shared test doubles for the agent test modules.

The behavioural tests were split out of this file during the test-suite audit
(0.102.x) into thematic modules:

- ``test_agent_core.py``     — run loop, context caps, cancellation, step bounding
- ``test_agent_recovery.py`` — bounded recovery loops (truncated args, empties)
- ``test_agent_modes.py``    — mode-reminder behaviour
- ``test_agent_images.py``   — vision/image attachment and gating
- ``test_agent_usage.py``    — usage/token accounting (absorbs the former
                               ``test_agent_stream_perf.py``)
- ``test_agent_events.py``   — UIEvent emission during a run

This module keeps the doubles those files import. Import them from here rather
than duplicating them.
"""
from pathlib import Path
from types import SimpleNamespace

from cody.agent import Agent
from cody.llm import ChatResult
from cody.tools import ToolRegistry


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


def _tool_call_message(name: str, arguments: str, call_id: str = "call_1", content: str = "") -> SimpleNamespace:
    return SimpleNamespace(role="assistant", content=content, tool_calls=[{
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }])


def _empty_msg() -> SimpleNamespace:
    return SimpleNamespace(role="assistant", content="", tool_calls=None)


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


def _spec_names(specs):
    return [s["function"]["name"] for s in specs]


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


def make_agent(tmp_path: Path, llm, events=None):
    return Agent(
        llm=llm,
        tools=ToolRegistry(cwd=tmp_path),
        model="m",
        on_event=(events.append if events is not None else None),
    )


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
