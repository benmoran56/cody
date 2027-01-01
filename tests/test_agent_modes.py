"""Mode-reminder behaviour: request-only injection, never persisted.

Split out of the former tests/test_agent.py during the test-suite audit
(0.102.x). Shared doubles live in tests/test_agent.py.
"""
from pathlib import Path
from types import SimpleNamespace
from cody.agent import Agent
from cody.tools import ToolRegistry
from test_agent import (  # shared doubles, see that module's docstring
    FakeLLM,
)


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
