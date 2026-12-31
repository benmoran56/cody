from pathlib import Path
from types import SimpleNamespace

import pytest

from cody.agent import Agent, UNKNOWN_LIMIT_COMPACT_TARGET_TOKENS
from cody.tools import ToolRegistry


class FakeLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        self.calls.append({"model": model, "messages": [dict(m) for m in messages], "tools": tools, "temperature": temperature, "max_tokens": max_tokens, "stream": stream})
        if on_progress:
            on_progress({"total": 100, "processed": 50, "cache": 0, "time_ms": 500})
        if self.responses:
            r = self.responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        return SimpleNamespace(message={"role": "assistant", "content": "summary"}, usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, elapsed_s=1.0, raw={})


def test_estimate_messages_tokens_positive(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m")
    n = agent._estimate_messages_tokens([{"role": "user", "content": "hello world"}])
    assert n > 0


def test_build_usage_uses_api_usage(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m")
    result = SimpleNamespace(usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, elapsed_s=2.0, raw={})
    u = agent._build_usage(result, [{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"a"}])
    assert u["prompt_tokens"] == 10
    assert u["completion_tokens"] == 20
    assert u["total_tokens"] == 30
    assert u["estimated"] is False
    assert u["tok_s"] == 10.0


def test_build_usage_falls_back_to_estimate(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m")
    result = SimpleNamespace(usage=None, elapsed_s=0.0, raw={})
    u = agent._build_usage(result, [{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"hello"}])
    assert u["estimated"] is True
    assert u["context_used"] > 0
    assert u["tok_s"] == 0.0


def test_manual_compact_reduces_messages(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(message={"role":"assistant","content":"summary of conversation"}, usage=None, elapsed_s=0.1, raw={})])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [{"role":"system","content":"sys"}]
    for i in range(60):
        msgs.append({"role":"user","content":f"msg {i} " + ("x"*800)})
        msgs.append({"role":"assistant","content":f"reply {i} " + ("y"*800)})
    before_tokens = agent._estimate_messages_tokens(msgs)
    info = agent.compact(msgs)
    assert info["after_tokens"] < before_tokens
    assert msgs[0]["role"] == "system"
    assert any("auto-compacted" in str(m.get("content","")).lower() for m in msgs)


def test_compaction_keeps_single_leading_system_message(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(message={"role":"assistant","content":"summary"}, usage=None, elapsed_s=0.1, raw={})])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [{"role":"system","content":"sys"}]
    for i in range(30):
        msgs.append({"role":"user","content":f"msg {i} " + ("x"*500)})
        msgs.append({"role":"assistant","content":f"reply {i} " + ("y"*500)})
    agent.compact(msgs)
    system_positions = [i for i, m in enumerate(msgs) if m.get("role") == "system"]
    assert system_positions == [0]
    assert "Conversation summary (auto-compacted):" in msgs[0]["content"]


def test_compaction_outline_is_bounded_and_not_raw_json(tmp_path: Path):
    long_code = "#!/usr/bin/env python3\n" + ("x = 'benchmark data'\n" * 500)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": long_code},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "file_write", "arguments": '{"path":"a.py","content":"..."}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "file_write", "content": "Wrote 1 characters"},
    ]
    outline = Agent._compaction_outline(msgs, max_chars=1200)
    assert len(outline) <= 1200
    assert '"role":' not in outline
    assert "tools: file_write" in outline


def test_auto_compact_when_over_limit(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(message={"role":"assistant","content":"short summary"}, usage=None, elapsed_s=0.1, raw={})])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m", context_limit=2000)
    msgs = [{"role":"system","content":"sys"}]
    for i in range(40):
        msgs.append({"role":"user","content":"hello "*200})
        msgs.append({"role":"assistant","content":"world "*200})
    before = agent._estimate_messages_tokens(msgs)
    agent._maybe_auto_compact(msgs)
    after = agent._estimate_messages_tokens(msgs)
    assert after < before


def test_auto_compact_respects_configured_threshold(tmp_path: Path, monkeypatch):
    agent = Agent(
        llm=FakeLLM(),
        tools=ToolRegistry(tmp_path),
        model="m",
        context_limit=1000,
        compact_threshold=0.5,
        compact_keep_tokens=2048,
    )
    monkeypatch.setattr(agent, "_context_usage_before_step", lambda _messages: 600)
    monkeypatch.setattr(agent, "_estimate_messages_tokens", lambda _messages: 100)
    calls = []
    monkeypatch.setattr(agent, "_compact_messages", lambda _messages, **kwargs: calls.append(kwargs))

    agent._maybe_auto_compact([])
    assert len(calls) == 1
    assert calls[0]["keep_tokens"] == 2048

    # At the default 80% threshold, 600/1000 tokens stays below the trigger.
    agent.compact_threshold = 0.8
    agent._maybe_auto_compact([])
    assert len(calls) == 1


def test_compaction_budget_unknown_limit_uses_fixed_target(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m")

    assert agent._compaction_budget() == (UNKNOWN_LIMIT_COMPACT_TARGET_TOKENS, 6000)


def test_manual_compact_uses_auto_budget_and_bypasses_threshold(tmp_path: Path, monkeypatch):
    agent = Agent(
        llm=FakeLLM(),
        tools=ToolRegistry(tmp_path),
        model="m",
        context_limit=10_000,
        compact_threshold=0.8,
        compact_keep_tokens=3000,
    )
    usage = {"value": 100}
    monkeypatch.setattr(agent, "_context_usage_before_step", lambda _messages: usage["value"])
    monkeypatch.setattr(agent, "_estimate_messages_tokens", lambda _messages: 100)
    calls = []
    monkeypatch.setattr(agent, "_compact_messages", lambda _messages, **kwargs: calls.append(kwargs))

    target, keep = agent._compaction_budget()
    # 10,000 context minus the 12% output reserve leaves an 8,800-token prompt
    # budget; compacting at 80% and keeping 3,000 leaves a 4,040 target.
    assert (target, keep) == (4040, 3000)

    agent.compact([])
    assert len(calls) == 1
    assert calls[0]["target_tokens"] == target
    assert calls[0]["keep_tokens"] == keep
    assert calls[0]["force"] is True

    calls.clear()
    agent._maybe_auto_compact([])
    assert calls == []

    usage["value"] = 8000
    agent._maybe_auto_compact([])
    assert len(calls) == 1
    assert calls[0]["target_tokens"] == target
    assert calls[0]["keep_tokens"] == keep
    assert calls[0]["force"] is False


from cody.llm import LLMClient


class DummyLLM(LLMClient):
    def __init__(self):
        pass


def test_compact_preserves_tool_call_group():
    a = Agent(DummyLLM(), model='m', tools=type('T', (), {'specs': lambda self: []})(), context_limit=1000)
    msgs = [
        {'role':'system','content':'sys'},
        {'role':'user','content':'u1'},
        {'role':'assistant','content':'','tool_calls':[{'id':'c1','type':'function','function':{'name':'file_read','arguments':'{}'}}]},
        {'role':'tool','tool_call_id':'c1','name':'file_read','content':'ok'},
        {'role':'assistant','content':'a1'},
        {'role':'user','content':'u2'},
    ]
    # force compaction targeting tiny budget so boundary lands near tool group
    a._compact_messages(msgs, target_tokens=50, keep_tokens=20, force=True)
    # ensure no tool response appears without preceding assistant tool_calls in resulting tail
    for i,m in enumerate(msgs):
        if m.get('role')=='tool':
            tid=m.get('tool_call_id')
            prev=msgs[:i]
            assert any(p.get('role')=='assistant' and any(tc.get('id')==tid for tc in (p.get('tool_calls') or []) if isinstance(tc,dict)) for p in prev)


def test_compact_emits_progress_status():
    from cody.llm import ChatResult
    events = []
    class LLM(LLMClient):
        def __init__(self): pass
        def chat(self, **kwargs):
            if kwargs.get('on_progress'):
                kwargs['on_progress']({'total': 100, 'processed': 50, 'cache': 0, 'time_ms': 500})
            return ChatResult(message={'role':'assistant','content':'summary'}, raw={})
    a = Agent(LLM(), model='m', tools=type('T', (), {'specs': lambda self: []})(), on_event=lambda e: events.append(e))
    msgs=[{'role':'system','content':'s'},{'role':'user','content':'hello'}]
    a.compact(msgs, run_id=7)
    statuses = [str(e.data.get('message', '')) for e in events if e.type == 'status']
    assert any(message.startswith('Compacting') for message in statuses)
    assert not any('Thinking' in message for message in statuses)
    assert any(e.type=='info' and 'Compacted context' in e.data.get('message','') for e in events)


def test_compaction_emits_rate_usage_without_touching_context():
    from cody.llm import ChatResult
    events = []

    class LLM(LLMClient):
        def __init__(self): pass
        def chat(self, **kwargs):
            if kwargs.get('on_progress'):
                kwargs['on_progress']({'total': 200, 'processed': 100, 'cache': 0, 'time_ms': 500})
            if kwargs.get('on_delta'):
                kwargs['on_delta']('summary ')
            return ChatResult(message={'role':'assistant','content':'summary'}, raw={})

    a = Agent(LLM(), model='m', tools=type('T', (), {'specs': lambda self: []})(), on_event=lambda e: events.append(e))
    msgs = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'hello'}]
    a.compact(msgs, run_id=7)

    rate_events = [e for e in events if e.type == 'usage' and e.data.get('tok_s')]
    assert rate_events, 'compaction did not emit tok/s usage'
    # Rate-only events must never overwrite the session's context numbers with
    # the summarizer prompt's size. (The final compaction result event does
    # update context, which is correct.)
    assert all('context_used' not in e.data for e in rate_events)
    assert all('context_limit' not in e.data for e in rate_events)
    # Prompt-processing rate from processed/cache/time_ms.
    assert any(abs(e.data.get('tok_s', 0.0) - 200.0) < 0.001 for e in rate_events)


def test_compaction_summary_uses_output_cap():
    llm = FakeLLM([SimpleNamespace(message={"role": "assistant", "content": "summary"}, usage=None, elapsed_s=0.1, raw={})])
    agent = Agent(llm=llm, tools=ToolRegistry(Path('.')), model="m", context_limit=8192)
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(30):
        msgs.append({"role": "user", "content": f"msg {i} " + ("x" * 500)})
        msgs.append({"role": "assistant", "content": f"reply {i} " + ("y" * 500)})

    agent.compact(msgs)

    assert llm.calls[0]["max_tokens"] == 983


def _bulky_messages(n=10):
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": "x " * 1000})
    return msgs


def test_auto_compact_prefers_server_reported_usage(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(message={"role": "assistant", "content": "summary"}, usage=None, elapsed_s=0.1, raw={})])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m", context_limit=10_000)
    msgs = _bulky_messages()
    # Message estimate is ~5k, below the 8k threshold; server usage is over it.
    agent.last_usage = {"context_used": 8_500, "prompt_tokens": 8_300, "estimated": False}
    before_len = len(msgs)
    agent._maybe_auto_compact(msgs)
    assert len(msgs) < before_len
    assert any(m.get("role") == "system" and "Conversation summary" in str(m.get("content", "")) for m in msgs)
    # Stale server usage must be replaced so the next step doesn't compact again.
    assert agent.last_usage["context_used"] < 8_000


def test_auto_compact_includes_tool_schema_overhead(tmp_path: Path):
    class Tools:
        def specs(self):
            return [{"name": "fake", "description": "z" * 32_000}]

    llm = FakeLLM([SimpleNamespace(message={"role": "assistant", "content": "summary"}, usage=None, elapsed_s=0.1, raw={})])
    events = []
    agent = Agent(llm=llm, tools=Tools(), model="m", context_limit=10_000, on_event=lambda e: events.append(e))
    msgs = _bulky_messages()
    assert agent._estimate_messages_tokens(msgs) < 8_000
    agent._maybe_auto_compact(msgs)
    assert any(e.type == "info" and "Compacted context" in e.data.get("message", "") for e in events)


class _OverflowLLM:
    def __init__(self, always_fail=False):
        self.main_calls = 0
        self.always_fail = always_fail

    def chat(self, *, tools, **kwargs):
        if tools == []:
            return SimpleNamespace(message={"role": "assistant", "content": "summary"}, usage=None, elapsed_s=0.1, raw={})
        self.main_calls += 1
        if self.always_fail or self.main_calls == 1:
            raise RuntimeError("HTTP 400: maximum context length exceeded")
        return SimpleNamespace(
            message={"role": "assistant", "content": "done"},
            usage={"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
            elapsed_s=0.1,
            raw={},
        )


def test_run_retries_once_after_context_overflow(tmp_path: Path):
    llm = _OverflowLLM()
    events = []
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m", context_limit=8_000, on_event=lambda e: events.append(e))
    msgs = _bulky_messages()
    result = agent.run(msgs)
    assert result.text == "done"
    assert llm.main_calls == 2
    assert any(e.type == "info" and "Auto-compacted after context limit error" in e.data.get("message", "") for e in events)


def test_run_does_not_compact_forever_on_repeated_overflow(tmp_path: Path):
    llm = _OverflowLLM(always_fail=True)
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m", context_limit=8_000)
    msgs = _bulky_messages()
    with pytest.raises(RuntimeError, match="maximum context length"):
        agent.run(msgs)
    assert llm.main_calls == 2


def test_context_trigger_leaves_room_for_generation(tmp_path: Path):
    agent = Agent(
        llm=FakeLLM(),
        tools=ToolRegistry(tmp_path),
        model="m",
        context_limit=10_000,
        compact_threshold=0.95,
        output_size_percent=12,
    )
    assert agent._prompt_token_budget() == 8_800
    assert agent._compact_trigger_tokens() == 8_360


def test_parse_context_overflow_limits():
    message = (
        'HTTP 400 from http://x/v1/chat/completions: {"error":{"code":400,'
        '"message":"request (71831 tokens) exceeds the available context size '
        '(65536 tokens)","n_prompt_tokens":71831,"n_ctx":65536}}'
    )
    assert Agent._parse_context_overflow_limits(message) == (65536, 71831)
    assert Agent._parse_context_overflow_limits(
        "exceeds the available context size (65536 tokens)"
    ) == (65536, None)
    assert Agent._parse_context_overflow_limits("n_ctx: 4096") == (4096, None)
    assert Agent._parse_context_overflow_limits("no numbers here") == (None, None)


class _NumericOverflowLLM:
    def __init__(self):
        self.main_calls = 0
        self.max_tokens: list[int | None] = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        if tools == []:
            return SimpleNamespace(
                message={"role": "assistant", "content": "summary"},
                usage=None,
                elapsed_s=0.1,
                raw={},
            )
        self.main_calls += 1
        if self.main_calls == 1:
            raise RuntimeError(
                'HTTP 400 from http://x/v1/chat/completions: {"error":{"code":400,'
                '"message":"request (71831 tokens) exceeds the available context size '
                '(65536 tokens), try increasing it","type":"exceed_context_size_error",'
                '"n_prompt_tokens":71831,"n_ctx":65536}}'
            )
        self.max_tokens.append(max_tokens)
        return SimpleNamespace(
            message={"role": "assistant", "content": "done"},
            usage={"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
            elapsed_s=0.1,
            raw={},
        )


def test_overflow_error_adopts_reported_context_size(tmp_path: Path):
    llm = _NumericOverflowLLM()
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="m",
        context_limit=98_304,
        compact_threshold=0.95,
        output_size_percent=12,
        on_event=lambda e: events.append(e),
    )

    result = agent.run(_bulky_messages())

    assert result.text == "done"
    assert llm.main_calls == 2
    assert agent.context_limit == 65536
    assert agent.max_output_tokens == 7864
    assert llm.max_tokens == [7864]
    assert any(
        e.type == "info" and "65536-token context limit" in e.data.get("message", "")
        for e in events
    )


def test_overflow_adoption_respects_context_cap(tmp_path: Path):
    # The server error names a 65536-token context, but the configured
    # agent_context cap (32768) is the working ceiling: adopt the smaller one.
    llm = _NumericOverflowLLM()
    events = []
    agent = Agent(
        llm=llm,
        tools=ToolRegistry(tmp_path),
        model="m",
        compact_threshold=0.95,
        output_size_percent=12,
        context_cap=32_768,
        on_event=lambda e: events.append(e),
    )

    result = agent.run(_bulky_messages())

    assert result.text == "done"
    assert llm.main_calls == 2
    assert agent.context_limit == 32_768
    assert any(
        e.type == "info" and "Capping context at 32768" in e.data.get("message", "")
        for e in events
    )


def test_compaction_updates_anchored_summary_instead_of_stacking(tmp_path: Path):
    llm = FakeLLM([
        SimpleNamespace(message={"role": "assistant", "content": "## Objective\nfirst anchored summary"}, usage=None, elapsed_s=0.1, raw={}),
        SimpleNamespace(message={"role": "assistant", "content": "## Objective\nupdated anchored summary"}, usage=None, elapsed_s=0.1, raw={}),
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(40):
        msgs.append({"role": "user", "content": f"msg {i} " + ("x" * 800)})
        msgs.append({"role": "assistant", "content": f"reply {i} " + ("y" * 800)})

    agent.compact(msgs)
    assert msgs[0]["content"].count("Conversation summary (auto-compacted):") == 1
    assert "first anchored summary" in msgs[0]["content"]

    # Grow the conversation again, then compact a second time.
    for i in range(40):
        msgs.append({"role": "user", "content": f"new {i} " + ("x" * 800)})
        msgs.append({"role": "assistant", "content": f"new reply {i} " + ("y" * 800)})
    agent.compact(msgs)

    system = msgs[0]["content"]
    # One anchored block, updated in place: no stacking, old text replaced.
    assert system.count("Conversation summary (auto-compacted):") == 1
    assert "updated anchored summary" in system
    assert "first anchored summary" not in system
    # The second summarizer call saw the anchored summary and the new history.
    second_prompt = llm.calls[1]["messages"]
    user_content = second_prompt[-1]["content"]
    assert "Anchored summary so far:" in user_content
    assert "first anchored summary" in user_content


def test_compaction_prompt_uses_structured_template(tmp_path: Path):
    llm = FakeLLM()
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(40):
        msgs.append({"role": "user", "content": f"msg {i} " + ("x" * 800)})
        msgs.append({"role": "assistant", "content": f"reply {i} " + ("y" * 800)})
    agent.compact(msgs)

    summarizer_prompt = llm.calls[0]["messages"]
    system_content = summarizer_prompt[0]["content"]
    for section in (
        "## Objective",
        "## Important Details",
        "## Work State",
        "## Next Move",
        "## Relevant Files",
        "## Important Context",
    ):
        assert section in system_content
    assert "resume the work" in system_content
    assert summarizer_prompt[-1]["content"]


def test_compaction_migrates_legacy_stacked_summaries(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(message={"role": "assistant", "content": "consolidated summary"}, usage=None, elapsed_s=0.1, raw={})])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [
        {
            "role": "system",
            "content": (
                "sys\n\nConversation summary (auto-compacted):\nold summary A"
                "\n\nConversation summary (auto-compacted):\nold summary B"
            ),
        },
    ]
    for i in range(40):
        msgs.append({"role": "user", "content": f"msg {i} " + ("x" * 800)})
        msgs.append({"role": "assistant", "content": f"reply {i} " + ("y" * 800)})
    agent.compact(msgs)

    system = msgs[0]["content"]
    assert system.count("Conversation summary (auto-compacted):") == 1
    assert "consolidated summary" in system
    # Both legacy blocks were handed to the update prompt for consolidation.
    user_content = llm.calls[0]["messages"][-1]["content"]
    assert "old summary A" in user_content
    assert "old summary B" in user_content


def test_compaction_fallback_keeps_previous_summary(tmp_path: Path):
    llm = FakeLLM([
        SimpleNamespace(message={"role": "assistant", "content": "first anchored summary"}, usage=None, elapsed_s=0.1, raw={}),
        RuntimeError("summarizer unavailable"),
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(40):
        msgs.append({"role": "user", "content": f"msg {i} " + ("x" * 800)})
        msgs.append({"role": "assistant", "content": f"reply {i} " + ("y" * 800)})
    agent.compact(msgs)
    for i in range(40):
        msgs.append({"role": "user", "content": f"new {i} " + ("x" * 800)})
        msgs.append({"role": "assistant", "content": f"new reply {i} " + ("y" * 800)})
    agent.compact(msgs)

    system = msgs[0]["content"]
    # Degraded path: the anchored summary is preserved for continuity.
    assert system.count("Conversation summary (auto-compacted):") == 1
    assert "first anchored summary" in system

# --- stale tool-result clearing (request-only projection) ---


def _tool_history(rounds: int, size: int = 1500) -> list[dict]:
    """Synthetic transcript: ``rounds`` assistant tool calls + tool results."""
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(rounds):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"t{i}", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": f"t{i}",
            "name": "run_shell",
            "content": f"result {i} " + "q" * size,
        })
    return messages


def test_project_tool_results_keeps_recent_and_clears_older(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m", tool_results_clear_after=2)
    messages = _tool_history(4)
    messages.append({"role": "user", "content": "continue"})
    snapshot = [dict(m) for m in messages]

    out = agent._project_tool_results(messages)

    # Oldest two results replaced with self-describing placeholders.
    for idx in (2, 4):
        content = out[idx]["content"]
        assert content.startswith("[Tool result cleared")
        assert "run_shell" in content
        assert f"{len(snapshot[idx]['content']) / 1024:.1f} KB" in content
        # The call record stays intact so the transcript stays protocol-valid.
        assert out[idx]["tool_call_id"] == snapshot[idx]["tool_call_id"]
        assert out[idx]["name"] == "run_shell"
    # Newest two results untouched.
    assert out[6]["content"] == snapshot[6]["content"]
    assert out[8]["content"] == snapshot[8]["content"]
    # Stored transcript never mutated; projection returns a new list.
    assert messages == snapshot
    assert out is not messages


def test_project_tool_results_disabled_and_small_histories_are_noops(tmp_path: Path):
    messages = _tool_history(3)
    off = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m", tool_results_clear_after=0)
    assert off._project_tool_results(messages) is messages
    # Fewer tool results than the keep window → same list, nothing cleared.
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m", tool_results_clear_after=5)
    assert agent._project_tool_results(messages) is messages


def test_project_tool_results_skips_non_string_content(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m", tool_results_clear_after=1)
    messages = _tool_history(3)
    messages[2]["content"] = None  # a stale result has non-string content
    out = agent._project_tool_results(messages)
    assert out[2] is messages[2]  # skipped, untouched
    assert out[4]["content"].startswith("[Tool result cleared")  # stale string result cleared
    assert out[6]["content"] == messages[6]["content"]  # newest kept


def test_stale_tool_results_cleared_in_request_but_kept_in_session(tmp_path: Path):
    llm = FakeLLM([SimpleNamespace(
        message={"role": "assistant", "content": "done", "tool_calls": None},
        usage=None, elapsed_s=0.1, raw={},
    )])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m", tool_results_clear_after=2)
    messages = _tool_history(4)
    messages.append({"role": "user", "content": "continue"})

    result = agent.run(messages)

    assert result.text == "done"
    sent = llm.calls[0]["messages"]
    cleared = [m for m in sent if m.get("role") == "tool" and str(m.get("content", "")).startswith("[Tool result cleared")]
    intact = [m for m in sent if m.get("role") == "tool" and str(m.get("content", "")).startswith("result ")]
    assert len(cleared) == 2
    assert len(intact) == 2
    # The stored transcript keeps full tool output for resume/review.
    stored_tools = [m.get("content") for m in messages if m.get("role") == "tool"]
    assert stored_tools == [f"result {i} " + "q" * 1500 for i in range(4)]


def test_context_usage_estimate_reflects_cleared_tool_results(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m", tool_results_clear_after=1)
    messages = _tool_history(4, size=4000)
    spec = agent._tool_spec_tokens()
    unprojected = agent._estimate_messages_tokens(messages) + spec
    projected = agent._context_usage_before_step(messages)
    # The pre-step hook estimates the projected (request-only) view, so the
    # auto-compact trigger sees the size the server will actually receive.
    assert projected < unprojected
    assert projected == agent._estimate_messages_tokens(agent._project_tool_results(messages)) + spec
def test_compact_trims_tool_heavy_history(tmp_path: Path):
    """Regression: a long assistant/tool corridor after a single user
    message must actually be trimmed by compaction.

    The old boundary adjustment also pulled the cut left through every
    assistant whose tool results were in the retained region — which is
    always true for a suffix tail — so the boundary chained back to the
    last user message and tool-heavy sessions kept nearly their whole
    history ("compacts but does not save much space").
    """
    llm = FakeLLM([SimpleNamespace(
        message={"role": "assistant", "content": "summary of the work"},
        usage=None, elapsed_s=0.1, raw={},
    )])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m", context_limit=200_000)
    msgs = [{"role": "system", "content": "sys"}]
    msgs.append({"role": "user", "content": "do it all. everything. we can review at the end."})
    for i in range(25):
        msgs.append({
            "role": "assistant",
            "content": f"step {i}",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "file_read", "arguments": "{}"}}],
            "reasoning_content": "r" * 2000,
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "file_read", "content": "ok " + "z" * 200})
    before = len(msgs)
    agent.compact(msgs)
    # The whole corridor used to survive; the tail is now budget-bounded.
    assert len(msgs) < 35
    # No orphaned tool results in the compacted history.
    for i, m in enumerate(msgs):
        if m.get("role") == "tool":
            tid = m.get("tool_call_id")
            assert any(
                p.get("role") == "assistant"
                and any(tc.get("id") == tid for tc in (p.get("tool_calls") or []))
                for p in msgs[:i]
            ), "orphaned tool result"
    # Stale reasoning is stripped from the retained tail; only the last
    # assistant turn keeps its CoT (gpt-oss needs the current turn's).
    assistants = [m for m in msgs if m.get("role") == "assistant"]
    assert assistants
    for m in assistants[:-1]:
        assert "reasoning_content" not in m
    assert assistants[-1].get("reasoning_content") == "r" * 2000


def test_compact_mid_group_boundary_pulls_whole_group(tmp_path: Path):
    """A budget boundary landing inside a tool-call group must pull the
    whole group into the tail — results are never orphaned, and a kept
    group is kept complete (each tool call and its result on the same
    side; drop oldest *complete* groups)."""
    llm = FakeLLM([SimpleNamespace(
        message={"role": "assistant", "content": "summary"}, usage=None, elapsed_s=0.1, raw={},
    )])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="m")
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]
    msgs.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": f"g{i}", "type": "function", "function": {"name": "file_read", "arguments": "{}"}} for i in range(3)]})
    msgs.append({"role": "tool", "tool_call_id": "g0", "name": "file_read", "content": "x" * 100})
    msgs.append({"role": "tool", "tool_call_id": "g1", "name": "file_read", "content": "x" * 8000})
    msgs.append({"role": "tool", "tool_call_id": "g2", "name": "file_read", "content": "y" * 20})
    msgs.append({"role": "assistant", "content": "done", "tool_calls": [
        {"id": "last", "type": "function", "function": {"name": "file_read", "arguments": "{}"}}]})
    msgs.append({"role": "tool", "tool_call_id": "last", "name": "file_read", "content": "ok"})
    # keep_tokens=100 fits the trailing pair plus the small g2 result but
    # not the huge g1 — the boundary starts mid-group and must walk left
    # across the whole group to its issuing assistant.
    agent._compact_messages(msgs, target_tokens=100_000, keep_tokens=100, force=True)
    kept = {m.get("tool_call_id") for m in msgs if m.get("role") == "tool"}
    assert {"g0", "g1", "g2"} <= kept, "mid-group boundary must keep the group whole"
    for i, m in enumerate(msgs):
        if m.get("role") == "tool":
            tid = m.get("tool_call_id")
            assert any(
                p.get("role") == "assistant"
                and any(tc.get("id") == tid for tc in (p.get("tool_calls") or []))
                for p in msgs[:i]
            ), "orphaned tool result"


def test_project_strips_stale_reasoning_keeps_last_assistant(tmp_path: Path):
    """The request view keeps reasoning only on the last assistant turn:
    llama.cpp templates re-inject CoT for the current turn only, so older
    reasoning would be ignored by the server yet counted by estimates."""
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "think-1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "think-2"},
    ]
    out = agent._project_tool_results(messages)
    assert "reasoning_content" not in out[2]
    assert out[4]["reasoning_content"] == "think-2"
    # The stored transcript is untouched.
    assert messages[2]["reasoning_content"] == "think-1"
    assert messages[4]["reasoning_content"] == "think-2"
    # Mid tool loop: the last assistant (current turn) keeps its reasoning
    # even though tool results follow it.
    loop = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}}],
         "reasoning_content": "current turn"},
        {"role": "tool", "tool_call_id": "x", "name": "run_shell", "content": "r"},
    ]
    out2 = agent._project_tool_results(loop)
    assert out2[1]["reasoning_content"] == "current turn"


def test_project_unchanged_without_reasoning_or_stale_results(tmp_path: Path):
    agent = Agent(llm=FakeLLM(), tools=ToolRegistry(tmp_path), model="m")
    messages = [{"role": "user", "content": "x"}]
    assert agent._project_tool_results(messages) is messages

def test_compact_drops_tool_group_when_trim_hits_tool_result():
    a = Agent(DummyLLM(), model='m', tools=type('T', (), {'specs': lambda self: []})(), context_limit=1000)
    msgs = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'c1', 'type': 'function', 'function': {'name': 'file_read', 'arguments': '{}'}},
            {'id': 'c2', 'type': 'function', 'function': {'name': 'file_read', 'arguments': '{}'}},
        ]},
        {'role': 'tool', 'tool_call_id': 'c1', 'name': 'file_read', 'content': 'one'},
        {'role': 'tool', 'tool_call_id': 'c2', 'name': 'file_read', 'content': 'two'},
        {'role': 'user', 'content': 'u2'},
        {'role': 'assistant', 'content': 'a2'},
    ]
    a._compact_messages(msgs, target_tokens=1, keep_tokens=100000, force=True)
    # No orphan tool results and no orphan assistant tool_calls.
    for i, m in enumerate(msgs):
        if m.get('role') == 'tool':
            tid = m.get('tool_call_id')
            assert any(
                p.get('role') == 'assistant' and any(
                    isinstance(tc, dict) and tc.get('id') == tid for tc in (p.get('tool_calls') or [])
                )
                for p in msgs[:i]
            )
    for i, m in enumerate(msgs):
        if m.get('role') == 'assistant' and m.get('tool_calls'):
            ids = {tc.get('id') for tc in (m.get('tool_calls') or []) if isinstance(tc, dict)}
            for j in range(i + 1, len(msgs)):
                if msgs[j].get('role') != 'tool':
                    break
                ids.discard(msgs[j].get('tool_call_id'))
            assert not ids
