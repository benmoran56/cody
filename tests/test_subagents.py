import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cody.agent import Agent
from cody.config import Config
from cody.llm import ChatResult
from cody.prompts import build_subagent_prompt, build_system_prompt
from cody.runtime.cancel import AgentCancelled, CancelToken
from cody.subagents import MAX_LABEL_CHARS, SubagentRunner
from cody.tools import ToolRegistry
from cody.ui.base import UIEvent


def _msg(content="done", tool_calls=None, reasoning=None):
    kwargs = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    if reasoning is not None:
        kwargs["reasoning_content"] = reasoning
    return SimpleNamespace(**kwargs)


def _tool_call(name, arguments, call_id="call_1", content=None):
    return SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=[
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=arguments),
            )
        ],
    )


class ScriptedLLM:
    """Returns scripted messages; optionally fires delta/reasoning callbacks and
    cancels the run token mid-chat to exercise cancellation plumbing."""

    def __init__(self, outcomes, usage=None, cancel_during_chat=None, fire_callbacks=False):
        self.outcomes = list(outcomes)
        self.usage = usage
        self.cancel_during_chat = cancel_during_chat
        self.fire_callbacks = fire_callbacks
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False,
             on_delta=None, on_reasoning=None, on_stream_reset=None, cancel_token=None, on_progress=None):
        self.calls.append({"model": model, "messages": list(messages), "tools": tools, "max_tokens": max_tokens})
        if self.fire_callbacks:
            if on_delta is not None:
                on_delta("child chunk")
            if on_reasoning is not None:
                on_reasoning("child thinking")
        if self.cancel_during_chat is not None and cancel_token is not None:
            cancel_token.cancel()
        outcome = self.outcomes.pop(0) if self.outcomes else _msg("done")
        if isinstance(outcome, Exception):
            raise outcome
        return ChatResult(message=outcome, raw={"streamed": True}, usage=self.usage, elapsed_s=0.0)


def _parent(tmp_path: Path, mode: str = "build", llm=None, context_limit: int = 0, run_id: int = 0) -> Agent:
    agent = Agent(
        llm=llm if llm is not None else ScriptedLLM([]),
        tools=ToolRegistry(cwd=tmp_path, mode=mode),
        model="test-model",
        context_limit=context_limit,
    )
    agent._run_id = run_id
    return agent


def _attach(tmp_path: Path, agent: Agent, events: list, **kwargs) -> SubagentRunner:
    runner = SubagentRunner(parent=agent, emit=events.append, cwd=tmp_path, **kwargs)
    agent.tools.set_subagent_runner(runner)
    return runner


# --- registration / advertisement -------------------------------------------------


def test_subagent_not_advertised_without_runner(tmp_path: Path):
    for mode in ("plan", "build"):
        reg = ToolRegistry(tmp_path, mode=mode)
        names = [spec["function"]["name"] for spec in reg.specs()]
        assert "subagent" not in names
        assert reg.dispatch("subagent", {"task": "x"}).startswith("Error: unknown tool")


def test_subagent_advertised_in_both_modes_with_runner(tmp_path: Path):
    events: list[UIEvent] = []
    for mode in ("plan", "build"):
        agent = _parent(tmp_path, mode=mode)
        _attach(tmp_path, agent, events)
        names = [spec["function"]["name"] for spec in agent.tools.specs()]
        assert "subagent" in names


def test_subagent_requires_non_empty_task(tmp_path: Path):
    events: list[UIEvent] = []
    agent = _parent(tmp_path)
    _attach(tmp_path, agent, events)
    out = agent.tools.dispatch("subagent", {"task": "   "})
    assert out == "Error: task must be a non-empty string"


# --- happy path ---------------------------------------------------------------------


def test_subagent_happy_path_report_footer_and_isolation(tmp_path: Path):
    llm = ScriptedLLM(
        [_msg("Summary: the bug is in agent.py line 42.")],
        usage={"prompt_tokens": 100, "completion_tokens": 23, "total_tokens": 123},
    )
    events: list[UIEvent] = []
    agent = _parent(tmp_path, mode="build", llm=llm, run_id=7)
    _attach(tmp_path, agent, events, project_context="Use stdlib only.")

    out = agent.tools.dispatch(
        "subagent",
        {"task": "Find the bug in agent.py", "label": "  bug  hunter \n", "context": "It crashes on line 42."},
    )

    assert out.startswith("Summary: the bug is in agent.py line 42.")
    assert "bug hunter" in out  # label whitespace collapsed
    assert "mode: build" in out
    assert "1 step" in out
    assert "~123 tokens" in out
    # The child saw a fresh context: sub-agent system prompt + task brief only.
    child_messages = llm.calls[0]["messages"]
    assert [m["role"] for m in child_messages] == ["system", "user"]
    assert "sub-agent" in child_messages[0]["content"]
    assert "Use stdlib only." in child_messages[0]["content"]
    assert "Find the bug in agent.py" in child_messages[1]["content"]
    assert "crashes on line 42" in child_messages[1]["content"]
    # Child progress reached the UI as relabeled, run-stamped status events.
    statuses = [e for e in events if e.type == "status"]
    assert statuses
    # Status line stays terse: the Tools box carries the label and task.
    assert all(e.data["message"].startswith("Sub-agent: ") for e in statuses)
    assert all(e.data.get("run_id") == 7 for e in statuses)
    # Isolation: no child tool calls, content, reasoning, or usage leaked out,
    # and no lifecycle transcript lines: only relabeled statuses cross back.
    assert [e.type for e in events] == ["status"] * len(events)


def test_subagent_child_deltas_and_tools_never_reach_parent_ui(tmp_path: Path):
    llm = ScriptedLLM(
        [
            _tool_call("list_dir", '{"path": "."}', content="checking"),
            _msg("done"),
        ],
        fire_callbacks=True,
    )
    events: list[UIEvent] = []
    agent = _parent(tmp_path, llm=llm, run_id=3)
    _attach(tmp_path, agent, events)

    out = agent.tools.dispatch("subagent", {"task": "list the workspace"})

    assert out.startswith("done")
    assert all(e.type == "status" for e in events)
    joined = " ".join(str(e.data.get("message", "")) for e in events)
    assert "child chunk" not in joined
    assert "child thinking" not in joined


# --- mode enforcement ----------------------------------------------------------------


def test_plan_parent_cannot_spawn_build_child(tmp_path: Path):
    llm = ScriptedLLM([_msg("nope")])
    events: list[UIEvent] = []
    agent = _parent(tmp_path, mode="plan", llm=llm)
    _attach(tmp_path, agent, events)

    out = agent.tools.dispatch("subagent", {"task": "refactor things", "mode": "build"})

    assert out.startswith("Error: PLAN mode can only spawn read-only PLAN sub-agents")
    assert llm.calls == []  # no child was ever spawned


def test_build_parent_can_spawn_read_only_plan_child(tmp_path: Path):
    llm = ScriptedLLM([_msg("research done")])
    events: list[UIEvent] = []
    agent = _parent(tmp_path, mode="build", llm=llm)
    _attach(tmp_path, agent, events)

    out = agent.tools.dispatch("subagent", {"task": "research X", "mode": "plan"})

    assert out.startswith("research done")
    child_tool_names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert "run_shell" not in child_tool_names
    assert "mode: plan" in out


def test_child_registry_excludes_write_ask_and_nested_tools(tmp_path: Path):
    llm = ScriptedLLM([_msg("ok")])
    agent = _parent(tmp_path, mode="build", llm=llm)
    _attach(tmp_path, agent, [])

    agent.tools.dispatch("subagent", {"task": "t", "mode": "plan"})
    child_tool_names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    for banned in ("file_write", "file_edit", "apply_patch", "run_shell", "plan_write", "plan_edit", "plan_delete", "ask_user", "subagent"):
        assert banned not in child_tool_names
    assert "file_read" in child_tool_names

    # A build child keeps write tools and shell but still cannot nest.
    llm2 = ScriptedLLM([_msg("ok")])
    agent2 = _parent(tmp_path, mode="build", llm=llm2)
    _attach(tmp_path, agent2, [])
    agent2.tools.dispatch("subagent", {"task": "t"})
    build_child_names = {t["function"]["name"] for t in llm2.calls[0]["tools"]}
    assert "file_write" in build_child_names
    assert "run_shell" in build_child_names
    assert "subagent" not in build_child_names


def test_subagent_rejects_invalid_mode(tmp_path: Path):
    agent = _parent(tmp_path)
    _attach(tmp_path, agent, [])
    out = agent.tools.dispatch("subagent", {"task": "t", "mode": "ultra"})
    assert "mode must be 'plan' or 'build'" in out


# --- tools whitelist ------------------------------------------------------------------


def test_subagent_tools_whitelist_restricts_child(tmp_path: Path):
    llm = ScriptedLLM([_msg("research done")])
    agent = _parent(tmp_path, mode="build", llm=llm)
    _attach(tmp_path, agent, [])

    out = agent.tools.dispatch("subagent", {
        "task": "research X",
        "tools": ["file_read", "grep", "glob", "web_search_exa"],
    })

    assert out.startswith("research done")
    child_names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert child_names == {"file_read", "grep", "glob", "web_search_exa"}


def test_subagent_tools_whitelist_allows_build_tools_and_dedupes(tmp_path: Path):
    llm = ScriptedLLM([_msg("ok")])
    agent = _parent(tmp_path, mode="build", llm=llm)
    _attach(tmp_path, agent, [])

    out = agent.tools.dispatch("subagent", {
        "task": "t",
        "label": "scout",
        "tools": ["file_read", "file_read", "file_write", "run_tests"],
    })

    assert out.startswith("ok")
    child_names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert child_names == {"file_read", "file_write", "run_tests"}
    # Regression: the whitelist loop used to shadow the child-label variable,
    # so the report footer carried the last tool name instead of "scout".
    assert "[subagent 'scout'" in out


def test_subagent_tools_whitelist_rejects_unknown_names(tmp_path: Path):
    llm = ScriptedLLM([_msg("ok")])
    agent = _parent(tmp_path, mode="build", llm=llm)
    _attach(tmp_path, agent, [])

    out = agent.tools.dispatch("subagent", {"task": "t", "tools": ["file_read", "teleport"]})

    assert out.startswith("Error: tools not available for build sub-agents: teleport")
    assert "file_read" in out  # the available-tools list is included
    assert llm.calls == []  # no child was ever spawned


def test_subagent_whitelist_cannot_resurrect_hidden_tools(tmp_path: Path):
    agent = _parent(tmp_path, mode="build")
    _attach(tmp_path, agent, [])
    for banned in ("plan_write", "ask_user", "subagent"):
        out = agent.tools.dispatch("subagent", {"task": "t", "tools": [banned]})
        assert out.startswith("Error: tools not available")
        assert banned in out

    # PLAN children never get BUILD-only tools, so a PLAN parent cannot
    # whitelist them either.
    plan_agent = _parent(tmp_path, mode="plan")
    _attach(tmp_path, plan_agent, [])
    out = plan_agent.tools.dispatch("subagent", {"task": "t", "tools": ["run_shell", "run_tests"]})
    assert "run_shell" in out
    assert "run_tests" in out


def test_subagent_tools_whitelist_validation(tmp_path: Path):
    agent = _parent(tmp_path)
    _attach(tmp_path, agent, [])
    out = agent.tools.dispatch("subagent", {"task": "t", "tools": "file_read"})
    assert "tools must be an array" in out
    out = agent.tools.dispatch("subagent", {"task": "t", "tools": [5]})
    assert "tools entries must be strings" in out
    out = agent.tools.dispatch("subagent", {"task": "t", "tools": []})
    assert "at least one tool name" in out
    out = agent.tools.dispatch("subagent", {"task": "t", "tools": ["  ", ""]})
    assert "at least one tool name" in out


# --- step cap -------------------------------------------------------------------------


def test_subagent_step_cap_returns_partial_report(tmp_path: Path):
    looping = [
        _tool_call("list_dir", '{"path": "."}', content=f"partial {i}")
        for i in range(1, 4)
    ]
    llm = ScriptedLLM(looping)
    events: list[UIEvent] = []
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, events, max_steps=3)

    out = agent.tools.dispatch("subagent", {"task": "loop forever"})

    assert "partial 3" in out
    assert "step limit" in out
    assert "3 steps" in out
    # Exactly max_steps model calls: the cap fires before a fourth request.
    assert len(llm.calls) == 3


def test_subagent_step_cap_without_progress(tmp_path: Path):
    # Tool calls with no text at all: the report says so explicitly.
    silent = [_tool_call("list_dir", '{"path": "."}', content=None) for _ in range(3)]
    llm = ScriptedLLM(silent)
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, [], max_steps=3)

    out = agent.tools.dispatch("subagent", {"task": "loop"})

    assert "hit the step limit without producing a report" in out


def test_agent_run_max_steps_unit(tmp_path: Path):
    llm = ScriptedLLM([_tool_call("list_dir", '{"path": "."}') for _ in range(10)])
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path), model="test-model")
    result = agent.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}], max_steps=2)
    assert result.step_capped is True
    assert result.cancelled is False
    assert len(llm.calls) == 2


# --- cancellation ----------------------------------------------------------------------


def test_pre_cancelled_token_propagates_agent_cancelled(tmp_path: Path):
    llm = ScriptedLLM([_msg("never runs")])
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, [])
    token = CancelToken()
    token.cancel()
    agent.tools.cancel_token = token

    with pytest.raises(AgentCancelled):
        agent.tools.dispatch("subagent", {"task": "t"})
    assert llm.calls == []


def test_cancel_mid_chat_propagates_agent_cancelled(tmp_path: Path):
    token = CancelToken()
    llm = ScriptedLLM([_msg("partial")], cancel_during_chat=token)
    agent = _parent(tmp_path, llm=llm, run_id=5)
    events: list[UIEvent] = []
    _attach(tmp_path, agent, events)
    agent.tools.cancel_token = token

    with pytest.raises(AgentCancelled):
        agent.tools.dispatch("subagent", {"task": "t"})

    # Cancellation still propagates cleanly with only status events crossing.
    assert all(e.type == "status" for e in events)
    assert all(e.data.get("run_id") == 5 for e in events)


# --- report formatting ------------------------------------------------------------------


def test_report_is_char_capped(tmp_path: Path):
    llm = ScriptedLLM([_msg("x" * 5_000)])
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, [], max_report_chars=500)

    out = agent.tools.dispatch("subagent", {"task": "t"})

    assert "...[truncated]" in out
    body = out.split("\n\n[")[0]
    assert len(body) <= 500 + len("\n...[truncated]")


def test_empty_child_report_fallback(tmp_path: Path):
    # Two empty responses exhaust the empty-response retry; the child reports
    # nothing, and the runner says so instead of returning an empty tool result.
    llm = ScriptedLLM([_msg(""), _msg("")])
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, [])

    out = agent.tools.dispatch("subagent", {"task": "t"})

    assert out.startswith("The sub-agent finished without producing a report.")
    assert "[subagent '" in out


def test_label_is_cleaned_and_bounded(tmp_path: Path):
    llm = ScriptedLLM([_msg("ok")])
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, [])

    out = agent.tools.dispatch("subagent", {"task": "t", "label": "a" * 100})

    assert f"'{'a' * MAX_LABEL_CHARS}'" in out


def test_child_context_limit_uses_subagent_context(tmp_path: Path):
    agent = _parent(tmp_path, context_limit=200_000)
    runner = _attach(tmp_path, agent, [], subagent_context=96 * 1024)
    assert runner._child_context_limit() == 96 * 1024

    agent2 = _parent(tmp_path, context_limit=200_000)
    runner2 = _attach(tmp_path, agent2, [], subagent_context=0)
    assert runner2._child_context_limit() == 200_000

    agent3 = _parent(tmp_path, context_limit=0)
    runner3 = _attach(tmp_path, agent3, [], subagent_context=32_768)
    assert runner3._child_context_limit() == 32_768


# --- transcripts ------------------------------------------------------------------------


def test_transcript_saved_when_enabled(tmp_path: Path):
    llm = ScriptedLLM([_msg("ok")])
    agent = _parent(tmp_path, llm=llm)
    subs = tmp_path / "subs"
    _attach(tmp_path, agent, [], transcripts_dir=subs)

    agent.tools.dispatch("subagent", {"task": "t", "label": "my worker"})

    files = sorted(subs.glob("*.json"))
    assert len(files) == 1
    assert "my-worker" in files[0].name
    messages = json.loads(files[0].read_text(encoding="utf-8"))
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_transcript_not_saved_by_default(tmp_path: Path):
    llm = ScriptedLLM([_msg("ok")])
    agent = _parent(tmp_path, llm=llm)
    _attach(tmp_path, agent, [])

    agent.tools.dispatch("subagent", {"task": "t"})

    assert not (tmp_path / ".cody").exists()


# --- prompts ------------------------------------------------------------------------------


def test_subagent_prompt_content():
    prompt = build_subagent_prompt(Path("/ws"), mode="plan", label="researcher", project_context="Stdlib only.")
    assert "researcher" in prompt
    assert "/ws" in prompt
    assert "PLAN" in prompt
    assert "read-only research role" in prompt
    assert "cannot ask the user" in prompt
    assert "Stdlib only." in prompt

    build_prompt = build_subagent_prompt(Path("/ws"), mode="build")
    assert "BUILD" in build_prompt
    assert "modify the workspace" in build_prompt
    assert "sub-agent" in build_prompt  # default label


@pytest.mark.parametrize("mode", ["plan", "build"])
def test_parent_prompt_advertises_subagents(mode: str):
    prompt = build_system_prompt(Path("/ws"), mode=mode)
    assert "Sub-agents" in prompt
    assert "`subagent`" in prompt


# --- config ---------------------------------------------------------------------------------


def test_subagent_config_defaults_and_clamps():
    cfg = Config()
    assert cfg.subagent_max_steps == 20
    assert cfg.subagent_transcripts is False

    loaded = Config.from_dict({"subagent_max_steps": 0, "subagent_transcripts": "yes"})
    assert loaded.subagent_max_steps == 1
    assert loaded.subagent_transcripts is True

    loaded = Config.from_dict({"subagent_max_steps": 10_000})
    assert loaded.subagent_max_steps == 200


# --- model override (0.100.0) -----------------------------------------------------------------


def _caps_llm(caps: list[dict], outcomes: list | None = None) -> ScriptedLLM:
    """A ScriptedLLM whose model_capabilities() returns the given per-model
    capability dicts (name/vision/context/loaded)."""
    llm = ScriptedLLM(outcomes if outcomes is not None else [_msg("done")])
    llm.model_capabilities = lambda: caps
    return llm


def test_subagent_model_override_uses_child_model(tmp_path):
    """An explicit model override is sent as the child's request model."""
    llm = _caps_llm([
        {"name": "coder", "vision": False, "context": 8192, "loaded": True},
        {"name": "ocr-model", "vision": True, "context": 4096, "loaded": False},
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(cwd=tmp_path, mode="build"), model="coder")
    runner = SubagentRunner(agent, lambda e: None, tmp_path)

    report = runner.run("ocr this", model="ocr-model")

    assert "sub-agent" in report  # the run completed and produced a report
    assert llm.calls[0]["model"] == "ocr-model"


def test_subagent_model_override_validates_unknown(tmp_path):
    """A typo'd model id aborts with a clear message listing available models
    instead of spawning a doomed child."""
    llm = _caps_llm([
        {"name": "coder", "vision": False, "context": 8192, "loaded": True},
        {"name": "ocr-model", "vision": True, "context": 4096, "loaded": False},
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(cwd=tmp_path, mode="build"), model="coder")
    runner = SubagentRunner(agent, lambda e: None, tmp_path)

    report = runner.run("ocr this", model="typo-model")

    assert report.startswith("Error: unknown model 'typo-model'")
    assert "ocr-model" in report and "coder" in report
    assert llm.calls == []  # nothing spawned


def test_subagent_model_override_detects_child_vision(tmp_path):
    """The child's vision capability comes from the OVERRIDE model's entry,
    not inherited from the parent — a vision-capable override makes image_read
    available to the child even when the parent is not vision-capable."""
    llm = _caps_llm([
        {"name": "coder", "vision": False, "context": 8192, "loaded": True},
        {"name": "ocr-model", "vision": True, "context": 4096, "loaded": False},
    ])
    # Parent is explicitly NOT vision-capable.
    agent = Agent(llm=llm, tools=ToolRegistry(cwd=tmp_path, mode="build"), model="coder", vision_supported=False)
    runner = SubagentRunner(agent, lambda e: None, tmp_path)

    runner.run("ocr this", model="ocr-model")

    # The child advertised image_read because the override model is vision-capable.
    tool_names = [t["function"]["name"] for t in llm.calls[0]["tools"]]
    assert "image_read" in tool_names


def test_subagent_model_override_inconclusive_vision_warns(tmp_path):
    """An override model with no decisive architecture signal hides image_read
    and emits a status warning so the capability loss is not silent."""
    llm = _caps_llm([
        {"name": "coder", "vision": False, "context": 8192, "loaded": True},
        {"name": "mystery", "vision": None, "context": 4096, "loaded": False},
    ])
    agent = Agent(llm=llm, tools=ToolRegistry(cwd=tmp_path, mode="build"), model="coder", vision_supported=True)
    seen: list = []
    runner = SubagentRunner(agent, lambda e: seen.append(e), tmp_path)

    runner.run("do a thing", model="mystery")

    tool_names = [t["function"]["name"] for t in llm.calls[0]["tools"]]
    assert "image_read" not in tool_names
    warnings = [e.data.get("message", "") for e in seen if e.type == "status"]
    assert any("mystery" in m and "image_read" in m for m in warnings)


def test_subagent_model_validation_failure_is_not_unknown(tmp_path):
    """A transient failure listing models surfaces as a listing error, not a
    misleading 'unknown model' message."""
    llm = ScriptedLLM([_msg("done")])

    def boom():
        raise RuntimeError("connection refused")

    llm.model_capabilities = boom
    agent = Agent(llm=llm, tools=ToolRegistry(cwd=tmp_path, mode="build"), model="coder")
    runner = SubagentRunner(agent, lambda e: None, tmp_path)

    report = runner.run("ocr this", model="ocr-model")

    assert report.startswith("Error: could not list models")
    assert "connection refused" in report


# --- list_models tool (0.100.0) ---------------------------------------------------------------


def test_list_models_tool_output():
    from cody.tools import ToolRegistry
    caps = [
        {"name": "ocr-model", "vision": True, "context": 8192, "loaded": True},
        {"name": "text-model", "vision": False, "context": None, "loaded": False},
    ]
    registry = ToolRegistry(cwd=Path("/ws"), mode="build", list_models_fn=lambda: caps)
    names = [s["function"]["name"] for s in registry.specs()]
    assert "list_models" in names

    out = registry.dispatch("list_models", {})
    assert "ocr-model" in out and "text-model" in out
    assert "vision" in out and "ctx=8192" in out
    assert "loaded" in out and "not loaded" in out
    assert "no-vision" in out


def test_list_models_not_advertised_to_children():
    from cody.tools import ToolRegistry
    registry = ToolRegistry(cwd=Path("/ws"), mode="build", child=True, list_models_fn=lambda: [])
    names = [s["function"]["name"] for s in registry.specs()]
    assert "list_models" not in names


def test_list_models_unavailable_handler():
    from cody.tools import ToolRegistry
    # No list_models_fn wired: the tool is not registered at all.
    registry = ToolRegistry(cwd=Path("/ws"), mode="build")
    names = [s["function"]["name"] for s in registry.specs()]
    assert "list_models" not in names