"""Vision/image behaviour: attachment, advertisement gating, and the
pixel-arrival A/B probes.

Split out of the former tests/test_agent.py during the test-suite audit
(0.102.x). Shared doubles live in tests/test_agent.py.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from cody.agent import Agent
from cody.tools import ToolRegistry
from test_agent import (  # shared doubles, see that module's docstring
    FakeLLM,
    ScriptedLLM,
    ResultLLM,
    _tool_call_message,
    _spec_names,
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
