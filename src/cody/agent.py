from __future__ import annotations

import inspect
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from .images import build_multimodal_content, content_text
from .llm import LLMClient
from .runtime.cancel import AgentCancelled, CancelToken
from .tools import ToolRegistry
from .ui.base import UIEvent


@dataclass
class AgentResult:
    text: str
    messages: list[dict[str, Any]]
    cancelled: bool = False
    step_capped: bool = False
    usage: dict[str, Any] | None = None


MAX_TOOL_ARGS_RETRIES = 4
TOOL_ARGS_REPAIR_PROMPT = (
    "Your previous tool call was cut off before its JSON arguments were complete, so the server rejected it. "
    "Do not resend the same oversized payload. Split the work into several small tool calls instead. "
    "For a new or large file: call file_write with a small first chunk, then call file_write with append=true "
    "for each next chunk (keep each content argument under about 2,000 characters). "
    "For edits: use multiple small file_edit/apply_patch calls that change only the needed lines; never rewrite "
    "a whole file in one tool call. Continue from where you left off."
)

MAX_EMPTY_RESPONSE_RETRIES = 1
EMPTY_RESPONSE_RETRY_PROMPT = (
    "Your previous response contained no text. Please give a complete answer now."
)

MAX_TEXT_CONTINUATIONS = 3
TEXT_CONTINUATION_PROMPT = (
    "Your previous response was cut off by the output limit before it was complete. "
    "Continue the answer from exactly where it left off: do not repeat, restart, "
    "summarize, or acknowledge the cutoff. Resume mid-sentence if needed and finish."
)

UNKNOWN_LIMIT_COMPACT_TRIGGER_TOKENS = 24_000
UNKNOWN_LIMIT_COMPACT_TARGET_TOKENS = 12_000

# Header for the single anchored compaction summary stored in the system
# message. Later compactions update this block in place (opencode-style)
# instead of stacking new summaries.
COMPACTION_SUMMARY_HEADER = "Conversation summary (auto-compacted):\n"

# Placeholder replacing stale tool results in the request-only view
# (``tool_results_clear_after``). Self-describing so small models do not
# hallucinate the cleared content; stored sessions keep the original output.
TOOL_RESULT_CLEARED_TEMPLATE = (
    "[Tool result cleared to save context ({name}, {size}). "
    "Re-run the tool if the output is needed again.]"
)

# Structured summary template for compaction, modeled on opencode's anchored
# summaries: sectioned, terse, and lossless on exact identifiers.
COMPACTION_TEMPLATE = """Return only the structured summary in the format below. Keep the headings; omit placeholder text and any section that does not apply.

## Objective
[one or two brief sentences describing what the user is trying to accomplish]

## Important Details
[constraints, decisions, assumptions, and exact context needed to continue; otherwise "(none)"]

## Work State
### Completed
[goals that have been completed; otherwise "(none)"]
### Active
[goals currently being worked on; otherwise "(none)"]
### Blocked
[anything blocking progress, and why; otherwise "(none)"]

## Next Move
[ordered list of the next concrete actions; otherwise "(none)"]

## Relevant Files
[up to 15 files or directories another agent would need to open to continue this work, most important first, each with a brief reason. Do not list every file read or changed; otherwise "(none)"]

## Important Context
[facts the next agent cannot continue without and cannot easily find on its own; otherwise "(none)"]

Rules:
- Keep each section concise. Use terse, single-line bullets, not prose paragraphs or nested lists.
- Preserve exact file paths, symbols, commands, error strings, URLs, and identifiers.
- Carry forward only user questions or requests that remain unanswered or require further action. Do not repeat ones that newer history has answered or resolved. Preserve exact wording when carrying one forward.
- Preserve consequential workflow state, including whether changes are uncommitted, committed, pushed, under review, or merged.
- Do not reproduce file contents, code, or tool arguments verbatim.
- Do not mention the summary process or that context was compacted.
- Do not continue the task or call tools. Do not include a preamble, explanation, or other commentary."""


def _supports_chat_param(chat: Callable[..., Any], name: str) -> bool:
    """Whether ``chat`` accepts the ``name`` keyword argument."""
    try:
        return name in inspect.signature(chat).parameters
    except (TypeError, ValueError):
        return False


def _strip_image_parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Return ``messages`` with every ``image_url`` content part removed.

    The text-only twin used by the pixel-arrival A/B probe: identical
    request, no image parts. Returns ``None`` when no message carries image
    parts (nothing to probe).
    """
    out: list[dict[str, Any]] = []
    found = False
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            found = True
            text = content_text(content)
            out.append({**msg, "content": text if text else "(image removed)"})
        else:
            out.append(msg)
    return out if found else None


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        model: str,
        temperature: float = 1.0,
        verbose: bool = False,
        on_event: Callable[[UIEvent], None] | None = None,
        stream: bool = True,
        context_limit: int = 0,
        context_cap: int = 0,
        compact_threshold: float = 0.8,
        compact_keep_tokens: int = 6000,
        tool_results_clear_after: int = 5,
        output_size_percent: int = 12,
        vision_supported: bool | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.model = model
        self.temperature = temperature
        # Best-effort vision capability of the loaded model. The image_read
        # tool is only advertised when this is True (False/None hide it).
        self.vision_supported = vision_supported
        self._image_attached_noticed = False
        # Set when a request actually carried image parts; used to verify the
        # server accounted for them (a server without mmproj silently drops
        # them, which looks like a broken image_read tool to the model).
        self._request_carried_image = False
        self._request_attached_images = 0
        # A/B probe state: the server-reported prompt-token count of the real
        # (image-carrying) request and of an identical text-only twin. The
        # delta is the image's contribution to the server's own count — the
        # only reliable signal that pixels arrived, with no magic margin.
        self._image_probe_full: int | None = None
        self._image_probe_text: int | None = None
        self._image_verified = False
        self.verbose = verbose
        self.on_event = on_event
        self.stream = stream
        self.context_limit = max(0, int(context_limit or 0))
        # Soft ceiling (config ``agent_context``; 0 = server limit only). The
        # server-reported size stays the hard limit: the cap can only lower it.
        self.context_cap = max(0, int(context_cap or 0))
        if self.context_cap and self.context_limit > self.context_cap:
            self.context_limit = self.context_cap
        self._context_cap_announced = False
        self.compact_threshold = min(0.95, max(0.5, float(compact_threshold)))
        self.compact_keep_tokens = max(1024, int(compact_keep_tokens))
        self.tool_results_clear_after = min(50, max(0, int(tool_results_clear_after)))
        self.output_size_percent = min(100, max(0, int(output_size_percent)))
        self.last_usage: dict[str, Any] | None = None
        self._run_id: int = 0
        self._overflow_retry_used = False
        self._tool_args_retry_used = 0
        self._empty_response_retries = 0
        # Multi-chunk answer state: when a text answer is cut off by the output
        # cap, continuation chunks are collected in ``_answer_parts`` and merged
        # into the first chunk's assistant turn before the run finalizes.
        self._text_continuations = 0
        self._answer_parts: list[str] = []
        self._answer_merge_index = -1
        # ``self.llm`` is assigned once and never reassigned, so capability
        # detection runs once here instead of twice per agent step.
        self._llm_supports_stream_reset = _supports_chat_param(llm.chat, "on_stream_reset")
        self._llm_supports_reasoning = _supports_chat_param(llm.chat, "on_reasoning")
        # Tool schema text is stable for a given mode; cache its token estimate
        # so every step does not re-serialize the same specs.
        self._tool_spec_cache_key: tuple[str, int] | None = None
        self._tool_spec_cache_tokens: int = 0

    def emit(self, event: UIEvent) -> None:
        if self.on_event:
            if self._run_id and "run_id" not in event.data:
                event.data["run_id"] = self._run_id
            self.on_event(event)

    def set_context_cap(self, cap: int) -> None:
        """Set the soft context cap (0 = server limit only) and re-apply it."""
        self.context_cap = max(0, int(cap or 0))
        self._context_cap_announced = False
        if self.context_limit > 0:
            self.context_limit = self._apply_context_cap(self.context_limit)

    def _apply_context_cap(self, value: int) -> int:
        """Clamp a discovered/adopted context limit to ``context_cap``."""
        if self.context_cap > 0 and value > self.context_cap:
            if not self._context_cap_announced:
                self._context_cap_announced = True
                self.emit(UIEvent("info", {
                    "message": f"Capping context at {self.context_cap} tokens (agent_context).",
                }))
            return self.context_cap
        return value

    @property
    def max_output_tokens(self) -> int | None:
        """Output-token cap derived from the server-discovered context size."""
        if self.context_limit <= 0 or self.output_size_percent <= 0:
            return None
        return max(1, self.context_limit * self.output_size_percent // 100)

    def _max_tokens_for_step(self) -> int | None:
        """Output cap for the next chat call.

        After an empty response, double the budget (capped at the context
        limit) so reasoning-heavy small models have room to actually answer.
        """
        base = self.max_output_tokens
        if base is None or self._empty_response_retries <= 0:
            return base
        bumped = base * (2 ** self._empty_response_retries)
        if self.context_limit > 0:
            return min(bumped, self.context_limit)
        return bumped

    def _project_tool_results(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return a request-only view: stale tool results cleared and
        superseded reasoning stripped.

        Tool results older than the newest ``tool_results_clear_after`` are
        replaced with a short placeholder; the call record (``tool_call_id``
        and ``name``) stays intact so the transcript remains protocol-valid.
        ``reasoning_content`` is kept only on the last assistant message:
        llama.cpp templates re-inject reasoning for the current turn only
        (gpt-oss harmony), so older reasoning is ignored by the server yet
        counted by client-side estimates — stripping it keeps the request,
        the estimate, and the server aligned. The stored transcript is never
        mutated: sessions keep full tool output and reasoning for resume
        and review. ``0`` disables tool-result clearing; the reasoning
        strip always applies.
        """
        out = list(messages)
        changed = False
        keep = self.tool_results_clear_after
        if keep > 0:
            tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
            stale = tool_indices[:-keep] if len(tool_indices) > keep else []
            for i in stale:
                msg = messages[i]
                content = msg.get("content")
                if not isinstance(content, str) or not content:
                    continue
                name = str(msg.get("name") or "tool")
                size = f"{len(content) / 1024:.1f} KB" if len(content) >= 1024 else f"{len(content)} B"
                out[i] = {**msg, "content": TOOL_RESULT_CLEARED_TEMPLATE.format(name=name, size=size)}
                changed = True
        # Keep reasoning only on the last assistant message (the current
        # turn); earlier chains' CoT would be ignored by the server.
        last_assistant = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "assistant":
                last_assistant = i
                break
        for i, msg in enumerate(out):
            if i != last_assistant and msg.get("role") == "assistant" and msg.get("reasoning_content"):
                out[i] = {k: v for k, v in msg.items() if k != "reasoning_content"}
                changed = True
        return out if changed else messages

    def _request_messages(self, messages: list[dict[str, Any]], mode_reminder: str | None) -> list[dict[str, Any]]:
        """Return the request-only view: stale tool results cleared, the mode
        repeated on the latest user turn, and any pending images attached.

        The stored transcript is left untouched so projections never leak
        into session files or bias later turns. Images live only in this
        request view (re-read from disk each time), so sessions stay small.
        """
        messages = self._project_tool_results(messages)
        # Find the latest user turn to carry the mode reminder + image.
        target = -1
        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            content = msg.get("content")
            if msg.get("role") == "user" and isinstance(content, str) and content.strip():
                target = i
                break
        out = list(messages)
        if target >= 0:
            msg = out[target]
            content = msg["content"]
            if mode_reminder:
                content = content.rstrip() + "\n\n" + mode_reminder
            image_uri = self._pending_image_uri()
            if image_uri:
                # Multimodal turn: content becomes an OpenAI parts array.
                out[target] = {**msg, "content": build_multimodal_content(content, image_uri)}
                self._request_carried_image = True
            elif mode_reminder:
                out[target] = {**msg, "content": content}
        return out

    def _pending_image_uri(self) -> str | None:
        """Encode the most recent pending image as a data URI, or None.

        The image_read tool is only advertised when the model is detected
        vision-capable, so a pending image here implies a vision model; the
        one-time mmproj hint covers the server-without-mmproj case. Warnings
        are emitted as ``info`` events so they persist in the transcript
        (status-line text is ephemeral and easy to miss).
        """
        pending = getattr(self.tools, "pending_images", None)
        if not pending:
            return None
        self._request_attached_images += 1
        if not self._image_attached_noticed:
            # One-time hint on the first successful attach: a server without
            # an mmproj silently drops image parts, which looks exactly like
            # a broken image_read tool to the model.
            self._image_attached_noticed = True
            self.emit(UIEvent("info", {
                "message": "image attached to the request; if the model cannot see it, the server likely has no mmproj (multimodal projector) loaded.",
            }))
        path = pending[-1]
        from .images import encode_image

        uri = encode_image(path)
        if uri is None:
            self.emit(UIEvent("info", {
                "message": f"image not sent: could not read {path.name} (missing or unreadable).",
            }))
        return uri

    def _probe_image_pixels(self, messages: list[dict[str, Any]], result: Any) -> None:
        """Verify the server actually processed the image parts we sent.

        A controlled A/B probe: re-run the exact request that just carried
        image parts with every ``image_url`` part stripped out, and compare
        the server's own ``prompt_tokens`` for the two. The delta is the
        image's contribution to the server's count — the only signal that
        distinguishes "pixels arrived" from "pixels were silently dropped"
        (missing mmproj / non-conforming vision path). No magic margin: any
        positive delta means the image was encoded into the prompt; zero
        means it was dropped.

        Runs on the first image-carrying request only (``_image_verified``
        latches), costs one extra short request, and never touches
        ``self.last_usage`` — the probe result must not distort context
        accounting or compaction. Failures of the probe itself (network,
        server error) are silent: a missing verification is not a reason to
        block the run.
        """
        attached = self._request_attached_images
        if attached <= 0:
            return
        server_full = getattr(result, "usage", None) or {}
        server_full = server_full.get("prompt_tokens") if isinstance(server_full, dict) else None
        if not isinstance(server_full, (int, float)):
            return

        # Text-only twin: identical request, image parts removed. If removing
        # them changes nothing, the server never accounted for them.
        stripped = _strip_image_parts(messages)
        if stripped is None:
            return
        # Mirror the real step's output budget, capped short — the probe only
        # needs the server's prompt count, not a full answer. ``None`` (no
        # discovered context limit) stays ``None``, exactly as the real call.
        budget = self._max_tokens_for_step()
        probe_max_tokens = 64 if budget is None else min(budget, 64)
        try:
            text_result = self.llm.chat(
                model=self.model,
                messages=stripped,
                tools=self._advertised_tools(),
                temperature=self.temperature,
                max_tokens=probe_max_tokens,
                stream=False,
            )
        except Exception:
            return
        text_usage = getattr(text_result, "usage", None) or {}
        server_text = text_usage.get("prompt_tokens") if isinstance(text_usage, dict) else None
        if not isinstance(server_text, (int, float)):
            return
        self._image_probe_full = int(server_full)
        self._image_probe_text = int(server_text)
        delta = self._image_probe_full - self._image_probe_text
        if delta <= 0:
            self.emit(UIEvent("warning", {
                "message": (
                    "image_read warning: the request carried image parts but the server's prompt "
                    f"token count did not increase ({self._image_probe_full} with vs. "
                    f"{self._image_probe_text} without) — the server appears to have dropped the "
                    "image (missing mmproj or a non-conforming vision path). The model cannot "
                    "see the image; do not claim to have read it."
                ),
            }))
        else:
            self.emit(UIEvent("info", {
                "message": (
                    f"vision check passed: the server accounted for the attached image "
                    f"(+{delta} prompt tokens, {self._image_probe_full} with vs. "
                    f"{self._image_probe_text} without)."
                ),
            }))

    def run(self, messages: list[dict[str, Any]], cancel_token: CancelToken | None = None, run_id: int = 0, mode_reminder: str | None = None, max_steps: int | None = None) -> AgentResult:
        self._run_id = run_id
        self._overflow_retry_used = False
        self._tool_args_retry_used = 0
        self._empty_response_retries = 0
        self._text_continuations = 0
        self._answer_parts = []
        self._answer_merge_index = -1
        # Each user turn starts with a clean image slate; images attached via
        # image_read during this run persist across its steps but never leak
        # into the next turn.
        pending = getattr(self.tools, "pending_images", None)
        if pending is not None:
            pending.clear()
        self._image_attached_noticed = False
        self._image_verified = False
        self._request_attached_images = 0
        self._image_probe_full = None
        self._image_probe_text = None
        # A malformed tool call can survive in a saved session from an older
        # build (or be injected by a partial write). Some llama.cpp builds reject
        # the whole request while parsing historical tool-call arguments, which
        # makes every later turn fail. Drop such turns before the first request
        # so resuming a poisoned session recovers automatically.
        if self.sanitize_invalid_tool_calls(messages):
            self.emit(UIEvent("info", {
                "message": "Removed a malformed tool call from history.",
            }))
        try:
            step = 0
            while True:
                step += 1
                self._check_cancel(cancel_token)
                if max_steps is not None and step > max_steps:
                    # Bounded runs (e.g. sub-agents): stop instead of looping
                    # forever; the caller reports the partial result.
                    self.sanitize_transient_nudges(messages)
                    if self._answer_parts:
                        self._merge_answer_parts(messages)
                    self.emit(UIEvent("info", {
                        "message": f"Step limit reached ({max_steps}); returning the partial result.",
                    }))
                    return AgentResult(text="", messages=messages, usage=self.last_usage, step_capped=True)
                self._maybe_auto_compact(messages, cancel_token=cancel_token)
                self._check_cancel(cancel_token)
                if self.verbose:
                    print(f"[agent] step {step}")
                self.emit(UIEvent("status", {"message": "Processing...", "step": step}))
                # t0 stays None until the first generated delta arrives (content
                # or reasoning), so the generation rate excludes prompt-processing
                # time.
                stream_state = {
                    "t0": None,
                    "bytes": 0,
                    "last_usage_at": 0.0,
                    "reasoning_status_sent": False,
                    "content_started": False,
                }
                prompt_tokens = self._context_usage_before_step(messages)
                # Reset the per-step image flag; _request_messages (below) sets
                # it when this step's request actually carries image parts.
                self._request_carried_image = False

                def emit_stream_usage(now: float) -> None:
                    # Usage is UI-only telemetry; emitting it for every token
                    # floods the queue without adding visible information.
                    if stream_state["last_usage_at"] and now - stream_state["last_usage_at"] < 0.1:
                        return
                    stream_state["last_usage_at"] = now
                    est_completion = max(1, (stream_state["bytes"] + 3) // 4)
                    usage: dict[str, Any] = {
                        "prompt_tokens": None,
                        "completion_tokens": est_completion,
                        "total_tokens": None,
                        "estimated": True,
                        "streaming": True,
                        "context_limit": self.context_limit or None,
                        "context_used": prompt_tokens + est_completion,
                    }
                    # Skip the first fraction of a second: too few samples make
                    # the rate noisy. The footer simply hides tok/s until a
                    # meaningful generation sample is available.
                    elapsed = max(1e-6, now - stream_state["t0"])
                    if elapsed >= 0.5 and est_completion:
                        usage["tok_s"] = est_completion / elapsed
                    self.emit(UIEvent("usage", usage))

                def on_delta(chunk: str) -> None:
                    now = time.monotonic()
                    if stream_state["t0"] is None:
                        stream_state["t0"] = now
                    stream_state["bytes"] += len(chunk.encode("utf-8", errors="ignore"))
                    stream_state["content_started"] = True
                    self.emit(UIEvent("assistant_delta", {"text": chunk}))
                    emit_stream_usage(now)

                def on_reasoning(chunk: str) -> None:
                    now = time.monotonic()
                    if stream_state["t0"] is None:
                        stream_state["t0"] = now
                    stream_state["bytes"] += len(chunk.encode("utf-8", errors="ignore"))
                    # The first reasoning chunk marks the start of the thinking
                    # phase: switch the status from prefill ("Processing") to
                    # "Thinking" once per step. Carrying the step keeps the
                    # TUI's reasoning box; skip when content already streamed so
                    # reasoning-after-content models stay on "Generating".
                    if not stream_state["content_started"] and not stream_state["reasoning_status_sent"]:
                        stream_state["reasoning_status_sent"] = True
                        self.emit(UIEvent("status", {"message": "Thinking...", "step": step}))
                    self.emit(UIEvent("reasoning_delta", {"text": chunk}))
                    # Reasoning tokens are generated tokens too: feed the same
                    # rate meter so the footer keeps updating during thinking.
                    emit_stream_usage(now)

                def on_progress(pp: dict[str, Any]) -> None:
                    msg = self._prompt_progress_message(pp, label="Processing")
                    self.emit(UIEvent("status", {"message": msg, "step": step, "prompt_progress": pp}))
                    # Surface progress in the footer while the model is still
                    # working the prompt. Use the actual prompt size (total) for
                    # context usage so the near-limit condition is visible, and
                    # report the prompt-processing rate from the server's own
                    # processed/cache/time_ms counters (n_outputs is absent during
                    # prefill). Real streaming/final usage replaces this estimate.
                    total = int(pp["total"]) if isinstance(pp.get("total"), (int, float)) else 0
                    self.emit(UIEvent("usage", {
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "total_tokens": None,
                        "tok_s": self._prefill_tok_s(pp),
                        "estimated": True,
                        "streaming": False,
                        "context_limit": self.context_limit or None,
                        "context_used": total,
                    }))

                def on_stream_reset() -> None:
                    stream_state["t0"] = None
                    stream_state["bytes"] = 0
                    stream_state["last_usage_at"] = 0.0
                    stream_state["reasoning_status_sent"] = False
                    stream_state["content_started"] = False
                    self.emit(UIEvent("assistant_stream_reset", {}))
                    self.emit(UIEvent("reasoning_reset", {}))

                try:
                    chat_kwargs: dict[str, Any] = {
                        "model": self.model,
                        "messages": self._request_messages(messages, mode_reminder),
                        "tools": self._advertised_tools(),
                        "temperature": self.temperature,
                        "max_tokens": self._max_tokens_for_step(),
                        "stream": self.stream,
                        "on_delta": on_delta if self.stream else None,
                        "cancel_token": cancel_token,
                        "on_progress": on_progress if self.stream else None,
                    }
                    if self._llm_supports_stream_reset:
                        chat_kwargs["on_stream_reset"] = on_stream_reset
                    if self._llm_supports_reasoning:
                        chat_kwargs["on_reasoning"] = on_reasoning if self.stream else None
                    request_messages = chat_kwargs["messages"]
                    result = self.llm.chat(**chat_kwargs)
                except Exception as e:
                    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                        raise AgentCancelled("Run cancelled") from e
                    msg = str(e)
                    if "CANCELLED" in msg:
                        raise AgentCancelled("Run cancelled") from e
                    # If context overflow, compact once and retry this step.
                    if self._is_context_overflow_error(msg) and not self._overflow_retry_used:
                        self._overflow_retry_used = True
                        # The server's error is authoritative. If it names a
                        # smaller n_ctx than /v1/models reported, use that value
                        # for this retry and all later turns.
                        reported_ctx, reported_prompt = self._parse_context_overflow_limits(msg)
                        if reported_ctx and (self.context_limit <= 0 or reported_ctx < self.context_limit):
                            self.context_limit = self._apply_context_cap(reported_ctx)
                            self.emit(UIEvent("info", {
                                "message": f"Server reported a {reported_ctx}-token context limit; using it.",
                            }))
                        if reported_prompt:
                            usage = dict(self.last_usage or {})
                            usage["context_used"] = max(
                                int(usage.get("context_used") or 0),
                                reported_prompt,
                            )
                            self.last_usage = usage
                        before = self._context_usage_before_step(messages)
                        self.emit(UIEvent("status", {"message": "Compacting (context limit hit)...", "step": step}))
                        target, keep = self._compaction_budget()
                        self._compact_messages(
                            messages,
                            target_tokens=target,
                            cancel_token=cancel_token,
                            keep_tokens=keep,
                            force=True,
                        )
                        after = self._estimate_messages_tokens(messages)
                        self._emit_compaction_result(before, after, note="Auto-compacted after context limit error.")
                        continue
                    # llama.cpp returns HTTP 500 when a generated tool call's JSON
                    # arguments are cut off before the closing quote. Turn that dead
                    # end into a bounded repair instead of killing the whole run.
                    if self._is_tool_args_truncation_error(msg):
                        # The error can also come from a malformed tool call that
                        # is already in history (the model never got to generate
                        # anything). Remove it and retry immediately without
                        # spending the bounded split-retry budget.
                        if self.sanitize_invalid_tool_calls(messages):
                            self.sanitize_transient_nudges(messages)
                            self.emit(UIEvent("info", {
                                "message": "Discarded a malformed tool call from history; retrying.",
                            }))
                            continue
                        if self._tool_args_retry_used < MAX_TOOL_ARGS_RETRIES:
                            self._tool_args_retry_used += 1
                            self.emit(UIEvent("status", {
                                "message": "Tool call truncated; asking model to split it...",
                                "step": step,
                            }))
                            self.emit(UIEvent("info", {
                                "message": "Tool call arguments were truncated; requesting smaller chunks.",
                            }))
                            repair = TOOL_ARGS_REPAIR_PROMPT
                            # Include the server's reason so the model sees what failed.
                            detail = msg.strip()
                            if detail:
                                detail = re.sub(r"\s+", " ", detail)[:300]
                                repair += f"\n\nServer error: {detail}"
                            messages.append({"role": "user", "content": repair})
                            continue
                        # The repair nudges were only for this retry streak. Leaving
                        # them behind would bias the next user turn toward the same
                        # oversized tool call (and they can survive compaction).
                        self.sanitize_transient_nudges(messages)
                        raise RuntimeError(
                            "Tool call arguments were truncated repeatedly; the model could not split the "
                            "work into smaller tool calls. Try asking for the change in smaller chunks "
                            "(for files, write the first chunk then append more chunks)."
                        ) from e
                    raise
                self._check_cancel(cancel_token)
                msg = result.message
                assistant_msg = self._message_to_dict(msg)
                finish_reason = ""
                if isinstance(getattr(result, "raw", None), dict):
                    finish_reason = str(result.raw.get("finish_reason") or "")
                tool_calls = assistant_msg.get("tool_calls") or []
                truncated_call = bool(tool_calls) and (
                    finish_reason == "length"
                    or not all(self._tool_call_arguments_valid(tc) for tc in tool_calls)
                )
                if truncated_call:
                    # A streaming server can hand back a tool call whose JSON
                    # arguments were cut off mid-string, or one that hit the
                    # output cap at a syntactically valid boundary. Never persist
                    # that assistant turn: replaying it poisons every later
                    # request (llama.cpp rejects the historical arguments) and
                    # leaves the run with no way to recover except /new.
                    if self._tool_args_retry_used < MAX_TOOL_ARGS_RETRIES:
                        self._tool_args_retry_used += 1
                        self.emit(UIEvent("status", {
                            "message": "Tool call truncated; asking model to split it...",
                            "step": step,
                        }))
                        self.emit(UIEvent("info", {
                            "message": "Tool call arguments were truncated; requesting smaller chunks.",
                        }))
                        messages.append({
                            "role": "user",
                            "content": TOOL_ARGS_REPAIR_PROMPT + "\n\nThe previous tool call's JSON arguments were incomplete or invalid.",
                        })
                        continue
                    self.sanitize_transient_nudges(messages)
                    raise RuntimeError(
                        "Tool call arguments were truncated repeatedly; the model could not split the "
                        "work into smaller tool calls. Try asking for the change in smaller chunks "
                        "(for files, write the first chunk then append more chunks)."
                    )
                messages.append(assistant_msg)

                usage = self._build_usage(result, messages)
                self.last_usage = usage
                self.emit(UIEvent("usage", usage))

                # Pixel-arrival verification: the only reliable signal that
                # the server actually processed image parts is a controlled
                # A/B probe — re-run this exact request with the image parts
                # stripped and compare the server's own prompt_tokens. The
                # old margin check (server count vs a text-only estimate)
                # could never fire: the server's count always exceeds the
                # estimate by tool-schema + template overhead alone, so a
                # dropped image sailed through as "verified".
                if self._request_carried_image and not self._image_verified:
                    self._image_verified = True
                    self._probe_image_pixels(request_messages, result)

                if tool_calls:
                    # A tool call is progress: reset the empty-response streak and
                    # drop any truncation-repair nudges that helped reach this point.
                    self._empty_response_retries = 0
                    if self._answer_parts:
                        # The continuation nudge was answered with a tool call
                        # instead of more text: the multi-chunk answer ends here.
                        # Merge the chunks collected so far into one clean turn
                        # (keeping the current tool-call turn) and reset state.
                        self._merge_answer_parts(messages, end=len(messages) - 1)
                    self.sanitize_transient_nudges(messages)
                    # Every tool_call in the assistant message needs a matching
                    # tool result, even if the run is cancelled mid-batch. A
                    # partial transcript is invalid for the next request and
                    # for resumed sessions.
                    cancelled = False
                    for tc in tool_calls:
                        already_cancelled = cancelled or (
                            cancel_token is not None
                            and getattr(cancel_token, "is_cancelled", False)
                        )
                        if already_cancelled:
                            cancelled = True
                            messages.append(
                                self._cancelled_tool_message(tc, "Error: cancelled before tool dispatch")
                            )
                            continue
                        try:
                            tool_msg = self._handle_tool_call(tc, cancel_token=cancel_token)
                        except AgentCancelled:
                            cancelled = True
                            messages.append(
                                self._cancelled_tool_message(tc, "Error: cancelled after tool dispatch")
                            )
                            continue
                        messages.append(tool_msg)
                    if cancelled:
                        self._check_cancel(cancel_token)
                    continue

                content = assistant_msg.get("content") or ""
                if isinstance(content, list):
                    parts = []
                    for p in content:
                        if isinstance(p, dict) and p.get("type") == "text":
                            parts.append(p.get("text", ""))
                    content = "\n".join(parts)
                # Raw chunk boundaries matter for continuations: llama.cpp cuts
                # at token boundaries, so a continuation chunk may legitimately
                # start with whitespace that a later .strip() would eat.
                raw_text = str(content)
                text = raw_text.strip()
                if text and finish_reason == "length" and self._text_continuations < MAX_TEXT_CONTINUATIONS:
                    # The answer was cut off by the output cap mid-sentence.
                    # Ask for a continuation instead of finalizing a partial
                    # answer; chunks merge into one assistant turn at the end.
                    if not self._answer_parts:
                        # First truncated chunk: remember where this answer
                        # starts so chunks and nudges merge into one turn.
                        self._answer_merge_index = len(messages) - 1
                    self._text_continuations += 1
                    self._answer_parts.append(raw_text)
                    self.emit(UIEvent("status", {
                        "message": "Output limit hit; continuing...",
                        "step": step,
                    }))
                    self.emit(UIEvent("info", {
                        "message": "The answer hit the output limit; asking the model to continue.",
                    }))
                    messages.append({"role": "user", "content": TEXT_CONTINUATION_PROMPT})
                    continue
                if text and finish_reason == "length" and self._text_continuations >= MAX_TEXT_CONTINUATIONS:
                    # Continuation budget exhausted: finalize the partial text.
                    self.emit(UIEvent("info", {
                        "message": "The response hit the output limit and could not be continued; the answer may be incomplete.",
                    }))
                # Keep reasoning separate so it is only used after a nudge; some
                # models end a turn with reasoning but no visible content.
                reasoning_text = ""
                rc = assistant_msg.get("reasoning_content")
                if isinstance(rc, str) and rc.strip():
                    reasoning_text = rc.strip()
                # Small models sometimes finish a step with no content, no tool
                # calls and no usable reasoning, ending the run as "(no text
                # response)". Retry the current empty streak with a nudge (and a
                # larger output budget via _max_tokens_for_step). The streak is
                # reset whenever the model makes progress with a tool call, so a
                # long run can recover from more than one isolated empty turn.
                if not text and self._empty_response_retries < MAX_EMPTY_RESPONSE_RETRIES:
                    self._empty_response_retries += 1
                    # Drop the empty assistant turn so history stays clean.
                    if messages and messages[-1] is assistant_msg:
                        messages.pop()
                    if finish_reason == "length":
                        self.emit(UIEvent("status", {
                            "message": "Output limit hit; retrying with a larger budget...",
                            "step": step,
                        }))
                        self.emit(UIEvent("info", {
                            "message": "The response hit the output limit before producing text; retrying with a larger budget.",
                        }))
                    else:
                        self.emit(UIEvent("status", {
                            "message": "Empty response; asking the model to continue...",
                            "step": step,
                        }))
                        self.emit(UIEvent("info", {
                            "message": "The model returned no text; retrying with a nudge.",
                        }))
                    messages.append({"role": "user", "content": EMPTY_RESPONSE_RETRY_PROMPT})
                    continue
                if not text and reasoning_text:
                    # Last resort: surface reasoning rather than losing a turn
                    # from a model that only emitted reasoning_content.
                    text = reasoning_text
                    assistant_msg["content"] = reasoning_text
                if not text:
                    # Do not persist an abandoned empty assistant turn; it
                    # biases the next request toward another empty response.
                    if messages and messages[-1] is assistant_msg:
                        messages.pop()
                if self._answer_parts:
                    # Fold every continuation chunk (plus this final one) into
                    # the first chunk's assistant turn, dropping the chunk
                    # turns and continuation nudges in one replacement.
                    text = self._merge_answer_parts(messages, tail_text=raw_text)
                # Any completed answer means truncation-repair nudges are no
                # longer relevant (including reasoning-only/empty fallbacks).
                self.sanitize_transient_nudges(messages)
                self.emit(UIEvent("assistant_message", {"text": text}))
                return AgentResult(text=text, messages=messages, usage=usage)
        except AgentCancelled:
            # Transient repair nudges must not leak into persisted history.
            self.sanitize_transient_nudges(messages)
            self.emit(UIEvent("status", {"message": "Cancelled"}))
            self.emit(UIEvent("cancelled", {}))
            return AgentResult(text="", messages=messages, cancelled=True, usage=self.last_usage)
        except Exception:
            # Keep history clean on unexpected failures too (e.g. truncation
            # exhaustion already cleaned up, but be defensive).
            self.sanitize_transient_nudges(messages)
            raise

    @staticmethod
    def _prefill_tok_s(pp: dict[str, Any]) -> float:
        """Prompt-processing throughput from llama.cpp's prompt_progress.

        llama.cpp reports ``processed`` (prompt tokens evaluated so far,
        including ``cache``) and ``time_ms`` spent evaluating them. The live
        rate is new tokens over elapsed time, matching the server log's own
        "tokens per second".
        """
        processed = pp.get("processed")
        time_ms = pp.get("time_ms")
        if not isinstance(processed, (int, float)) or not isinstance(time_ms, (int, float)) or time_ms <= 0:
            return 0.0
        cache = pp.get("cache")
        cached = float(cache) if isinstance(cache, (int, float)) else 0.0
        new_tokens = float(processed) - cached
        if new_tokens <= 0:
            return 0.0
        return new_tokens / (float(time_ms) / 1000.0)

    @staticmethod
    def _prompt_progress_message(pp: dict[str, Any], label: str = "Processing") -> str:
        total = pp.get("total")
        processed = pp.get("processed")
        cache = pp.get("cache")
        time_ms = pp.get("time_ms")
        msg = f"{label} ▱▱▱▱▱▱▱▱▱▱"
        try:
            total_i = int(total) if isinstance(total, (int, float)) else 0
            proc_i = int(processed) if isinstance(processed, (int, float)) else 0
            cache_i = int(cache) if isinstance(cache, (int, float)) else 0
            t_s = float(time_ms) / 1000.0 if isinstance(time_ms, (int, float)) else 0.0
            if total_i > 0:
                denom = total_i - cache_i
                if denom <= 0:
                    frac = 1.0
                else:
                    frac = max(0.0, min(1.0, (proc_i - cache_i) / denom))
                filled = int(round(frac * 10))
                filled = max(0, min(10, filled))
                bar = "▰" * filled + "▱" * (10 - filled)
                stats = f"{proc_i}/{total_i}"
                if cache_i > 0:
                    stats += f" cache {cache_i}"
                if t_s > 0:
                    stats += f" {t_s:.1f}s"
                msg = f"{label} {bar} {stats}"
        except Exception:
            pass
        return msg

    def _check_cancel(self, cancel_token: CancelToken | None) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

    @staticmethod
    def _cancelled_tool_message(tc: dict[str, Any], content: str) -> dict[str, Any]:
        """Synthetic tool result so a cancelled batch stays protocol-valid."""
        fn = tc.get("function") or {}
        return {
            "role": "tool",
            "tool_call_id": tc.get("id", "tool_call"),
            "name": fn.get("name", ""),
            "content": content,
        }

    def _handle_tool_call(self, tc: dict[str, Any], cancel_token: CancelToken | None = None) -> dict[str, Any]:
        self._check_cancel(cancel_token)
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        arguments = fn.get("arguments", "{}")
        call_id = tc.get("id", "tool_call")

        if self.verbose:
            print(f"[tool] {name} {arguments}")
        self.emit(UIEvent("tool_call", {"name": name, "arguments": arguments, "id": call_id}))
        # image_read is only advertised when the model is detected
        # vision-capable; refuse a stale call from a saved/older session.
        if name == "image_read" and self.vision_supported is not True:
            output = (
                "Error: image_read is unavailable — the loaded model is not "
                "detected as vision-capable."
            )
            if self.verbose:
                print(f"[tool result] {output}")
            self.emit(UIEvent("tool_result", {"name": name, "id": call_id, "output": output}))
            return {"role": "tool", "tool_call_id": call_id, "content": output}
        prev_token = getattr(self.tools, "cancel_token", None)
        self.tools.cancel_token = cancel_token
        try:
            output = self.tools.dispatch(name, arguments)
        except AgentCancelled:
            # Preserve message integrity: never leave tool_call without tool response.
            output = "Error: cancelled after tool dispatch"
            if self.verbose:
                print(f"[tool result] {output}")
            self.emit(UIEvent("tool_result", {"name": name, "id": call_id, "output": output}))
            raise
        finally:
            self.tools.cancel_token = prev_token
        if self.verbose:
            preview = output if len(output) < 500 else output[:500] + "..."
            print(f"[tool result] {preview}")
        self.emit(UIEvent("tool_result", {"name": name, "id": call_id, "output": output}))

        return {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": output,
        }

    @staticmethod
    def _message_to_dict(msg: Any) -> dict[str, Any]:
        data = Agent._to_plain(msg)
        if not isinstance(data, dict):
            data = {
                "role": getattr(msg, "role", "assistant"),
                "content": getattr(msg, "content", ""),
                "tool_calls": getattr(msg, "tool_calls", None),
            }

        tool_calls = data.get("tool_calls")
        if isinstance(tool_calls, list):
            norm = []
            for tc in tool_calls:
                tc_plain = Agent._to_plain(tc)
                if isinstance(tc_plain, dict):
                    fn = tc_plain.get("function")
                    fn_plain = Agent._to_plain(fn)
                    if isinstance(fn_plain, dict):
                        tc_plain["function"] = fn_plain
                    norm.append(tc_plain)
            data["tool_calls"] = norm
        # Preserve reasoning_content for model compatibility, but it should not be surfaced as normal content.
        return {k: v for k, v in data.items() if v is not None}

    @staticmethod
    def _to_plain(obj: Any) -> Any:
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        if isinstance(obj, dict):
            return {k: Agent._to_plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [Agent._to_plain(v) for v in obj]
        if hasattr(obj, "model_dump"):
            try:
                return Agent._to_plain(obj.model_dump())
            except Exception:
                pass
        if hasattr(obj, "__dict__"):
            try:
                return {k: Agent._to_plain(v) for k, v in vars(obj).items() if not k.startswith("_")}
            except Exception:
                pass
        return str(obj)


    # --- context/usage/compaction helpers ---

    @staticmethod
    def _estimate_text_tokens(text: str) -> int:
        if not text:
            return 0
        # Rough, model-agnostic heuristic. Used only when API usage is missing.
        return max(1, (len(text.encode("utf-8", errors="ignore")) + 3) // 4)

    @classmethod
    def _estimate_messages_tokens(cls, messages: list[dict[str, Any]]) -> int:
        total = 0
        for msg in messages:
            total += 4
            for k, v in msg.items():
                if isinstance(v, str):
                    total += cls._estimate_text_tokens(v)
                elif isinstance(v, (list, dict)):
                    try:
                        total += cls._estimate_text_tokens(json.dumps(v, ensure_ascii=False))
                    except Exception:
                        total += cls._estimate_text_tokens(str(v))
                elif v is not None:
                    total += cls._estimate_text_tokens(str(v))
        return max(1, total)

    def _build_usage(self, result: Any, messages: list[dict[str, Any]]) -> dict[str, Any]:
        usage = dict(getattr(result, "usage", None) or {})
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        estimated = False
        if prompt is None:
            prompt = self._estimate_messages_tokens(self._project_tool_results(messages[:-1])) if messages else 0
            estimated = True
        if completion is None:
            last = messages[-1] if messages else {}
            completion = self._estimate_text_tokens(json.dumps(last, ensure_ascii=False))
            estimated = True
        if total is None:
            total = int(prompt) + int(completion)
            estimated = True
        elapsed = float(getattr(result, "elapsed_s", 0.0) or 0.0)
        timings = usage.get("timings") if isinstance(usage.get("timings"), dict) else {}
        tok_s = 0.0
        predicted_per_second = timings.get("predicted_per_second") if isinstance(timings, dict) else None
        predicted_n = timings.get("predicted_n") if isinstance(timings, dict) else None
        predicted_ms = timings.get("predicted_ms") if isinstance(timings, dict) else None
        if isinstance(predicted_per_second, (int, float)) and predicted_per_second > 0:
            tok_s = float(predicted_per_second)
        elif isinstance(predicted_n, (int, float)) and isinstance(predicted_ms, (int, float)) and predicted_ms > 0:
            tok_s = float(predicted_n) / (float(predicted_ms) / 1000.0)
        elif elapsed > 0:
            tok_s = float(completion) / elapsed
        limit = self.context_limit or self._detect_context_limit(result)
        if limit and not self.context_limit:
            self.context_limit = self._apply_context_cap(limit)
        # When estimating, include tool-schema overhead so the context% does not read low for
        # tool-capable models. Server-reported usage already includes it, so only add it on the
        # estimated path.
        overhead = self._tool_spec_tokens() if estimated else 0
        context_used = int(prompt) + int(completion) + overhead
        pct = (context_used / limit * 100.0) if limit else None
        return {
            "prompt_tokens": int(prompt),
            "completion_tokens": int(completion),
            "total_tokens": int(total),
            "elapsed_s": elapsed,
            "tok_s": tok_s,
            "estimated": estimated,
            "streaming": False,
            "context_limit": limit or None,
            "context_used": context_used,
            "context_pct": pct,
            "timings": timings or None,
        }

    @staticmethod
    def _extract_context_limit_from_model_info(info: dict[str, Any]) -> int | None:
        if not isinstance(info, dict):
            return None
        # Prefer effective runtime context for loaded llama.cpp router models.
        meta = info.get("meta") if isinstance(info.get("meta"), dict) else {}
        for v in (meta.get("n_ctx"), info.get("n_ctx")):
            if isinstance(v, (int, float)) and 1024 <= int(v) <= 2_000_000:
                return int(v)
        status = info.get("status") if isinstance(info.get("status"), dict) else {}
        args = status.get("args") if isinstance(status.get("args"), list) else []
        for i, a in enumerate(args):
            if a == "--ctx-size" and i + 1 < len(args):
                try:
                    v = int(args[i + 1])
                    if 1024 <= v <= 2_000_000:
                        return v
                except Exception:
                    pass
        preset = status.get("preset")
        if isinstance(preset, str):
            m = re.search(r"(?mi)^\s*ctx-size\s*=\s*(\d+)\s*$", preset)
            if m:
                try:
                    v = int(m.group(1))
                    if 1024 <= v <= 2_000_000:
                        return v
                except Exception:
                    pass
        for v in (meta.get("n_ctx_train"), info.get("context_length"), info.get("max_context_length")):
            if isinstance(v, (int, float)) and 1024 <= int(v) <= 2_000_000:
                return int(v)
        return None

    def set_context_limit_from_models(self, models: list[dict[str, Any]], model_id: str) -> int | None:
        for info in models:
            if not isinstance(info, dict):
                continue
            if str(info.get("id", "")) != model_id:
                continue
            limit = self._extract_context_limit_from_model_info(info)
            if limit:
                self.context_limit = self._apply_context_cap(limit)
            return limit
        return None

    def _detect_context_limit(self, result: Any) -> int | None:
        raw = getattr(result, "raw", None)
        preferred: list[int] = []
        fallback: list[int] = []
        def walk(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    lk = str(k).lower()
                    if lk == "n_ctx" and isinstance(v, (int, float)):
                        preferred.append(int(v))
                    elif lk in {"context_length", "max_context_length", "n_ctx_train", "max_model_len"} and isinstance(v, (int, float)):
                        fallback.append(int(v))
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(raw)
        preferred = [c for c in preferred if 1024 <= c <= 2_000_000]
        fallback = [c for c in fallback if 1024 <= c <= 2_000_000]
        return max(preferred) if preferred else (max(fallback) if fallback else None)

    def _advertised_tools(self) -> list[dict[str, Any]]:
        """Tool specs advertised to the model, minus image_read when the
        loaded model is not detected vision-capable (False/None hide it)."""
        specs = self.tools.specs()
        if self.vision_supported is True:
            return specs
        return [s for s in specs if s.get("function", {}).get("name") != "image_read"]

    def _tool_spec_tokens(self) -> int:
        """Estimated prompt overhead from the advertised tool schemas."""
        if self.tools is None:
            return 0
        key = (
            getattr(self.tools, "mode", ""),
            id(getattr(self.tools, "ask_user", None)),
            self.vision_supported,
        )
        if self._tool_spec_cache_key == key:
            return self._tool_spec_cache_tokens
        tokens = 0
        try:
            specs = self._advertised_tools()
            if specs:
                tokens = self._estimate_text_tokens(json.dumps(specs, ensure_ascii=False))
        except Exception:
            tokens = 0
        self._tool_spec_cache_key = key
        self._tool_spec_cache_tokens = tokens
        return tokens

    def _context_usage_before_step(self, messages: list[dict[str, Any]]) -> int:
        """Best available estimate of the next request's prompt size.

        Server-reported usage is preferred because it includes system prompt and
        tool schemas, which are not present in the message list. The message
        estimate (plus tool schemas) is a conservative floor.
        """
        # Estimate on the projected (request-only) view so the auto-compact
        # trigger reflects the size the server will actually receive.
        est = self._estimate_messages_tokens(self._project_tool_results(messages)) + self._tool_spec_tokens()
        if isinstance(self.last_usage, dict):
            for key in ("context_used", "prompt_tokens", "total_tokens"):
                value = self.last_usage.get(key)
                if isinstance(value, (int, float)) and value > 0:
                    est = max(est, int(value))
        return est

    @staticmethod
    def _is_context_overflow_error(message: str) -> bool:
        low = str(message).lower()
        markers = (
            "context length", "context size", "context window", "context limit",
            "exceeds context", "exceeded context", "max context", "maximum context",
            "too many tokens", "token limit", "request too large", "n_ctx",
        )
        return any(marker in low for marker in markers)

    @staticmethod
    def _parse_context_overflow_limits(message: str) -> tuple[int | None, int | None]:
        """Extract ``n_ctx`` / ``n_prompt_tokens`` from a server overflow error."""
        text = str(message)

        def first_number(patterns: tuple[str, ...]) -> int | None:
            for pattern in patterns:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if not match:
                    continue
                try:
                    return int(match.group(1))
                except (TypeError, ValueError):
                    continue
            return None

        n_ctx = first_number((
            r'"n_ctx"\s*:\s*(\d+)',
            r'\bn_ctx\b\s*[:=]\s*(\d+)',
            r'exceeds\s+the\s+available\s+context\s+size\s*\((\d+)',
            r'context\s+(?:size|window|length)\s*(?:of|is|:|\()\s*(\d+)',
        ))
        prompt_tokens = first_number((
            r'"n_prompt_tokens"\s*:\s*(\d+)',
            r'\bn_prompt_tokens\b\s*[:=]\s*(\d+)',
            r'\bprompt\s+(?:tokens|size)\b\s*[:=]?\s*(\d+)',
        ))
        if n_ctx is not None and not 1024 <= n_ctx <= 2_000_000:
            n_ctx = None
        if prompt_tokens is not None and prompt_tokens <= 0:
            prompt_tokens = None
        return n_ctx, prompt_tokens

    @staticmethod
    def _is_tool_args_truncation_error(message: str) -> bool:
        low = str(message).lower()
        if "failed to parse tool call arguments as json" not in low:
            return False
        return any(marker in low for marker in (
            "missing closing quote",
            "unexpected end of input",
            "parse_error.101",
            "unterminated string",
        ))

    @staticmethod
    def _tool_call_arguments_valid(tc: Any) -> bool:
        """Whether a tool call has a usable name and JSON-object arguments.

        Whitespace-only argument strings are not valid JSON (dispatch treats a
        missing/empty payload as ``{}``, but a stored whitespace string would be
        replayed verbatim and can poison later requests). Only an actually empty
        string is accepted as the no-args shorthand.
        """
        if not isinstance(tc, dict):
            return False
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False
        if not str(fn.get("name") or "").strip():
            return False
        arguments = fn.get("arguments", "{}")
        if isinstance(arguments, dict):
            return True
        if not isinstance(arguments, str):
            return False
        if arguments == "":
            return True
        if not arguments.strip():
            return False
        try:
            parsed = json.loads(arguments)
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(parsed, dict)

    @staticmethod
    def sanitize_invalid_tool_calls(messages: list[dict[str, Any]]) -> bool:
        """Remove assistant tool calls with invalid JSON arguments.

        A malformed tool call left in history poisons later requests: some
        llama.cpp builds reject the whole request while parsing historical tool
        call arguments, so the model never gets a chance to generate a new
        answer. Drop the bad assistant turn together with the tool results that
        answered it, keeping the transcript protocol-valid. Returns True when
        history changed.
        """
        if not messages:
            return False
        cleaned: list[dict[str, Any]] = []
        removed_ids: set[str] = set()
        changed = False
        i = 0
        total = len(messages)
        while i < total:
            msg = messages[i]
            if msg.get("role") == "assistant":
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list) and tool_calls:
                    if any(not Agent._tool_call_arguments_valid(tc) for tc in tool_calls):
                        changed = True
                        for tc in tool_calls:
                            call_id = tc.get("id") if isinstance(tc, dict) else None
                            if isinstance(call_id, str) and call_id:
                                removed_ids.add(call_id)
                        # Drop the malformed assistant turn and the contiguous
                        # tool results that answer it. Stragglers are removed by
                        # the id check below.
                        i += 1
                        while i < total and messages[i].get("role") == "tool":
                            i += 1
                        continue
            if msg.get("role") == "tool":
                call_id = msg.get("tool_call_id")
                if isinstance(call_id, str) and call_id in removed_ids:
                    changed = True
                    i += 1
                    continue
            cleaned.append(msg)
            i += 1
        if changed:
            messages[:] = cleaned
        return changed

    def _merge_answer_parts(self, messages: list[dict[str, Any]], end: int | None = None, tail_text: str = "") -> str:
        """Fold collected continuation chunks into one assistant turn.

        Replaces ``messages[idx:end]`` (the first chunk turn, every chunk
        turn, and the continuation nudges between them) with a single
        assistant turn carrying the combined text. Returns the combined text
        ("" when there is nothing to merge). Resets the per-answer state.
        """
        if not self._answer_parts:
            return ""
        idx = self._answer_merge_index
        if not (0 <= idx < len(messages)):
            idx = max(0, len(messages) - 1)
        if end is None:
            end = len(messages)
        combined = "".join(self._answer_parts) + tail_text
        merged: dict[str, Any] = {"role": "assistant", "content": combined}
        # Keep extra fields (e.g. reasoning_content) from the first chunk turn.
        first = messages[idx] if isinstance(messages[idx], dict) else {}
        for key, value in first.items():
            if key not in ("role", "content"):
                merged.setdefault(key, value)
        messages[idx:end] = [merged]
        self._answer_parts = []
        self._answer_merge_index = -1
        self._text_continuations = 0
        return combined

    @staticmethod
    def _is_transient_nudge_message(msg: dict[str, Any]) -> bool:
        """Return True for retry nudges that must not persist in history."""
        if msg.get("role") != "user":
            return False
        content = msg.get("content")
        if not isinstance(content, str):
            return False
        return (
            content.startswith(TOOL_ARGS_REPAIR_PROMPT)
            or content.startswith(EMPTY_RESPONSE_RETRY_PROMPT)
            or content.startswith(TEXT_CONTINUATION_PROMPT)
        )

    @staticmethod
    def sanitize_transient_nudges(messages: list[dict[str, Any]]) -> None:
        """Remove transient retry nudges from message history.

        These messages are added while recovering from a truncated tool call or
        an empty response. They must not leak into the saved/resumed session or
        into later user turns: once the retry streak ends (success or exhaustion)
        they are only stale noise that can bias the model into repeating the same
        failed pattern. Session loading also calls this to clean older saves.
        """
        if any(Agent._is_transient_nudge_message(m) for m in messages):
            messages[:] = [m for m in messages if not Agent._is_transient_nudge_message(m)]

    def _prompt_token_budget(self) -> int:
        """Tokens available for the prompt after reserving room for generation."""
        if self.context_limit <= 0:
            return 0
        reserve = self.max_output_tokens or 0
        return max(256, self.context_limit - reserve)

    def _compact_trigger_tokens(self) -> int:
        budget = self._prompt_token_budget()
        if budget <= 0:
            return 0
        return max(256, int(budget * self.compact_threshold))

    def _compaction_budget(self) -> tuple[int, int]:
        """Return the (target, keep) token budget shared by both compaction paths."""
        limit = self.context_limit
        if limit <= 0:
            return UNKNOWN_LIMIT_COMPACT_TARGET_TOKENS, self.compact_keep_tokens
        trigger = self._compact_trigger_tokens()
        keep = min(self.compact_keep_tokens, max(4_000, limit // 4))
        target = max(1024, trigger - keep)
        return target, keep

    def _run_compaction(
        self,
        messages: list[dict[str, Any]],
        *,
        cancel_token: CancelToken | None = None,
        before: int | None = None,
        force: bool = False,
    ) -> tuple[int, int]:
        if before is None:
            before = self._context_usage_before_step(messages)
        self.emit(UIEvent("status", {"message": "Compacting context...", "step": 1}))
        target, keep = self._compaction_budget()
        self._compact_messages(
            messages,
            target_tokens=target,
            cancel_token=cancel_token,
            keep_tokens=keep,
            force=force,
        )
        after = self._estimate_messages_tokens(messages)
        self._emit_compaction_result(before, after)
        return before, after

    def _maybe_auto_compact(self, messages: list[dict[str, Any]], cancel_token: CancelToken | None = None) -> None:
        limit = self.context_limit
        used = self._context_usage_before_step(messages)
        # If we don't know the limit, use a conservative heuristic to avoid runaway growth.
        if limit:
            # Compact at the configured fraction of the prompt budget. The
            # budget subtracts the output reserve so compaction cannot leave a
            # prompt that still overflows once generation starts.
            if used < self._compact_trigger_tokens():
                return
        elif used < UNKNOWN_LIMIT_COMPACT_TRIGGER_TOKENS:
            return
        self._run_compaction(messages, cancel_token=cancel_token, before=used)

    def _emit_compaction_result(self, before: int, after: int, note: str | None = None) -> None:
        if note:
            self.emit(UIEvent("info", {"message": note}))
        self.emit(UIEvent("info", {"message": f"Compacted context: ~{before} -> ~{after} tokens"}))
        usage = {
            "prompt_tokens": after,
            "completion_tokens": 0,
            "total_tokens": after,
            "elapsed_s": 0.0,
            "tok_s": 0.0,
            "estimated": True,
            "streaming": False,
            "context_limit": self.context_limit or None,
            "context_used": after,
            "context_pct": (after / self.context_limit * 100.0) if self.context_limit else None,
        }
        # Replace stale server usage so the next step doesn't compact repeatedly.
        self.last_usage = usage
        self.emit(UIEvent("usage", usage))

    def compact(self, messages: list[dict[str, Any]], cancel_token: CancelToken | None = None, run_id: int = 0) -> dict[str, Any]:
        prev_run_id = self._run_id
        self._run_id = run_id or self._run_id
        try:
            before, after = self._run_compaction(messages, cancel_token=cancel_token, force=True)
            return {"before_tokens": before, "after_tokens": after, "estimated": True}
        finally:
            self._run_id = prev_run_id

    def _compact_messages(self, messages: list[dict[str, Any]], *, target_tokens: int, cancel_token: CancelToken | None = None, keep_tokens: int = 6000, force: bool = False) -> None:
        if len(messages) <= 2 and not force:
            return
        system = messages[0] if messages and messages[0].get("role") == "system" else {"role": "system", "content": ""}
        body = messages[1:]
        # Keep recent tail by token budget.
        tail: list[dict[str, Any]] = []
        tail_tokens = 0
        for msg in reversed(body):
            t = self._estimate_messages_tokens([msg])
            if tail and tail_tokens + t > keep_tokens:
                break
            tail.append(msg)
            tail_tokens += t
            if tail_tokens >= keep_tokens and len(tail) >= 2:
                break
        tail.reverse()
        cut = len(body) - len(tail)
        def tool_call_ids(msg: dict[str, Any]) -> set[str]:
            ids: set[str] = set()
            for tc in msg.get("tool_calls") or [] if isinstance(msg.get("tool_calls"), list) else []:
                if isinstance(tc, dict):
                    tid = tc.get("id")
                    if isinstance(tid, str) and tid:
                        ids.add(tid)
            return ids
        # Keep tool-call groups intact: the tail is a suffix and each
        # assistant's results follow it immediately, so walking the boundary
        # left across consecutive tool results lands on the issuing
        # assistant with its whole group inside the tail. Never walk past an
        # assistant — its results always lie to its right, hence already
        # inside the suffix tail. (An earlier version also pulled left
        # through assistants whose results were in the tail; that is always
        # true, so the boundary chained back to the last user message and
        # tool-heavy sessions kept nearly their whole history.)
        while 0 < cut < len(body) and body[cut].get("role") == "tool":
            cut -= 1
        if cut <= 0 and not force:
            return
        tail = body[cut:]
        old = body[:cut]
        if not old and not force:
            return

        # Anchored summary: update the existing block in place instead of
        # appending a second one. Legacy saves may contain stacked blocks; all
        # content after the first header is treated as the anchored summary and
        # the update prompt consolidates them.
        system_content = str(system.get("content", "") or "")
        if COMPACTION_SUMMARY_HEADER in system_content:
            base_content, previous_summary = system_content.split(COMPACTION_SUMMARY_HEADER, 1)
            previous_summary = previous_summary.strip() or None
        else:
            base_content = system_content
            previous_summary = None
        base_content = base_content.rstrip()

        summary = self._summarize_for_compaction(old, cancel_token=cancel_token, previous_summary=previous_summary)
        # Keep a single leading system message: strict Jinja chat templates (e.g.
        # Qwen) reject a second system message later in the transcript.
        merged_system = dict(system)
        merged_system["content"] = (base_content + "\n\n" + COMPACTION_SUMMARY_HEADER + summary.strip()).strip()
        new_messages = [merged_system] + tail
        # If still too large, drop oldest tail but keep tool-call groups intact.
        # The target covers the whole prompt, so reserve the tool-schema
        # overhead when measuring the messages themselves.
        tool_tokens = self._tool_spec_tokens()
        total = self._estimate_messages_tokens(new_messages) + tool_tokens
        while total > target_tokens and len(new_messages) > 3:
            drop_idx = 2
            # don't drop a tool response without its group; drop whole group
            msg = new_messages[drop_idx]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                start = drop_idx
                ids = tool_call_ids(msg)
            elif msg.get("role") == "tool":
                # A tool result at the trim boundary means its owning assistant
                # is earlier in the tail (common: [system, assistant+calls, tool, ...]).
                # Drop the whole group so we never orphan tool_calls.
                start = drop_idx
                ids = set()
                call_id = msg.get("tool_call_id")
                for i in range(drop_idx - 1, 0, -1):
                    prev = new_messages[i]
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        prev_ids = tool_call_ids(prev)
                        if not isinstance(call_id, str) or not call_id or call_id in prev_ids:
                            start = i
                            ids = prev_ids
                        break
                    if prev.get("role") != "tool":
                        break
                if start == drop_idx:
                    ids = {call_id} if isinstance(call_id, str) and call_id else set()
            else:
                start = drop_idx
                ids = set()

            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                end = start + 1
                while end < len(new_messages) and new_messages[end].get("role") == "tool":
                    tcid = new_messages[end].get("tool_call_id")
                    if ids and (not isinstance(tcid, str) or tcid not in ids):
                        break
                    end += 1
                total -= self._estimate_messages_tokens(new_messages[start:end])
                del new_messages[start:end]
            elif start != drop_idx or (msg.get("role") == "tool" and ids):
                end = start + 1
                while end < len(new_messages) and new_messages[end].get("role") == "tool":
                    tcid = new_messages[end].get("tool_call_id")
                    if ids and (not isinstance(tcid, str) or tcid not in ids):
                        break
                    end += 1
                total -= self._estimate_messages_tokens(new_messages[start:end])
                del new_messages[start:end]
            else:
                total -= self._estimate_messages_tokens([new_messages[drop_idx]])
                new_messages.pop(drop_idx)
        # Strip superseded reasoning from the retained tail ("strip the
        # thinking from the turns you reinsert"): the TUI never re-renders
        # stored reasoning, so this is display-lossless and keeps resumed
        # sessions small. The last assistant turn keeps its reasoning —
        # llama.cpp templates re-inject only the current turn's CoT (gpt-oss
        # harmony), matching the request projection.
        last_assistant = -1
        for i in range(len(new_messages) - 1, -1, -1):
            if new_messages[i].get("role") == "assistant":
                last_assistant = i
                break
        for i, msg in enumerate(new_messages):
            if i != last_assistant and msg.get("role") == "assistant" and msg.get("reasoning_content"):
                new_messages[i] = {k: v for k, v in msg.items() if k != "reasoning_content"}
        messages[:] = new_messages

    @staticmethod
    def _compaction_outline(messages: list[dict[str, Any]], max_chars: int = 12_000) -> str:
        """Bounded, readable transcript outline for the compaction summarizer.

        Avoid dumping raw JSON and slicing it mid-string: that can leave broken
        code fragments in the summary and encourage oversized tool calls later.
        """
        lines: list[str] = []
        used = 0
        for msg in messages[-40:]:
            role = str(msg.get("role", "?"))
            content = msg.get("content", "")
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False)
            content = str(content).replace("\r", " ").replace("\n", " ")
            if len(content) > 600:
                content = content[:600] + "..."
            parts = [f"- {role}: {content}"]
            calls = msg.get("tool_calls")
            if isinstance(calls, list) and calls:
                names = []
                for tc in calls:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict) and fn.get("name"):
                            names.append(str(fn["name"]))
                if names:
                    parts.append("  tools: " + ", ".join(names))
            block = "\n".join(parts)
            if used + len(block) > max_chars:
                break
            lines.append(block)
            used += len(block)
        return "\n".join(lines)

    def _summarize_for_compaction(
        self,
        messages: list[dict[str, Any]],
        cancel_token: CancelToken | None = None,
        previous_summary: str | None = None,
    ) -> str:
        # Best-effort summarization using the model; fallback to deterministic summary.
        try:
            self._check_cancel(cancel_token)
            outline = self._compaction_outline(messages)
            if previous_summary:
                # Anchored update: merge the newly-aged messages into the
                # existing summary instead of starting fresh.
                framing = (
                    "Update the anchored summary below using the conversation above. "
                    "Preserve still-true details, remove stale details, and merge in the new facts."
                )
                user_content = (
                    "Anchored summary so far:\n"
                    f"{previous_summary}\n\n"
                    "Conversation since that summary:\n"
                    f"{outline}"
                )
            else:
                framing = (
                    "You MUST summarize the conversation above into a structured summary "
                    "that will be given to another agent to resume the work."
                )
                user_content = outline
            prompt = [
                {"role": "system", "content": f"{framing}\n\n{COMPACTION_TEMPLATE}"},
                {"role": "user", "content": user_content},
            ]
            self.emit(UIEvent("status", {"message": "Compacting ▱▱▱▱▱▱▱▱▱▱", "step": 1}))

            def on_progress(pp: dict[str, Any]) -> None:
                msg = self._prompt_progress_message(pp, label="Compacting")
                self.emit(UIEvent("status", {"message": msg, "step": 1, "prompt_progress": pp}))
                # Rate-only usage: compaction must not clobber the session's
                # context numbers with the summarizer prompt's size.
                self.emit(UIEvent("usage", {
                    "tok_s": self._prefill_tok_s(pp),
                    "estimated": True,
                    "streaming": False,
                }))

            summary_state = {"text": "", "t0": None}

            def on_delta(chunk: str) -> None:
                summary_state["text"] += chunk
                now = time.monotonic()
                if summary_state["t0"] is None:
                    summary_state["t0"] = now
                elapsed = max(1e-6, now - summary_state["t0"])
                est = self._estimate_text_tokens(summary_state["text"])
                if elapsed < 0.5 or not est:
                    return
                self.emit(UIEvent("usage", {
                    "tok_s": est / elapsed,
                    "estimated": True,
                    "streaming": True,
                }))

            res = self.llm.chat(
                model=self.model,
                messages=prompt,
                tools=[],
                temperature=0.1,
                max_tokens=self.max_output_tokens,
                stream=True,
                cancel_token=cancel_token,
                on_progress=on_progress,
                on_delta=on_delta,
            )
            msg = self._message_to_dict(res.message)
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            summary = str(content).strip()
            if summary:
                return summary
        except AgentCancelled:
            raise
        except Exception as e:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                raise AgentCancelled("Run cancelled") from e
            pass
        # Deterministic fallback. When updating an anchored summary, keep the
        # previous summary for continuity and append a crude digest of the
        # newly-aged messages so their content is not silently lost.
        lines = []
        for msg in messages[-20:]:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False)
            content = str(content).replace("\n", " ")
            if len(content) > 160:
                content = content[:160] + "..."
            lines.append(f"- {role}: {content}")
        digest = "\n".join(lines) if lines else "No prior context."
        if previous_summary:
            return f"{previous_summary}\n\n{digest}"
        return digest
