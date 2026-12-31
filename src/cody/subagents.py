from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from .agent import Agent, AgentResult
from .prompts import build_subagent_prompt
from .skills import Skill
from .runtime.cancel import AgentCancelled
from .tools import ToolRegistry
from .ui.base import UIEvent

MAX_REPORT_CHARS = 6_000
DEFAULT_MAX_STEPS = 20
MAX_LABEL_CHARS = 40


class SubagentRunner:
    """Spawn and run one-off sub-agents for the parent agent's ``subagent`` tool.

    Sequential v1: one child at a time, spawned inside the parent's tool
    dispatch. The child gets a fresh context (its own system prompt plus the
    parent-written task brief), its own tool registry (no ``ask_user``, no
    plan-file writes, no nested ``subagent`` — depth 1), and the parent's
    ``CancelToken``. Only a relabeled ``status`` stream and the final report
    cross back to the parent; the child's tool calls, content, and reasoning
    stay inside the child.
    """

    def __init__(
        self,
        parent: Agent,
        emit: Callable[[UIEvent], None],
        cwd: Path,
        max_steps: int | None = DEFAULT_MAX_STEPS,
        subagent_context: int = 0,
        transcripts_dir: Path | None = None,
        max_report_chars: int = MAX_REPORT_CHARS,
        project_context: str | None = None,
        skills: list[Skill] | None = None,
    ):
        self.parent = parent
        self.emit = emit
        self.cwd = Path(cwd).resolve()
        self.max_steps = max(1, int(max_steps or DEFAULT_MAX_STEPS))
        self.subagent_context = max(0, int(subagent_context or 0))
        self.transcripts_dir = Path(transcripts_dir) if transcripts_dir else None
        self.max_report_chars = max(200, int(max_report_chars or MAX_REPORT_CHARS))
        self.project_context = project_context
        self.skills: list[Skill] = list(skills or [])

    def run(
        self,
        task: str,
        context: str = "",
        label: str = "",
        mode: str | None = None,
        tools: list[str] | None = None,
        skill: str | None = None,
        model: str | None = None,
    ) -> str:
        """Run one sub-agent and return its report as tool-result text.

        ``tools`` is an optional whitelist of tool names for the child's
        registry. It is validated against the child's available tools, so it
        can never resurrect plan-write, ask-user, or nested-spawn tools;
        role-framing stays with the task brief. ``skill`` names a skill whose
        SKILL.md body becomes the child's playbook; its ``allowed-tools``
        frontmatter seeds or restricts the whitelist. ``model`` overrides the
        child's model (e.g. a dedicated vision/OCR model); it is validated
        against the server's model list and the child's vision capability is
        detected for THAT model, not inherited from the parent.
        """
        task = task.strip()
        if not task:
            return "Error: task must be a non-empty string"
        parent_mode = getattr(self.parent.tools, "mode", "build")
        requested = mode or parent_mode
        if requested not in {"plan", "build"}:
            return "Error: mode must be 'plan' or 'build'"
        if parent_mode == "plan" and requested != "plan":
            return (
                "Error: PLAN mode can only spawn read-only PLAN sub-agents; "
                "switch to BUILD mode to delegate write tasks"
            )
        child_mode = requested
        skill_obj: Skill | None = None
        if skill is not None and str(skill).strip():
            skill_name = str(skill).strip()
            skill_obj = next((s for s in self.skills if s.name == skill_name), None)
            if skill_obj is None:
                known = ", ".join(s.name for s in self.skills) or "(none)"
                return f"Error: unknown skill '{skill_name}'. Available: {known}"

        # Validate a model override against the server's model list before
        # spawning, so a typo'd id aborts with a clear message instead of a
        # confusing server 404. Detect the child's vision capability from
        # THAT model's entry (per-entry architecture) — never from /props,
        # which describes only the currently loaded model. The child shares
        # the parent's LLMClient; the Agent sends ``model`` per request, so a
        # shared client is safe for a per-child override.
        child_model = self.parent.model
        child_vision = self._vision_supported()
        if model is not None:
            try:
                caps = {c["name"]: c for c in self.parent.llm.model_capabilities()}
            except Exception as e:
                return f"Error: could not list models to validate '{model}': {e}"
            if model not in caps:
                known = ", ".join(caps) or self.parent.model or "(none)"
                return f"Error: unknown model '{model}'. Available: {known}"
            child_model = model
            child_vision = caps[model].get("vision")
            if child_vision is None:
                # Entry present but no decisive architecture signal: image_read
                # stays hidden on the child (established convention). Warn so it
                # is not a silent capability loss.
                self.emit(UIEvent("status", {
                    "message": (
                        f"Sub-agent: model '{model}' has no detectable vision "
                        "capability; image_read will be unavailable"
                    ),
                }))
        name = self._clean_label(label) or "sub-agent"
        steps: dict[str, int] = {"value": 0}

        # ``child=True`` drops the plan-write tools; no runner is injected, so
        # the child cannot spawn sub-agents of its own (depth 1). No ask_user
        # callback: children cannot block on questions. Vision capability is
        # read from the parent agent at spawn time.
        registry = ToolRegistry(
            cwd=self.cwd,
            mode=child_mode,
            child=True,
        )
        available = sorted(spec["function"]["name"] for spec in registry.specs())
        wanted: list[str] | None = None
        if tools is not None:
            if not isinstance(tools, (list, tuple)):
                return "Error: tools must be an array of tool names"
            wanted = []
            for t in tools:
                # Not ``name``: that variable carries the child label used in
                # the prompt, transcript filename, and report footer.
                tname = str(t).strip()
                if tname and tname not in wanted:
                    wanted.append(tname)
            if not wanted:
                return "Error: tools must list at least one tool name"
            unknown = [t for t in wanted if t not in available]
            if unknown:
                return (
                    f"Error: tools not available for {child_mode} sub-agents: "
                    f"{', '.join(unknown)}; available: {', '.join(available)}"
                )
            registry.keep_only(wanted)
        if skill_obj is not None and skill_obj.allowed_tools:
            unknown = [t for t in skill_obj.allowed_tools if t not in available]
            if unknown:
                return (
                    f"Error: skill '{skill_obj.name}' requires tools not available "
                    f"for {child_mode} sub-agents: {', '.join(unknown)}; "
                    f"available: {', '.join(available)}"
                )
            allowed = set(skill_obj.allowed_tools)
            if wanted is None:
                wanted = list(skill_obj.allowed_tools)
            else:
                wanted = [t for t in wanted if t in allowed]
            if not wanted:
                return (
                    f"Error: the skill's allowed-tools leaves no usable tools "
                    f"for {child_mode} sub-agents"
                )
            registry.keep_only(wanted)
        agent = Agent(
            llm=self.parent.llm,
            tools=registry,
            model=child_model,
            temperature=self.parent.temperature,
            verbose=False,
            on_event=self._wrap_events(steps),
            stream=self.parent.stream,
            context_limit=self._child_context_limit(),
            compact_threshold=self.parent.compact_threshold,
            compact_keep_tokens=self.parent.compact_keep_tokens,
            tool_results_clear_after=self.parent.tool_results_clear_after,
            output_size_percent=self.parent.output_size_percent,
            vision_supported=child_vision,
        )
        prompt = build_subagent_prompt(
            self.cwd, mode=child_mode, label=name, project_context=self.project_context,
            skills=self.skills, skill=skill_obj,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": self._task_brief(task, context)},
        ]
        cancel_token = getattr(self.parent.tools, "cancel_token", None)
        result = agent.run(messages, cancel_token=cancel_token, max_steps=self.max_steps)
        if result.cancelled:
            # The parent's cancel token fired; propagate so the parent run
            # stops too instead of continuing after the user pressed Esc.
            raise AgentCancelled("Run cancelled")
        self._maybe_save_transcript(name, messages)
        return self._format_report(name, child_mode, result, steps["value"])

    def _vision_supported(self) -> bool | None:
        """Vision capability is read from the parent agent at spawn time."""
        return getattr(self.parent, "vision_supported", None)

    @staticmethod
    def _total_tokens(usage: dict[str, Any] | None) -> int:
        usage = usage or {}
        total = usage.get("total_tokens")
        if not isinstance(total, (int, float)) or total <= 0:
            prompt = usage.get("prompt_tokens") or 0
            completion = usage.get("completion_tokens") or 0
            total = int(prompt or 0) + int(completion or 0)
        return int(total) if isinstance(total, (int, float)) and total > 0 else 0

    def _wrap_events(self, steps: dict[str, int]) -> Callable[[UIEvent], None]:
        parent_run_id = getattr(self.parent, "_run_id", 0)

        def on_event(ev: UIEvent) -> None:
            if ev.type != "status":
                # Isolation: the child's tool calls, content/reasoning deltas,
                # usage, and lifecycle events stay inside the child. Only
                # progress status crosses back to the parent's UI.
                return
            data = dict(ev.data)
            msg = str(data.get("message", "")).strip()
            if not msg:
                return
            # Stamp the parent's run_id so the TUI does not drop the event as
            # stale (it discards events whose run_id != active_run_id).
            if parent_run_id:
                data["run_id"] = parent_run_id
            try:
                step = int(data.get("step") or 0)
            except (TypeError, ValueError):
                step = 0
            steps["value"] = max(steps["value"], step)
            # The Tools box already carries the child's label and task, so the
            # status line stays terse: "Sub-agent: Processing...".
            data["message"] = f"Sub-agent: {msg}"
            self.emit(UIEvent("status", data))

        return on_event

    def _child_context_limit(self) -> int:
        limit = int(getattr(self.parent, "context_limit", 0) or 0)
        cap = int(self.subagent_context or 0)
        if cap > 0 and (limit <= 0 or cap < limit):
            return cap
        return limit

    @staticmethod
    def _clean_label(label: str) -> str:
        label = re.sub(r"\s+", " ", str(label or "").strip())
        return label[:MAX_LABEL_CHARS]

    @staticmethod
    def _task_brief(task: str, context: str) -> str:
        task = task.strip()
        context = context.strip()
        if context:
            return f"Task:\n{task}\n\nBackground context (from the main agent):\n{context}"
        return f"Task:\n{task}"

    @staticmethod
    def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            text = str(content or "").strip()
            if text:
                return text
        return ""

    def _format_report(self, label: str, mode: str, result: AgentResult, steps: int) -> str:
        text = (result.text or "").strip()
        if result.step_capped:
            partial = text or self._last_assistant_text(result.messages)
            if partial:
                body = (
                    f"{partial}\n\n"
                    "(Note: the sub-agent stopped at the step limit; the above is partial output.)"
                )
            else:
                body = "The sub-agent hit the step limit without producing a report."
        elif not text:
            body = "The sub-agent finished without producing a report."
        else:
            body = text
        if len(body) > self.max_report_chars:
            body = body[: self.max_report_chars].rstrip() + "\n...[truncated]"
        tokens = self._total_tokens(result.usage)
        tokens = f" · ~{tokens} tokens" if tokens else ""
        plural = "s" if steps != 1 else ""
        footer = f"[subagent '{label}' · mode: {mode} · {steps} step{plural}{tokens}]"
        return f"{body}\n\n{footer}"

    def _maybe_save_transcript(self, label: str, messages: list[dict[str, Any]]) -> None:
        if self.transcripts_dir is None:
            return
        try:
            self.transcripts_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "subagent"
            path = self.transcripts_dir / f"{stamp}-{safe}.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(path)
        except OSError:
            # Transcripts are debugging aids; never fail a run over them.
            pass