from __future__ import annotations

import sys
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any

from .agent import Agent, COMPACTION_SUMMARY_HEADER
from .commands import command_names, help_lines, is_known_command, normalize_command_name
from .runtime.cancel import AgentCancelled, CancelToken
from .config import Config, config_path, load_config, normalize_base_url, save_config
from .discovery import DiscoveryResult, discover_server, is_unreachable_error, try_probing_candidates
from .llm import LLMClient, LLMError
from .project import initialize, is_initialized, load_project_context
from .sessions import SessionMeta, default_title, delete_session, latest_session, list_sessions, load_session, new_session_id, rename_session, save_session, set_session_config_overlay
from .prompts import build_system_prompt, mode_reminder
from .skills import discover_skills
from .subagents import SubagentRunner
from .tools import ToolRegistry
from .ui.base import UI, UIEvent
from .ui.tui import TuiUI


def main() -> int:
    try:
        return _main()
    except KeyboardInterrupt:
        print("\nBye.")
        return 130


def _main() -> int:
    try:
        config = load_config()
    except Exception as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1

    cwd = Path.cwd().resolve()
    if not cwd.exists() or not cwd.is_dir():
        print(f"Error: workspace does not exist or is not a directory: {cwd}", file=sys.stderr)
        return 1

    startup_notices: list[str] = []
    # Nothing is "configured" unless a config file exists; discovery popups
    # then must not claim a configured server was unreachable.
    configured = config_path().exists()
    try:
        llm = _connect_with_discovery(config, cwd=cwd, notices=startup_notices, configured=configured)
    except Exception as e:
        print(str(e), file=sys.stderr)
        return 1

    initialized = is_initialized(cwd)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("Cody requires an interactive terminal.", file=sys.stderr)
        return 1
    if not initialized and not _prompt_init_tui(cwd, notices=startup_notices):
        return 0

    # The TUI comes up before model resolution so startup messages (model
    # choice, saved-config path, init notice) land in the transcript instead of
    # stdout, where they would resurface as stale text when the TUI exits.
    ui = TuiUI(model=config.model or "", base_url=config.base_url, cwd=str(cwd))
    ui.state.mode = "plan"
    # Decide the resume target before model resolution: when resuming, the
    # session's saved model overrides config.model, so a model pick modal here
    # would ask the user about a choice that is then discarded. Pass cwd=None
    # in that case so resolve_model never prompts.
    resume_id = _choose_resume_session(cwd)
    try:
        config.model = resolve_model(llm, config, ui=ui, cwd=None if resume_id else cwd)
    except Exception as e:
        print(f"Model error: {e}", file=sys.stderr)
        return 1
    ui.state.model = config.model

    for notice in startup_notices:
        ui.info(notice)

    session = Session(config=config, llm=llm, cwd=cwd, ui=ui)
    session._refresh_modalities(ui)
    for warning in session.skill_warnings:
        ui.info(warning)
    session._refresh_context_limit(session.agent)
    if resume_id:
        if not session.load_session_by_id(resume_id, ui):
            session._apply_input_history(ui)
            session.save_current_session()
    else:
        session._apply_input_history(ui)
        session.save_current_session()
    ui.state.session_title = session.session_title
    ui.state.session_id = session.session_id
    return session.run()


class Session:
    COMMANDS = command_names()

    def __init__(self, *, config: Config, llm: LLMClient, cwd: Path, ui: UI, verbose: bool = False):
        self.config = config
        self.llm = llm
        self.cwd = cwd
        self.ui = ui
        self.llm.connection_retries = config.connection_retries
        self.llm.on_retry = lambda message: self.ui.emit(UIEvent("status", {"message": message}))
        self.verbose = verbose
        self.mode = "plan"
        self.messages: list[dict] = []
        self.input_history: list[str] = []
        self.pending_prompts: deque[str] = deque()
        self.pending_clear = False
        self.active_cancel_token = None
        self._mode_reminder_pending = False
        self.session_id = new_session_id()
        self.session_title = "New session"
        self.session_created_at = time.time()
        # Session config overlay state. ``_session_config_baseline`` is the
        # global config as loaded at session start (the diff anchor for
        # "Save session config"); it is never cloned into the session file.
        # Deep-copied so later /config edits to ``self.config`` don't
        # silently move the baseline.
        self._session_config_overlay: dict[str, Any] = {}
        self._session_config_baseline = deepcopy(config)
        self.skills, self.skill_warnings = discover_skills(self.cwd)
        self.agent = self._build_agent(self.mode)
        self.reset_messages()

    def _build_agent(self, mode: str, context_cap_noticed: bool = False) -> Agent:
        tools = ToolRegistry(
            cwd=self.cwd,
            mode=mode,
            ask_user=getattr(self.ui, "ask_user", None),
            # Parent-only model discovery for the list_models tool; the agent
            # passes a discovered id to the subagent tool's model parameter.
            # Guarded so duck-typed test doubles without the method don't
            # crash construction (the tool is simply unavailable then).
            list_models_fn=getattr(self.llm, "model_capabilities", None),
            # Inline diffs from edit tools render into the transcript.
            emit=self.ui.emit,
        )
        # Best-effort vision detection; None when /props is unreachable.
        try:
            vision_supported = self.llm.vision_supported(self.config.model)
        except Exception:
            vision_supported = None
        agent = Agent(
            llm=self.llm,
            tools=tools,
            model=self.config.model,
            temperature=self.config.temperature,
            verbose=False,
            on_event=self.ui.emit,
            compact_threshold=self.config.compact_threshold,
            compact_keep_tokens=self.config.compact_keep_tokens,
            tool_results_clear_after=self.config.tool_results_clear_after,
            output_size_percent=self.config.output_size_percent,
            context_cap=self.config.agent_context,
            vision_supported=vision_supported,
        )
        if context_cap_noticed:
            # The context-cap notice is per-session, not per-agent: a rebuilt
            # agent (e.g. on mode switch) must not re-announce a cap the user
            # already saw. Set before the refresh below so it stays quiet.
            agent._context_cap_announced = True
        # The runner reads llm/model/context settings from the agent at spawn
        # time, so it is wired after the agent exists.
        tools.set_subagent_runner(SubagentRunner(
            parent=agent,
            emit=self.ui.emit,
            cwd=self.cwd,
            max_steps=self.config.subagent_max_steps,
            subagent_context=self.config.subagent_context,
            transcripts_dir=(self.cwd / ".cody" / "sessions" / "subagents") if self.config.subagent_transcripts else None,
            project_context=load_project_context(self.cwd),
            skills=self.skills,
        ))
        self._refresh_context_limit(agent)
        return agent

    def _refresh_context_limit(self, agent: Agent | None = None) -> None:
        agent = agent or self.agent
        try:
            models = self.llm.list_models_raw()
        except Exception:
            return
        limit = agent.set_context_limit_from_models(models, agent.model)
        if limit:
            if isinstance(agent.last_usage, dict) and "context_limit" in agent.last_usage:
                agent.last_usage["context_limit"] = limit
                used = agent.last_usage.get("context_used")
                if isinstance(used, (int, float)) and used > 0:
                    agent.last_usage["context_pct"] = float(used) / limit * 100.0
            if isinstance(self.ui, TuiUI):
                self.ui.state.ctx_limit = limit
                self.ui.state.ctx_estimated = self.ui.state.ctx_estimated if self.ui.state.ctx_used else True

    def reset_messages(self) -> None:
        project_context = load_project_context(self.cwd)
        self.messages = [{"role": "system", "content": build_system_prompt(self.cwd, project_context=project_context, mode=self.mode, skills=self.skills)}]

    def _record_input_history(self, text: str) -> None:
        t = text.strip()
        if not t:
            return
        if self.input_history and self.input_history[-1] == t:
            return
        self.input_history.append(t)
        if len(self.input_history) > 500:
            self.input_history = self.input_history[-500:]
        if isinstance(self.ui, TuiUI):
            self.ui.state.input_history = list(self.input_history)

    def _apply_input_history(self, ui: UI) -> None:
        if isinstance(ui, TuiUI):
            ui.state.input_history = list(self.input_history)
            ui.state.history_index = None
            ui.state.history_saved_input = ""

    def _session_meta(self) -> SessionMeta:
        return SessionMeta(
            id=self.session_id,
            title=self.session_title,
            created_at=self.session_created_at,
            updated_at=time.time(),
            cwd=str(self.cwd),
            model=self.agent.model,
            base_url=self.config.base_url,
            mode=self.mode,
        )

    def _render_restored_transcript(self, ui: UI) -> None:
        """Render restored session messages into the TUI transcript."""
        if not isinstance(ui, TuiUI):
            return
        ui.state.lines.clear()
        ui.state.scroll = 0
        for msg in self.messages:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user" and isinstance(content, str) and content.strip():
                ui._add_user_message(content)
            elif role == "assistant" and isinstance(content, str) and content.strip():
                ui._add_markdown_line(content.rstrip(), "assistant")
            elif role == "tool" and ui.state.verbose_tools:
                name = msg.get("name") or "tool"
                out = content if isinstance(content, str) else str(content)
                preview = out if len(out) < 300 else out[:300] + "..."
                ui._add_line(f"[tool:{name}] {preview}", "tool")

    def save_current_session(self) -> None:
        try:
            self.session_title = default_title(self.messages) if self.session_title == "New session" else self.session_title
            save_session(self.cwd, self._session_meta(), self.messages, agent_usage=self.agent.last_usage, input_history=self.input_history)
        except Exception as e:
            self.ui.error(f"Failed to save session: {e}")

    def start_new_session(self, ui: UI, announce: bool = True) -> None:
        self.session_id = new_session_id()
        self.session_title = "New session"
        self.session_created_at = time.time()
        self.input_history = []
        self.pending_prompts.clear()
        self.pending_clear = False
        self._mode_reminder_pending = False
        # A new session starts from the global config with no overlay; the
        # baseline is a deep copy of the global config as it is right now.
        self._session_config_overlay = {}
        self._session_config_baseline = deepcopy(self.config)
        self.reset_messages()
        self.agent.last_usage = None
        self._apply_input_history(ui)
        self.save_current_session()
        if isinstance(ui, TuiUI):
            ui.state.session_title = self.session_title
            ui.state.session_id = self.session_id
            ui.state.ctx_used = 0
            ui.state.ctx_estimated = True
            ui.state.tok_s = 0.0
            ui.state.ctx_limit = self.agent.context_limit
            ui.state.tool_strip.clear()
            ui.state.lines.clear()
            ui.state.scroll = 0
        if announce:
            ui.info("Started new session.")

    def load_session_by_id(self, session_id: str, ui: UI) -> bool:
        data = load_session(self.cwd, session_id)
        if not data:
            ui.error("Session not found or unreadable.")
            return False
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        messages = data.get("messages") if isinstance(data.get("messages"), list) else None
        if not messages:
            ui.error("Session has no messages.")
            return False
        mode = str(meta.get("mode") or self.mode)
        self.mode = mode if mode in {"plan", "build"} else "plan"
        saved_model = str(meta.get("model") or "").strip()
        if saved_model:
            self.config.model = saved_model
        # Session config overlay: applied on top of the freshly-loaded global
        # config (only the fields the session overrode). The saved model is a
        # legacy fallback; an overlay `model` wins when present.
        overlay = data.get("config_overlay")
        self._session_config_overlay = overlay if isinstance(overlay, dict) else {}
        if self._session_config_overlay:
            applied = Config.apply_overlay(self.config, self._session_config_overlay)
            if applied:
                ui.info(f"Session config applied: {', '.join(sorted(applied))}.")
        # The baseline for future "Save session config" diffs is the global
        # config as loaded at startup (before the overlay was applied).
        self._session_config_baseline = load_config()
        self.agent = self._build_agent(self.mode)
        self.session_id = str(meta.get("id") or session_id)
        self.session_title = str(meta.get("title") or "Untitled session")
        self.session_created_at = float(meta.get("created_at") or time.time())
        self.messages = [m for m in messages if isinstance(m, dict)]
        # Older saves may still contain retry nudges that were leaked before the
        # fix; they are transient and would bias the model on resume.
        if Agent.sanitize_invalid_tool_calls(self.messages):
            ui.info("Removed a malformed tool call from the saved session.")
        Agent.sanitize_transient_nudges(self.messages)
        ih = data.get("input_history")
        self.input_history = [str(x) for x in ih if isinstance(x, str)] if isinstance(ih, list) else []
        # Ensure system prompt reflects current mode/project context; keep rest of transcript.
        project_context = load_project_context(self.cwd)
        sys_prompt = build_system_prompt(self.cwd, project_context=project_context, mode=self.mode, skills=self.skills)
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = sys_prompt
        else:
            self.messages.insert(0, {"role": "system", "content": sys_prompt})
        usage = data.get("agent_usage") if isinstance(data.get("agent_usage"), dict) else None
        self.pending_prompts.clear()
        self.pending_clear = False
        # The restored transcript may contain stale assistant claims about the
        # mode; repeat the restored mode on the next user turn.
        self._mode_reminder_pending = True
        self._refresh_context_limit(self.agent)
        # Saved usage is useful telemetry, but its context_limit may be stale
        # (for example after the server reloaded a model with a smaller n_ctx).
        # Prefer the freshly discovered limit and keep only the used-token data.
        if isinstance(usage, dict) and self.agent.context_limit:
            usage = dict(usage)
            usage["context_limit"] = self.agent.context_limit
            used = usage.get("context_used")
            if isinstance(used, (int, float)) and used > 0:
                usage["context_pct"] = float(used) / self.agent.context_limit * 100.0
        self.agent.last_usage = usage
        self._apply_input_history(ui)
        self._render_restored_transcript(ui)
        self._refresh_modalities(ui)
        if isinstance(ui, TuiUI):
            ui.state.mode = self.mode
            ui.state.model = self.agent.model
            ui.state.session_title = self.session_title
            ui.state.session_id = self.session_id
            ui.state.pending_prompts.clear()
            ui.state.pending_clear = False
            ui.state.tool_strip.clear()
            if isinstance(usage, dict):
                ui.state.ctx_used = int(usage.get("context_used") or 0)
                ui.state.ctx_limit = int(self.agent.context_limit or usage.get("context_limit") or 0)
                ui.state.ctx_estimated = bool(usage.get("estimated", True))
                ts = usage.get("tok_s")
                ui.state.tok_s = float(ts) if isinstance(ts, (int, float)) else 0.0
            elif self.agent.context_limit:
                ui.state.ctx_limit = self.agent.context_limit
                ui.state.ctx_used = 0
                ui.state.tok_s = 0.0
            ui.state.status = ui._status_with_queue("Ready")
        ui.info(f"Resumed session: {self.session_title}")
        return True

    def run(self) -> int:
        assert isinstance(self.ui, TuiUI)
        self.ui._clear_handler = self._clear_after_run
        try:
            return self.ui.run(self.handle_input)
        finally:
            self.save_current_session()

    def handle_input(self, text: str, ui: UI, run_id: int = 0, cancel_token=None) -> bool:
        cmd = text.strip()
        if not cmd:
            return True
        self._record_input_history(cmd)
        if cmd.startswith("/"):
            name = normalize_command_name(cmd)
            if not is_known_command(name):
                ui.error(f"Unknown command: {name}. Type /help for commands.")
                return True
            parts = cmd.split()
            args = parts[1:]
            if name in {"/exit", "/quit"}:
                return False
            if name == "/help":
                lines = help_lines()
                show_help = getattr(ui, "show_help", None)
                if callable(show_help):
                    show_help(lines, title="Help")
                else:
                    for line in lines:
                        ui.info(line)
                return True
            if name == "/compact":
                try:
                    self.agent.compact(self.messages, cancel_token=cancel_token, run_id=run_id)
                    # Persist immediately so the session file reflects the
                    # compacted history without waiting for the next run/exit.
                    self.save_current_session()
                except AgentCancelled:
                    raise
                except Exception as e:
                    ui.error(f"Compaction failed: {e}")
                return True
            if name == "/context":
                u = self.agent.last_usage or {}
                used = u.get("context_used") or self.agent._estimate_messages_tokens(self.messages)
                limit = u.get("context_limit") or self.agent.context_limit
                pct = f" ({(used/limit*100):.0f}%)" if limit else ""
                est = "~" if u.get("estimated", True) else ""
                ui.info(f"Context: {est}{used} tokens" + (f" / {limit}{pct}" if limit else " (limit unknown)") )
                ts = u.get("tok_s")
                if ts:
                    ui.info(f"Generation: {ts:.1f} tok/s")
                return True
            if name in {"/plan", "/build"}:
                self.set_mode(name.lstrip("/"), ui)
                return True
            if name == "/clear":
                self._clear_conversation(ui)
                return True
            if name == "/new":
                self.start_new_session(ui)
                if isinstance(ui, TuiUI):
                    ui.state.mode = self.mode
                return True
            if name == "/sessions":
                self._handle_sessions_command(args, ui)
                return True
            if name == "/cancel":
                token = cancel_token or self.active_cancel_token
                tui_token = ui.state.cancel_token if isinstance(ui, TuiUI) else None
                if token is not None:
                    token.cancel()
                    ui.info("Cancel requested.")
                elif tui_token is not None:
                    tui_token.cancel()
                    ui.info("Cancel requested.")
                else:
                    ui.info("No active run to cancel.")
                return True
            if name == "/queue":
                self._handle_queue(name, args, ui)
                return True
            if name == "/models":
                self._handle_models(ui)
                return True
            if name == "/config":
                self._handle_config(ui)
                return True
            ui.error(f"Unhandled command: {name}")
            return True

        self.messages.append({"role": "user", "content": cmd})
        try:
            # A router can unload/reload a model between turns with a different
            # context size; refresh before every request so auto-compaction uses
            # the limit the server is actually enforcing.
            self._refresh_context_limit(self.agent)
            self.active_cancel_token = cancel_token
            reminder = mode_reminder(self.mode) if self._mode_reminder_pending else None
            result = self.agent.run(
                self.messages,
                cancel_token=cancel_token,
                run_id=run_id,
                mode_reminder=reminder,
            )
            self.messages = result.messages
            if not result.cancelled and result.text.strip():
                # The model has now seen the authoritative mode at least once
                # in this transcript; later turns can rely on that recent turn.
                self._mode_reminder_pending = False
            if self.session_title == "New session":
                self.session_title = default_title(self.messages)
                if isinstance(ui, TuiUI):
                    ui.state.session_title = self.session_title
            self.save_current_session()
        except KeyboardInterrupt:
            self.save_current_session()
            return False
        except Exception as e:
            ui.emit(UIEvent("error", {"message": str(e), "run_id": run_id}))
            self.save_current_session()
        finally:
            self.active_cancel_token = None
        return True

    def _is_busy(self) -> bool:
        ui = self.ui
        running = bool(isinstance(ui, TuiUI) and getattr(ui.state, "running", False))
        return running or self.active_cancel_token is not None

    def set_mode(self, mode: str, ui: UI) -> None:
        mode = mode if mode in {"plan", "build"} else "build"
        if mode == self.mode:
            ui.info(f"Already in {mode} mode.")
            return
        # Do not switch modes while an agent run is active. The running agent owns
        # its ToolRegistry and may still be iterating; switching underneath it
        # leaves the UI in one mode and the active run in another.
        if self._is_busy():
            ui.error(f"Command unavailable while running: /{mode}")
            return
        # Keep conversation history, but switch agent/tools/system prompt for the new mode.
        self.save_current_session()
        self.mode = mode
        self._mode_reminder_pending = True
        self.agent = self._build_agent(
            mode,
            context_cap_noticed=getattr(self.agent, "_context_cap_announced", False),
        )
        project_context = load_project_context(self.cwd)
        sys_prompt = build_system_prompt(self.cwd, project_context=project_context, mode=self.mode, skills=self.skills)
        if self.messages and isinstance(self.messages[0], dict) and self.messages[0].get("role") == "system":
            existing = str(self.messages[0].get("content") or "")
            marker = "\n\n" + COMPACTION_SUMMARY_HEADER
            if marker in existing:
                sys_prompt = sys_prompt + marker + existing.split(marker, 1)[1]
            self.messages[0]["content"] = sys_prompt
        else:
            self.messages.insert(0, {"role": "system", "content": sys_prompt})
        self._refresh_context_limit(self.agent)
        self.agent.last_usage = {}
        self.save_current_session()
        if isinstance(ui, TuiUI):
            ui.state.mode = mode
            ui.state.ctx_limit = self.agent.context_limit
            ui.state.ctx_used = 0
            ui.state.ctx_estimated = True
            ui.state.tok_s = 0.0
            ui.state.status = ui._status_with_queue("Ready")

    def _clear_conversation(self, ui: UI) -> None:
        """Reset conversation, history and TUI state for /clear (immediate or scheduled)."""
        self.reset_messages()
        self.session_title = "New session"
        self.input_history = []
        self.pending_prompts.clear()
        self.pending_clear = False
        self._mode_reminder_pending = False
        self.agent.last_usage = None
        self.save_current_session()
        self._apply_input_history(ui)
        if isinstance(ui, TuiUI):
            ui.state.session_title = self.session_title
            ui.state.session_id = self.session_id
            ui.state.ctx_used = 0
            ui.state.ctx_estimated = True
            ui.state.tok_s = 0.0
            ui.state.ctx_limit = self.agent.context_limit
            ui.state.tool_strip.clear()
            ui.state.lines.clear()
            ui.state.scroll = 0
        ui.info("Conversation cleared.")

    def _clear_after_run(self) -> None:
        self._clear_conversation(self.ui)

    def _handle_queue(self, cmd: str, args: list[str], ui: UI) -> None:
        del cmd
        pending = list(ui.state.pending_prompts) if isinstance(ui, TuiUI) else list(self.pending_prompts)
        sub = args[0].lower() if args else ""
        if not sub:
            if not pending:
                ui.info("Queue empty.")
            else:
                ui.info("Queued prompts:")
                for i, item in enumerate(pending, start=1):
                    ui.info(f"  {i}. {item}")
            return
        if sub == "clear" and len(args) == 1:
            if isinstance(ui, TuiUI):
                ui.state.pending_prompts.clear()
                ui.state.status = ui._status_with_queue(ui.state.status)
            else:
                self.pending_prompts.clear()
            ui.info("Queue cleared.")
            return
        if sub == "drop" and len(args) == 2 and args[1].isdigit():
            idx = int(args[1]) - 1
            target = ui.state.pending_prompts if isinstance(ui, TuiUI) else self.pending_prompts
            if 0 <= idx < len(target):
                item = list(target)[idx]
                del target[idx]
                if isinstance(ui, TuiUI):
                    ui.state.status = ui._status_with_queue(ui.state.status)
                ui.info(f"Dropped queued prompt: {item}")
            else:
                ui.error("Invalid queue index.")
            return
        ui.error("Usage: /queue | /queue clear | /queue drop <n>")

    def _handle_models(self, ui: UI) -> None:
        try:
            models = self.llm.list_models()
        except Exception as e:
            ui.error(f"Failed to list models: {e}")
            return
        if not models:
            ui.error(f"No models found at {self.config.base_url}")
            return
        selected = ui.pick_model(models, self.agent.model)
        if not selected or selected == self.agent.model:
            ui.info("Model unchanged.")
            return
        # Load the model on the server before committing local state, so a
        # failed load leaves the current model untouched. Single-model
        # servers answer 404 here and load_model treats that as success.
        try:
            self.llm.load_model(selected)
        except LLMError as e:
            ui.error(f"Failed to load model '{selected}': {e}")
            return
        self.agent.model = selected
        self._refresh_context_limit(self.agent)
        # Re-detect vision capability for the new model and gate image_read
        # on it (False/None hide the tool).
        try:
            self.agent.vision_supported = self.llm.vision_supported(selected)
        except Exception:
            self.agent.vision_supported = None
        if isinstance(ui, TuiUI):
            ui.state.model = selected
            if self.agent.context_limit:
                ui.state.ctx_limit = self.agent.context_limit
        self._refresh_modalities(ui)
        ui.info(f"Switched model to {selected} for this session.")

    def _refresh_modalities(self, ui: UI) -> None:
        """Update the title-bar/models-modal modality glyphs for the
        current model (vision detection is per-model and server-reported)."""
        if not isinstance(ui, TuiUI):
            return
        try:
            ui.state.modalities = self.llm.detected_modalities(self.agent.model)
        except Exception:
            return

    def _handle_config(self, ui: UI) -> None:

        def default_label() -> str:
            default = str(self.config.model or "").strip()
            return f"Default model: {default or '(auto)'}"

        def threshold_label() -> str:
            return f"Auto-compact threshold: {int(self.config.compact_threshold * 100)}%"

        def keep_label() -> str:
            return f"Keep after compact (tokens): {self.config.compact_keep_tokens}"

        def tool_clear_label() -> str:
            value = self.config.tool_results_clear_after
            return "Clear old tool results: off" if value <= 0 else f"Clear old tool results: keep {value} recent"

        def agent_ctx_label() -> str:
            value = self.config.agent_context
            return "Agent context: server limit" if value <= 0 else f"Agent context: {value} tokens"

        def output_label() -> str:
            pct = self.config.output_size_percent
            return "Output size: server default" if pct <= 0 else f"Output size: {pct}% of context"

        def temperature_label() -> str:
            return f"Temperature: {self.config.temperature}"

        def retries_label() -> str:
            return f"Connection retries: {self.config.connection_retries}"

        def session_cfg_label() -> str:
            if not self.session_id:
                return "Session config: no active session"
            overlay = self._session_config_overlay
            if overlay:
                return f"Session config: active ({', '.join(sorted(overlay))})"
            return "Session config: none"

        ui_verbose = bool(getattr(getattr(ui, "state", None), "verbose_tools", False))
        verbose = "on" if ui_verbose else "off"
        options = [
            default_label(),
            threshold_label(),
            keep_label(),
            tool_clear_label(),
            agent_ctx_label(),
            output_label(),
            temperature_label(),
            retries_label(),
            f"Verbose agent output: {verbose}",
            "Save global config",
            "Save session config",
            "Clear session config",
            session_cfg_label(),
            "Close",
        ]
        save_global_idx = options.index("Save global config")
        save_session_idx = options.index("Save session config")
        clear_session_idx = options.index("Clear session config")
        session_cfg_idx = options.index(session_cfg_label())
        close_idx = len(options) - 1
        default_idx, threshold_idx, keep_idx, tool_clear_idx = 0, 1, 2, 3
        agent_ctx_idx, output_idx, temperature_idx, retries_idx = 4, 5, 6, 7
        verbose_idx = 8
        while True:
            idx = ui.pick_option("Options", options, current=0)
            if idx is None or idx == close_idx:
                ui.info("Options closed.")
                return
            if idx == default_idx:
                try:
                    models = self.llm.list_models()
                except Exception as e:
                    ui.error(f"Failed to list models: {e}")
                    continue
                if not models:
                    ui.error(f"No models found at {self.config.base_url}")
                    continue
                selected = ui.pick_model(models, self.config.model or self.agent.model)
                if not selected:
                    ui.info("Default model unchanged.")
                    continue
                if selected == self.config.model:
                    ui.info(f"Default model already {selected}.")
                    continue
                self.config.model = selected
                options[default_idx] = default_label()
                path = save_config(self.config)
                ui.info(f"Default model set to {selected}. Saved config: {path}")
            elif idx in {threshold_idx, keep_idx}:
                prompt_text = getattr(ui, "prompt_text", None)
                if prompt_text is None:
                    ui.error("This UI does not support editing options.")
                    continue
                if idx == threshold_idx:
                    current = f"{int(self.config.compact_threshold * 100)}"
                    answer = prompt_text("Auto-compact threshold in percent (50-95):", current)
                    if answer is None:
                        continue
                    try:
                        value = min(0.95, max(0.5, float(answer.strip()) / 100.0))
                    except ValueError:
                        ui.error("Threshold must be a number.")
                        continue
                    self.config.compact_threshold = value
                    self.agent.compact_threshold = value
                    options[threshold_idx] = threshold_label()
                    ui.info(f"Auto-compact threshold set to {int(value * 100)}%.")
                else:
                    answer = prompt_text(
                        "Keep tokens (min 1024):",
                        str(self.config.compact_keep_tokens),
                    )
                    if answer is None:
                        continue
                    try:
                        value = max(1024, int(answer.strip()))
                    except ValueError:
                        ui.error("Token count must be an integer.")
                        continue
                    self.config.compact_keep_tokens = value
                    self.agent.compact_keep_tokens = value
                    options[keep_idx] = keep_label()
                    ui.info(f"Keep-after-compact set to {value} tokens.")
            elif idx == tool_clear_idx:
                prompt_text = getattr(ui, "prompt_text", None)
                if prompt_text is None:
                    ui.error("This UI does not support editing options.")
                    continue
                answer = prompt_text(
                    "Clear tool results older than the N most recent (0=off, 0-50):",
                    str(self.config.tool_results_clear_after),
                )
                if answer is None:
                    continue
                try:
                    value = min(50, max(0, int(answer.strip())))
                except ValueError:
                    ui.error("Tool result count must be an integer.")
                    continue
                self.config.tool_results_clear_after = value
                self.agent.tool_results_clear_after = value
                options[tool_clear_idx] = tool_clear_label()
                if value:
                    ui.info(f"Tool result clearing set to keep the {value} most recent results.")
                else:
                    ui.info("Tool result clearing disabled.")
            elif idx == agent_ctx_idx:
                prompt_text = getattr(ui, "prompt_text", None)
                if prompt_text is None:
                    ui.error("This UI does not support editing options.")
                    continue
                answer = prompt_text("Agent context tokens (0=server limit):", str(self.config.agent_context))
                if answer is None:
                    continue
                try:
                    value = max(0, min(2_000_000, int(answer.strip())))
                except ValueError:
                    ui.error("Agent context must be an integer.")
                    continue
                self.config.agent_context = value
                self.agent.set_context_cap(value)
                options[agent_ctx_idx] = agent_ctx_label()
                self._refresh_context_limit(self.agent)
                ui.info(f"Agent context set to {value} tokens." if value else "Agent context set to server limit.")
            elif idx == output_idx:
                prompt_text = getattr(ui, "prompt_text", None)
                if prompt_text is None:
                    ui.error("This UI does not support editing options.")
                    continue
                answer = prompt_text("Output size percent (0=server default, 1-100):", str(self.config.output_size_percent))
                if answer is None:
                    continue
                try:
                    value = min(100, max(0, int(answer.strip())))
                except ValueError:
                    ui.error("Output size percent must be an integer.")
                    continue
                self.config.output_size_percent = value
                self.agent.output_size_percent = value
                options[output_idx] = output_label()
                if value:
                    ui.info(f"Output size set to {value}% of context.")
                else:
                    ui.info("Output size set to server default.")
            elif idx == temperature_idx:
                prompt_text = getattr(ui, "prompt_text", None)
                if prompt_text is None:
                    ui.error("This UI does not support editing options.")
                    continue
                answer = prompt_text("Temperature (0.0-2.0):", str(self.config.temperature))
                if answer is None:
                    continue
                try:
                    value = min(2.0, max(0.0, float(answer.strip())))
                except ValueError:
                    ui.error("Temperature must be a number.")
                    continue
                self.config.temperature = value
                self.agent.temperature = value
                options[temperature_idx] = temperature_label()
                ui.info(f"Temperature set to {value}.")
            elif idx == retries_idx:
                prompt_text = getattr(ui, "prompt_text", None)
                if prompt_text is None:
                    ui.error("This UI does not support editing options.")
                    continue
                answer = prompt_text("Connection retries (0-10):", str(self.config.connection_retries))
                if answer is None:
                    continue
                try:
                    value = min(10, max(0, int(answer.strip())))
                except ValueError:
                    ui.error("Retry count must be an integer.")
                    continue
                self.config.connection_retries = value
                self.llm.connection_retries = value
                options[retries_idx] = retries_label()
                ui.info(f"Connection retries set to {value}.")
            elif idx == verbose_idx:
                ui_verbose = not ui_verbose
                if isinstance(ui, TuiUI):
                    ui.state.verbose_tools = ui_verbose
                verbose = "on" if ui_verbose else "off"
                options[verbose_idx] = f"Verbose agent output: {verbose}"
                ui.info(f"Verbose agent output {'enabled' if ui_verbose else 'disabled'}.")
            elif idx == save_global_idx:
                path = save_config(self.config)
                ui.info(f"Saved global config: {path}")
            elif idx == save_session_idx:
                if not self.session_id:
                    ui.error("No active session to save config for.")
                    continue
                overlay = Config.diff_overlay(self.config, self._session_config_baseline)
                if not overlay:
                    ui.info("Session config: no differences from the global config.")
                    continue
                if set_session_config_overlay(self.cwd, self.session_id, overlay):
                    self._session_config_overlay = overlay
                    options[session_cfg_idx] = session_cfg_label()
                    ui.info(
                        "Saved session config (overrides for this session): "
                        f"{', '.join(sorted(overlay))}. Applies on resume."
                    )
                else:
                    ui.error("Failed to save session config.")
            elif idx == clear_session_idx:
                if not self.session_id:
                    ui.error("No active session to clear config for.")
                    continue
                if not self._session_config_overlay:
                    ui.info("Session config: nothing to clear.")
                    continue
                if set_session_config_overlay(self.cwd, self.session_id, None):
                    self._session_config_overlay = {}
                    options[session_cfg_idx] = session_cfg_label()
                    ui.info("Session config cleared; the global config applies.")
                else:
                    ui.error("Failed to clear session config.")
            elif idx == session_cfg_idx:
                overlay = self._session_config_overlay
                if overlay:
                    ui.info("Session config overrides: " + ", ".join(f"{k}={v!r}" for k, v in sorted(overlay.items())))
                else:
                    ui.info("Session config: none — the global config applies.")

    def _handle_sessions_command(self, args: list[str], ui: UI) -> None:
        sub = args[0].lower() if args else "list"
        if sub in {"list", "ls"}:
            self._handle_sessions(ui)
            return
        if sub == "current":
            ui.info(f"Current session: {self.session_title} [{self.session_id}]")
            return
        if sub == "rename":
            sessions = list_sessions(self.cwd)
            if len(args) >= 2:
                sid = args[1]
                title = " ".join(args[2:]).strip()
                if not title:
                    prompt_text = getattr(ui, "prompt_text", None)
                    cur = next((str(s.get("title","")) for s in sessions if str(s.get("id"))==sid), "Session")
                    title = (prompt_text("New session title", initial=cur) if callable(prompt_text) else "").strip()
                if not title:
                    ui.info("Rename cancelled.")
                    return
                if rename_session(self.cwd, sid, title):
                    if sid == self.session_id:
                        self.session_title = title.strip()
                        self.save_current_session()
                        if isinstance(ui, TuiUI): ui.state.session_title = self.session_title
                    ui.info("Session renamed.")
                else:
                    ui.error("Failed to rename session.")
                return
            self._rename_session(ui, sessions[:30])
            return
        if sub == "delete":
            sessions = list_sessions(self.cwd)
            if len(args) >= 2:
                sid = args[1]
                if sid == self.session_id:
                    ui.error("Cannot delete the active session. Switch sessions or /new first.")
                    return
                if not ui.confirm(f"Delete session {sid}?"):
                    ui.info("Delete cancelled.")
                    return
                ui.info("Session deleted." if delete_session(self.cwd, sid) else "Failed to delete session.")
                return
            self._delete_session(ui, sessions[:30])
            return
        if sub in {"use","resume","open"} and len(args) >= 2:
            self.load_session_by_id(args[1], ui)
            return
        ui.error("Usage: /sessions | /sessions current | /sessions rename [id] [title] | /sessions delete [id] | /sessions use <id>")

    def _handle_sessions(self, ui: UI) -> None:
        while True:
            sessions = list_sessions(self.cwd)
            if not sessions:
                ui.info("No saved sessions.")
                return
            options = []
            for s in sessions[:30]:
                title = str(s.get("title") or "Untitled")
                sid = str(s.get("id"))
                mode = str(s.get("mode") or "?")
                mark = "*" if sid == self.session_id else " "
                options.append(f"{mark} {title} [{mode}] ({sid})")
            options.extend(["Rename session...", "Delete session...", "Close"])
            idx = ui.pick_option("Sessions", options, current=0)
            if idx is None or idx >= len(options):
                return
            action_rename = len(options) - 3
            action_delete = len(options) - 2
            action_close = len(options) - 1
            if idx == action_close:
                return
            if idx == action_rename:
                self._rename_session(ui, sessions[:30])
                continue
            if idx == action_delete:
                self._delete_session(ui, sessions[:30])
                continue
            target = str(sessions[idx].get("id"))
            if target == self.session_id:
                ui.info("Already in that session.")
                continue
            self.load_session_by_id(target, ui)
            return

    def _rename_session(self, ui: UI, sessions: list[dict[str, Any]]) -> None:
        options = [f"{s.get('title','Untitled')} ({s.get('id')})" for s in sessions] + ["Cancel"]
        idx = ui.pick_option("Rename session", options, current=0)
        if idx is None or idx >= len(sessions):
            return
        sid = str(sessions[idx].get("id"))
        current_title = str(sessions[idx].get("title") or "Session")
        prompt_text = getattr(ui, "prompt_text", None)
        new_title = prompt_text("New session title", initial=current_title) if callable(prompt_text) else None
        if not new_title or not str(new_title).strip():
            ui.info("Rename cancelled.")
            return
        new_title = str(new_title).strip()
        if rename_session(self.cwd, sid, new_title):
            if sid == self.session_id:
                self.session_title = new_title
                self.save_current_session()
                if isinstance(ui, TuiUI):
                    ui.state.session_title = self.session_title
            ui.info("Session renamed.")
        else:
            ui.error("Failed to rename session.")

    def _delete_session(self, ui: UI, sessions: list[dict[str, Any]]) -> None:
        deletable = [s for s in sessions if str(s.get("id")) != self.session_id]
        if not deletable:
            ui.info("No other sessions to delete.")
            return
        options = [f"{s.get('title','Untitled')} ({s.get('id')})" for s in deletable] + ["Cancel"]
        idx = ui.pick_option("Delete session", options, current=0)
        if idx is None or idx >= len(deletable):
            return
        sid = str(deletable[idx].get("id"))
        if sid == self.session_id:
            ui.error("Cannot delete the active session. Switch sessions or /new first.")
            return
        if not ui.confirm(f"Delete session {sid}?"):
            ui.info("Delete cancelled.")
            return
        if delete_session(self.cwd, sid):
            ui.info("Session deleted.")
        else:
            ui.error("Failed to delete session.")


def _confirm_tui(prompt: str) -> bool:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return False
    ui = TuiUI(model="", base_url="", cwd=str(Path.cwd()))
    result = {"ok": False}
    try:
        import curses
        import queue as q

        def app(stdscr):
            ui._init_colors()
            ui._init_mouse()
            stdscr.nodelay(True)
            stdscr.keypad(True)
            response: q.Queue[bool] = q.Queue()
            ui.state.modal = {
                "kind": "confirm",
                "prompt": prompt,
                "options": ["Yes", "No"],
                "selected": 1,
                "response_q": response,
            }
            while not ui.state.quit:
                ui.state.tick += 1
                ui._drain_events()
                ui._draw(stdscr)
                try:
                    key = stdscr.get_wch()
                except curses.error:
                    key = None
                if key is None:
                    curses.napms(25)
                    continue
                if ui.state.modal:
                    ui._handle_modal_key(key)
                    if not ui.state.modal:
                        try:
                            result["ok"] = bool(response.get_nowait())
                        except q.Empty:
                            result["ok"] = False
                        ui.state.quit = True
                elif key in ("\x03", "\x1b"):
                    ui.state.quit = True

        curses.wrapper(app)
    except Exception:
        return False
    finally:
        ui.executor.shutdown(wait=False, cancel_futures=True)
    return result["ok"]


def _prompt_init_tui(cwd: Path, notices: list[str] | None = None) -> bool:
    ui = TuiUI(model="(init)", base_url="(init)", cwd=str(cwd))
    result = {"ok": False}
    options = [
        "Initialize .cody/ project folder",
        "Exit without initializing",
    ]
    try:
        import curses
        import queue as q

        def app(stdscr):
            ui._init_colors()
            ui._init_mouse()
            stdscr.nodelay(True)
            stdscr.keypad(True)
            qresp: q.Queue[int | None] = q.Queue()
            ui.state.modal = {
                "kind": "pick",
                "title": f"New Cody project in {cwd}",
                "options": options,
                "selected": 0,
                "offset": 0,
                "response_q": qresp,
            }
            while not ui.state.quit:
                ui.state.tick += 1
                ui._drain_events()
                ui._draw(stdscr)
                try:
                    key = stdscr.get_wch()
                except curses.error:
                    key = None
                if key is None:
                    curses.napms(25)
                    continue
                if ui.state.modal:
                    ui._handle_modal_key(key)
                    if not ui.state.modal:
                        try:
                            idx = qresp.get_nowait()
                        except q.Empty:
                            idx = None
                        result["ok"] = idx == 0
                        ui.state.quit = True
                elif key in ("\x03", "\x1b"):
                    result["ok"] = False
                    ui.state.quit = True
            return 0

        curses.wrapper(app)
    except Exception:
        return False
    finally:
        ui.executor.shutdown(wait=False, cancel_futures=True)
    if result["ok"]:
        initialize(cwd)
        if notices is not None:
            notices.append(f"Initialized {cwd / '.cody'}")
        return True
    print("Exiting.")
    return False


def _run_pick_modal(cwd: Path, title: str, prompt: str, options: list[str], default_idx: int) -> int:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return default_idx
    ui = TuiUI(model="(picker)", base_url="(picker)", cwd=str(cwd))
    result = {"idx": default_idx}
    try:
        import curses
        import queue as q

        def app(stdscr):
            ui._init_colors()
            ui._init_mouse()
            stdscr.nodelay(True)
            stdscr.keypad(True)
            response: q.Queue[int | None] = q.Queue()
            ui.state.modal = {
                "kind": "pick",
                "title": title,
                "prompt": prompt,
                "options": options,
                "selected": 0,
                "offset": 0,
                "response_q": response,
            }
            while not ui.state.quit:
                ui.state.tick += 1
                ui._drain_events()
                ui._draw(stdscr)
                try:
                    key = stdscr.get_wch()
                except curses.error:
                    key = None
                if key is None:
                    curses.napms(25)
                    continue
                if ui.state.modal:
                    ui._handle_modal_key(key)
                    if not ui.state.modal:
                        try:
                            idx = response.get_nowait()
                        except q.Empty:
                            idx = None
                        result["idx"] = default_idx if idx is None else idx
                        ui.state.quit = True
                elif key in ("\x03", "\x1b"):
                    result["idx"] = default_idx
                    ui.state.quit = True

        curses.wrapper(app)
    except Exception:
        return default_idx
    finally:
        ui.executor.shutdown(wait=False, cancel_futures=True)
    return result["idx"]


def _run_text_prompt(cwd: Path, title: str, prompt: str, initial: str = "") -> str | None:
    """Blocking single-line text input via a mini TUI; None on Esc/abort."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return None
    ui = TuiUI(model="(input)", base_url="(input)", cwd=str(cwd))
    result: dict = {"value": None}
    try:
        import curses
        import queue as q

        def app(stdscr):
            ui._init_colors()
            ui._init_mouse()
            stdscr.nodelay(True)
            stdscr.keypad(True)
            response: q.Queue[str | None] = q.Queue()
            ui.state.modal = {
                "kind": "prompt",
                "title": title,
                "prompt": prompt,
                "value": initial,
                "cursor": len(initial),
                "response_q": response,
            }
            while not ui.state.quit:
                ui.state.tick += 1
                ui._drain_events()
                ui._draw(stdscr)
                try:
                    key = stdscr.get_wch()
                except curses.error:
                    key = None
                if key is None:
                    curses.napms(25)
                    continue
                if ui.state.modal:
                    ui._handle_modal_key(key)
                    if not ui.state.modal:
                        try:
                            result["value"] = response.get_nowait()
                        except q.Empty:
                            result["value"] = None
                        ui.state.quit = True
                elif key in ("\x03", "\x1b"):
                    ui.state.quit = True

        curses.wrapper(app)
    except Exception:
        return None
    finally:
        ui.executor.shutdown(wait=False, cancel_futures=True)
    value = result["value"]
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _pick_session_id(cwd: Path) -> str | None:
    sessions = list_sessions(cwd)
    if not sessions:
        return None
    options = [f"{s.get('title','Untitled')} [{s.get('mode','?')}] ({s.get('id')})" for s in sessions[:30]] + ["Cancel"]
    idx = _run_pick_modal(cwd, "Resume session", "Select session", options, len(options) - 1)
    if idx is None or idx >= len(sessions[:30]):
        return None
    return str(sessions[idx].get("id"))


def _choose_resume_session(cwd: Path) -> str | None:
    last = latest_session(cwd)
    if not last:
        return None
    title = str(last.get("title") or "Untitled session")
    sid = str(last.get("id") or "")
    options = [f"Resume last session: {title}", "Start new session", "Choose session..."]
    idx = _run_pick_modal(cwd, "Session", "Select session startup option", options, 1)
    if idx == 0 and sid:
        return sid
    if idx == 2:
        return _pick_session_id(cwd)
    return None


def _connect_with_discovery(
    config: Config,
    cwd: Path | None = None,
    notices: list[str] | None = None,
    interactive: bool | None = None,
    configured: bool = False,
) -> LLMClient:
    """Connect to the llama.cpp server, discovering it when necessary.

    Discovery outcomes are reported through TUI popups (or nothing in
    non-interactive contexts) instead of stdout prints: pre-TUI stdout text
    resurfaces as stale messages when the TUI exits and restores the screen.
    """
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    popup_cwd = Path(cwd) if cwd else Path.cwd()

    llm = LLMClient(base_url=config.base_url, connection_retries=config.connection_retries)
    try:
        # Probe configured server
        llm.list_models()
        return llm
    except Exception as e:
        if not is_unreachable_error(e):
            raise
        found = discover_server(config.base_url)
        if found is None:
            found = _manual_url_popup(config, popup_cwd, interactive)
        if found is None:
            who = "Configured llama.cpp server" if configured else "llama.cpp server"
            raise RuntimeError(
                f"{who} is unreachable at {config.base_url}, and automatic discovery found no running llama.cpp server. "
                "Start llama.cpp."
            ) from e
        prefix = "Configured server unreachable. " if configured else ""
        _popup_discovered(
            popup_cwd, interactive,
            f"{prefix}Discovered llama.cpp server: {found.base_url}",
        )
        config.base_url = found.base_url
        _maybe_save_discovery(config, notices=notices)
        return LLMClient(base_url=config.base_url, connection_retries=config.connection_retries)


def _popup_discovered(cwd: Path, interactive: bool, message: str) -> None:
    if interactive:
        _run_pick_modal(cwd, "Discovery", message, ["Continue"], 0)


def _manual_url_popup(config: Config, cwd: Path, interactive: bool) -> DiscoveryResult | None:
    """Offer manual server-URL entry when discovery fails.

    Returns a probed DiscoveryResult, or None if the user cancelled (or when
    there is no TTY to show a popup in; the caller then raises its usual
    error).
    """
    if not interactive:
        return None
    while True:
        idx = _run_pick_modal(
            cwd,
            "Discovery",
            "Could not discover a running llama.cpp server. Enter a server URL manually?",
            ["Enter manually", "Exit"],
            0,
        )
        if idx != 0:
            return None
        url = _run_text_prompt(cwd, "Server URL", config.base_url or "http://localhost:9931/v1")
        if url is None:
            return None
        found = try_probing_candidates([normalize_base_url(url)], timeout=2.0)
        if found:
            return found
        idx = _run_pick_modal(cwd, "Discovery", f"Could not reach {url}.", ["Try again", "Exit"], 0)
        if idx != 0:
            return None


def _maybe_save_discovery(config: Config, notices: list[str] | None = None) -> None:
    if _confirm_tui("Save discovered settings to config?"):
        path = save_config(config)
        if notices is not None:
            notices.append(f"Saved config: {path}")





def _preload_model(llm: LLMClient, model: str, ui: UI | None) -> None:
    """Best-effort eager load at startup (router-mode ``POST /models/load``).

    Non-fatal: single-model servers answer 404 (already loaded), and a server
    that autoloads on the first request needs no nudge — so any failure here
    is just a notice, never a startup blocker.
    """
    try:
        llm.load_model(model)
    except LLMError as e:
        if ui is not None:
            ui.info(f"Could not preload model '{model}': {e}")
    except AttributeError:
        # Duck-typed clients (test doubles) without the method: nothing to
        # preload; never let a best-effort startup nudge crash startup.
        pass


def resolve_model(llm: LLMClient, config: Config, ui: UI | None = None, cwd: Path | None = None) -> str:
    models = llm.list_models()
    if not models:
        raise RuntimeError(f"No models found at {config.base_url}. Is llama.cpp running with a model?")

    # When several models were discovered and a workspace is available, a pick
    # modal follows; the "using discovered model" wording would then be wrong.
    will_pick = len(models) > 1 and cwd is not None

    if config.model:
        if config.model in models:
            _preload_model(llm, config.model, ui)
            return config.model
        if ui is not None:
            suffix = "" if will_pick else "; using discovered model."
            ui.info(f"Configured model '{config.model}' not found on server{suffix}")

    # Multiple discovered models and no usable config, and not resuming a
    # session (cwd=None when resuming): let the user choose and auto-save the
    # choice. default_idx=-1 marks "no choice was made" (cancel, non-TTY, or
    # picker failure), so nothing is saved in that case.
    if will_pick:
        idx = _run_pick_modal(cwd, "Model", "Multiple models discovered; choose one", models, -1)
        if 0 <= idx < len(models):
            selected = models[idx]
            config.model = selected
            _preload_model(llm, selected, ui)
            if ui is not None:
                ui.info(f"Using model: {selected}")
            try:
                path = save_config(config)
            except Exception:
                path = None
            if ui is not None and path:
                ui.info(f"Saved config: {path}")
            return selected

    # No choice available: take the first discovered model.
    selected = models[0]
    _preload_model(llm, selected, ui)
    if ui is not None:
        ui.info(f"Using model: {selected}")
    return selected


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nBye.")
        raise SystemExit(130)
