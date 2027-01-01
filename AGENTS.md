# AGENTS.md

Guidance for coding agents working in this repository.

> **Status: current state, not final design.** Cody is under active
> development. Everything below describes how the code works *today*; the
> architecture and conventions will keep changing. When this file and the code
> disagree, the code wins — update this file as part of the change that moves
> the design.

## Project overview

- **Cody** is a local-first, stdlib-only Python coding agent for [llama.cpp](https://github.com/ggerganov/llama.cpp).
- Interface: curses TUI only. Cody takes **no command-line arguments** (since 0.80.0); everything is configured through the config file, slash commands, and TUI popups. Non-TTY runs exit with "Cody requires an interactive terminal."
- Talks to llama.cpp via OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`).

## Key commands

```bash
# Install (dev)
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

# Run tests (from repo root)
PYTHONPATH=src python -m pytest -q

# Run Cody (from the workspace directory; settings live in ~/.config/cody/config.json)
cody

# Manual PTY smoke test (needs a real terminal; not part of the pytest suite)
PYTHONPATH=src python tests/tui_smoke.py
```

## Architecture

Startup flow (`cli.py:_main`): load config → connect with discovery fallback →
require a TTY → offer `.cody/` init → bring the TUI up → choose a resume
target → resolve/pick the model → load or create the session → run the event
loop. Startup notices are emitted into the transcript, never stdout.

- `src/cody/cli.py` - entrypoint (`main`), the `Session` class (lifecycle, slash-command dispatch, prompt queueing while a run is active, mode switching, agent construction via `_build_agent`), and the startup popups (init prompt, resume picker, model picker `resolve_model`, discovery/manual-URL popups).
- `src/cody/commands.py` - slash command specs (`CommandSpec`), the `COMMANDS` table, classification (immediate/background/agent), completion and help text.
- `src/cody/agent.py` - the tool-calling loop: step bounding, tool dispatch, streaming callbacks, usage/tok-s accounting, context-limit detection and adoption, auto-compaction, and bounded recovery loops (empty responses, truncated tool-call arguments, context-overflow errors). Emits `UIEvent`s; never touches the TUI directly.
- `src/cody/llm.py` - stdlib HTTP client (`LLMClient`): `/v1/models`, SSE `/v1/chat/completions` streaming with `on_delta`/`on_reasoning`/`on_progress`/`on_stream_reset` callbacks, connection retries with backoff, usage/timings parsing (including final `choices=[]` chunks and `[DONE]`), `get_props`/`vision_supported`/`detected_modalities` (best-effort vision-model detection: `/props` first, then the loaded-model entry's `architecture` in `/v1/models` — router-safe fallback, since router `/props` carries no model info). Best-effort probes (`get_props`, `load_model`'s load POST) are **single-attempt** via `_probe` — the retry ladder is for in-flight chat requests, not startup capability checks (probes against an unreachable server must not burn the 1+2+4s backoff).
- `src/cody/images.py` - image helpers for the `image_read` tool and multimodal requests: extension/MIME validation, stdlib dimension sniffing (PNG/JPEG/GIF/BMP/WEBP headers, no PIL), the pixel budget (`IMAGE_MAX_PIXELS`, enforced in `read_image`), base64 data-URI encoding, and the OpenAI content-parts builder (`build_multimodal_content`).
- `src/cody/discovery.py` - llama.cpp server discovery via mDNS (`_llama._tcp`), `.local` hostname resolution, and subnet scan; port 9931 only. Results carry `DiscoveryResult`; also provides unreachable-server detection.
- `src/cody/config.py` - flat JSON config (`~/.config/cody/config.json`, XDG-aware): base_url, model, temperature, stream, compaction settings, `tool_results_clear_after` (stale tool-result clearing), output size percent, connection retries, `agent_context`/`subagent_context` caps, subagent settings. Normalized on load, saved atomically.
- `src/cody/project.py` - `.cody/` layout and templates, project context loading (`AGENTS.md` + `.cody/project.md` are included in the system prompt). The console init helpers (`prompt_for_init`, `ensure_initialized`) are legacy; initialization happens through the TUI prompt.
- `src/cody/prompts.py` - system prompts: `build_system_prompt` (PLAN/BUILD), `build_subagent_prompt`, and the per-turn `mode_reminder`.
- `src/cody/sessions.py` - session persistence/resume (`.cody/sessions/*.json`): `SessionMeta`, validated session ids, atomic saves, list/rename/delete, input history.
- `src/cody/subagents.py` - `SubagentRunner`: sequential one-off child agents for the `subagent` tool (isolated context, depth 1, optional `tools` whitelist, optional skill playbook, optional transcripts under `.cody/sessions/subagents/`).
- `src/cody/skills.py` - Agent Skills (open spec, agentskills.io): `Skill` dataclass, stdlib-only flat-YAML frontmatter parser, and `discover_skills` — built-in `src/cody/skills/` plus workspace `.agents/skills/` (malformed folders skipped with warnings; a workspace skill shadows a built-in of the same name).
- `src/cody/runtime/cancel.py` - `CancelToken`/`AgentCancelled` for cooperative run cancellation.
- `src/cody/tools/` - `Tool` dataclass and `ToolRegistry` (per-tool `modes` enforced in both `specs()` and `dispatch()`, argument coercion, workspace-scoped path resolution). Implementations: `files.py` (read/write/edit/move/copy/delete + `read_image` for the `image_read` tool), `patch.py` (apply_patch), `git.py`, `shell.py` (run_shell + the shared `run_argv` process runner), `checks.py` (run_tests/lint — shell-free pytest and auto-detecting linter), `web.py` (Exa search/fetch with retry/backoff, per-URL section-aware truncation, GitHub REST routing).
- `src/cody/ui/base.py` - `UI` protocol and `UIEvent`.
- `src/cody/ui/tui.py` - `TuiUI`: curses transcript of styled `Line`s, input box (history, bracketed paste), strip boxes (output box, Thinking strip, Tools strip, ask strip) stacked above the status line, popups (pick modal, text prompt, help, ask-user), Esc-Esc cancel, mode switch, mouse scroll, F2 verbose toggle. Ctrl-D exits; Ctrl-C is a silent no-op (SIGINT is routed through a flag so it never escapes the event loop as KeyboardInterrupt).
- `src/cody/ui/markdown.py` - stdlib Markdown-to-styled-rows renderer; rendering happens at draw time so resizing rewraps without rewriting stored data.
- `src/cody/ui/highlight.py` - conservative syntax highlighting for fenced code blocks.
- `tests/` - pytest suite covering agent, tools, modes, compaction, sessions, discovery, llama.cpp compat, TUI logic, subagents, reconnect, streaming, config, and commands. Helpers: `tests/fake_ui.py` (`FakeUI`), `tests/tui_smoke.py` (manual PTY harness against a fake llama.cpp server), `tests/standalone_auto_compact.py` (manual compaction harness against a live server).

## Conventions / invariants

- **Stdlib only** for runtime. Do not add external runtime dependencies.
- **No CLI surface**: `cody` parses no arguments. New settings belong in `config.py` (default + normalization) and the TUI (`/config` or a startup popup), never in flags.
- **Workspace safety**: file tools must resolve inside the workspace; reject path escapes. Read-only exception: PLAN-mode `file_read`/`file_read_batch` accept paths outside the workspace — the registry derives `allow_outside` from its mode and applies it after model-supplied arguments, so the gate cannot be overridden. Session ids are validated and path-checked the same way.
- **PLAN/BUILD modes**: default PLAN. Each tool declares its modes; availability is enforced twice — in `specs()` (advertised to the model) and `dispatch()` (callable). PLAN sees read/search/git-read/web tools plus plan-scoped `plan_write`/`plan_edit`/`plan_delete` and `ask_user` (PLAN-only). BUILD-only: `file_write`/`file_edit`/`apply_patch`/`file_move`/`file_copy`/`file_delete`/`run_shell`/`run_tests`/`lint`. PLAN mode may only write/edit `.cody/plans/*.md`, `.cody/project.md`, and `.cody/progress.md` when explicitly requested. Shell commands run without a confirmation dialog.
- **Sessions**: persisted under `.cody/sessions/`; may contain sensitive tool output. Save atomically; preserve resume behavior. Resuming restores the session's saved model over `config.model` (the startup model picker is skipped when resuming).
- **Context management**: prefer server-reported `usage`/`timings`; fall back to estimates marked `~`. The context limit comes from the loaded model's `meta.n_ctx` (router-safe), is corrected downward by the server's own overflow errors (authoritative), and is capped by `agent_context`. Pre-emptive auto-compaction fires at `compact_threshold` of the prompt budget (limit minus output reserve); a hard overflow error triggers one forced compact-and-retry per run; compaction summaries are anchored and structured — one summary block, updated in place on later compactions. Compaction cuts at whole tool-call groups (the tail boundary walks left only across consecutive tool results, landing on their issuing assistant — never through assistants, whose results are always inside the suffix tail); it strips `reasoning_content` from the retained tail except the last assistant turn (llama.cpp templates re-inject only the current turn's CoT, gpt-oss/harmony). The request-only view likewise strips reasoning from all but the last assistant message, so estimates match what the server counts. `/compact` persists the session immediately. Stale tool results (older than the newest `tool_results_clear_after`, default 5; 0 = off) are replaced with placeholders **in the request-only view only** (`_project_tool_results`, applied by `_request_messages` and the estimation paths) — stored sessions keep full tool output — so the auto-compact trigger sees the size the server will actually receive.
- **Transient history hygiene**: retry nudges and malformed tool calls must not persist. `sanitize_transient_nudges` / `sanitize_invalid_tool_calls` run on completed answers, cancellation, and session load.
- **Images (vision models)**: the `image_read` tool attaches workspace images for vision-capable models. Tool results carry metadata only; the registry keeps resolved paths in `pending_images`, and the agent re-reads/encodes them at request time, attaching an OpenAI `image_url` part to the latest user turn in the request-only view (`_request_messages`). Stored sessions never contain image bytes — resume is reference-free and safe. `run()` clears `pending_images` per turn. Vision capability is best-effort detection (`LLMClient.vision_supported` over `/props`: explicit modalities, mmproj keys, architecture markers) — the `image_read` tool is only advertised (and only dispatched) when detection is `True`; `False`/`None` hide it entirely (llama.cpp-first: a current server always answers, so unknown means unreachable/non-conforming and hiding the tool is cleaner than warning). The first successful attach also emits a one-time `info` hint that a server without an mmproj silently drops image parts (which looks like a broken tool to the model). `read_image` enforces a pixel budget (`images.IMAGE_MAX_PIXELS`, 16,777,216 px ≈ Qwen4's preprocessor limit) against the sniffed dimensions — no byte cap. Sub-agents inherit the parent's `vision_supported` at spawn time.
- **Modality icons**: the title bar and the models picker show glyphs right of the model name for detected input modalities (`📝` text, `📷` image, `🎤` audio, `🎬` video; `MODALITY_GLYPHS`/`modality_icons` in `ui/tui.py`), fed from `LLMClient.detected_modalities()` and refreshed at startup, resume, and the `/model` switch (`Session._refresh_modalities`). Detection is `/props` first, then the loaded-model `architecture` in `/v1/models` (router-safe).
- **Streaming**: handle SSE final usage/timings chunks (`choices=[]`) and `[DONE]`; do not surface `reasoning_content` as normal assistant content.
- **Markdown output**: keep stored assistant messages as raw Markdown; render abstract styled rows at draw time so resizing rewraps without rewriting session data.
- **ask_user UX** (PLAN mode only): ask prompts render as an " Ask user " strip box in the Thinking slot (stacked above the Tools strip, Thinking suppressed while open) — never a centered overlay over the transcript. The question is echoed to the transcript on open (`? ...` role `ask`) and the answer or skip on close (`→ ...` role `ask_answer`) via `_close_ask`.
- **Strip boxes**: the output box, Thinking strip, Tools strip, and ask strip stack bottom-up above the status line (`_strip_heights`); the ask box keeps a minimum height even on tight terminals because the run is blocked until the user answers.
- **Sub-agents**: the `subagent` tool is advertised only when a `SubagentRunner` is injected (the CLI wires one per agent in `_build_agent`; it reads llm/model/context settings from the agent at spawn time). Children run sequentially inside the parent's tool dispatch with a fresh context (sub-agent prompt + task brief); depth is 1 (child registries get no runner, no `subagent` tool, no `ask_user`, and no plan-write tools — the parent owns plan files). A child's mode must equal the parent's or be more restrictive (PLAN parents spawn PLAN children only). The optional `tools` whitelist restricts the child's registry (validated against the child's available tools — it cannot resurrect plan-write/`ask_user`/`subagent` — via `ToolRegistry.keep_only`); role-shaping is whitelist + task brief, sub-agents stay generic. The child event wrapper relabels only `status` events (stamped with the parent's `run_id` so the TUI keeps them) and drops tool/content/reasoning/usage events. Reports are char-capped with a metadata footer; `Agent.run(max_steps=...)` bounds child runs (`subagent_max_steps`); a cancelled child re-raises `AgentCancelled` so Esc stops the parent too.
- **Skills**: the catalog (name + description, capped at 40 via `MAX_SKILLS_IN_PROMPT`) is injected into system and sub-agent prompts; workspace `.agents/skills/` skills activate via plain `file_read` of their SKILL.md (progressive disclosure — no new tool). Built-in skills (`src/cody/skills/`) drive sub-agents only, through the `subagent` tool's `skill` param: the runner injects the SKILL.md body as the child's playbook, and the skill's `allowed-tools` frontmatter seeds or restricts the child's tool whitelist (it can only remove tools). Built-in skill resources ship via `[tool.setuptools.package-data]` in pyproject.toml — update those globs when adding new files. `.agents/` is scanned but never written by Cody.
- **`.cody/` notes are overwrite-gated**: a full replacement of `.cody/project.md`, `.cody/progress.md`, or `.cody/plans/*.md` requires the file to have been read in the current agent instance (the registry tracks reads per instance; a fresh registry — mode switch, sub-agent — starts empty) **and** `overwrite=true`; every such replacement is backed up to `.cody/backups/` (newest 3 per file) — refused attempts are not backed up. Appends, `file_edit`, and non-note files are ungated. Prefer `plan_write` with `append=true` or `plan_edit` for notes — this repo's progress file was wiped twice by accidental full-file overwrites before the guard existed.
- **Versioning / commits**: bump `__version__` in `src/cody/__init__.py` for every change (patch for bug fixes, minor for features) and append the version in parentheses to the commit subject (e.g. `Add feature (0.71.0)`). Commit each feature separately; do not leave features uncommitted. Test-only changes need no version bump.
- **Agent tests are split by concern**: `tests/test_agent.py` holds ONLY shared test doubles (`FakeLLM`, `StreamingLLM`, `make_agent`, message builders); tests live in `test_agent_core.py` (run loop/tool dispatch), `test_agent_images.py`, `test_agent_modes.py`, `test_agent_recovery.py`, and `test_agent_usage.py` (usage accounting + streaming, absorbed the old `test_agent_stream_perf.py`). When adding an agent test, put it in the matching module and import doubles from `test_agent`.

## Testing expectations

- Add or update tests for behavior changes.
- Run `PYTHONPATH=src python -m pytest -q` before finishing.
- For llama.cpp compatibility changes, include fixtures/tests mirroring real server responses when possible.
- TUI changes: `tests/test_tui_logic.py` covers the logic without a terminal; run `tests/tui_smoke.py` manually when end-to-end PTY behavior matters.

## Gotchas

- llama.cpp router mode: `/props` may report `n_ctx=0`; use loaded model `meta.n_ctx` from `/v1/models` when present.
- Some models emit `reasoning_content` deltas and large reasoning token counts; visible chat should show final/content deltas only.
- Session JSON files and tool outputs can include sensitive data; keep them local and avoid leaking in logs/docs.
- `.cody/` workspace artifacts (sessions, plans, notes, backups) are gitignored — per-workspace state, not repo content.
- `build/`, `*.egg-info`, caches, and `__pycache__` are generated artifacts; avoid committing them.
- `tests/tui_smoke.py` has a timing-sensitive wait (`queued: after compact`); a flake there may be the known race, not a regression.