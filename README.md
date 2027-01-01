# Cody

A local-first coding agent for [llama.cpp](https://github.com/ggerganov/llama.cpp), built with Python's standard library and a curses TUI.

Cody connects to a llama.cpp server on your network, reads and edits files, runs shell commands, and manages long coding sessions with automatic context compaction. Everything runs locally—no cloud dependencies, no API keys required (except optionally for Exa web search).

## Why Cody?

There are plenty of console based coding agents out there, but I wanted something a bit more simplistic that fit my
limited use case. Specifically, a llama.cpp server on the local lan in "router mode". I was annoyed by other options
that either required updating configuration for each model llama.cpp was serving, needed extra plugins, or were a bit
too limited due to broad compatability. Cody is focused only on the latest llama.cpp releases, running locally. This
may be _too_ focused for your needs, but should be a good starting point to fork and build into your own.

## Features

- **Local-first**: stdlib-only Python, no external runtime dependencies
- **TUI interface**: keyboard-first curses interface with mouse scroll, markdown rendering, syntax highlighting
- **Tool-calling agent**: reads/writes files, runs shell commands, searches code, fetches web content
- **Two modes**: PLAN (read-only analysis) and BUILD (full coding agent)
- **Context management**: automatic compaction, token tracking, output size caps
- **Session persistence**: save, resume, and manage coding sessions
- **Project awareness**: `.cody/` folder for project context, progress tracking, and plans
- **Sub-agents**: spawn isolated child agents for parallel work or specialized tasks
- **Skills system**: reusable tool configurations for common workflows

## Requirements

- Python 3.11 or later
- An interactive terminal (Cody is TUI-only)
- A running llama.cpp server with a model that supports tool calling

Start a llama.cpp server:

```bash
./llama-server -m model.gguf --host 0.0.0.0 --port 9931
```

## Install

From the repository:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Or install without dev dependencies:

```bash
pip install .
```

## Usage

Run Cody from your project directory:

```bash
cd /path/to/your-project
cody
```

Cody reads settings from `~/.config/cody/config.json`. It takes no command-line arguments—configure everything through the config file or the in-TUI `/config` command.

### First run

On startup in a new workspace, Cody prompts to initialize a `.cody/` project folder. This folder stores project context, session history, and plans.

If the server exposes multiple models and no default is configured, Cody asks which one to use and saves your choice.

If the configured server is unreachable, Cody probes common local endpoints on port 9931 (then legacy 8080) and exits with a clear error if discovery fails.

### Keyboard shortcuts

- `Enter` — send message
- `Shift+Enter` or `Alt+Enter` — insert newline
- `Tab` — autocomplete slash commands
- `Shift+Tab` or `Tab` (empty input) — switch PLAN/BUILD mode
- `Esc Esc` — cancel active run
- `Ctrl-D` — exit
- `Ctrl-L` — clear screen
- `F2` — toggle verbose tool output
- `PgUp`/`PgDn` or mouse wheel — scroll transcript

### Slash commands

- `/help` — show available commands
- `/models` — switch model for this session
- `/config` — open configuration popup
- `/plan` or `/build` — switch mode
- `/compact` — manually compact context
- `/context` — show context usage and generation speed
- `/sessions` — manage saved sessions
- `/new` — start a new session
- `/clear` — clear current transcript
- `/queue` — show queued prompts
- `/cancel` — cancel active run
- `/exit` — quit Cody

## Project folder

Cody keeps per-project files in `.cody/` at the workspace root:

```text
.cody/
  project.md    # project-specific instructions (included in system prompt)
  progress.md   # goals, decisions, and progress log
  plans/        # PLAN-mode plans written by Cody
  sessions/     # saved conversation sessions
```

Cody will not create `.cody/` silently—it prompts on startup. In PLAN mode, Cody can read and write `.cody/plans/*.md`, `.cody/project.md`, and `.cody/progress.md`.

## Configuration

Single config file: `~/.config/cody/config.json` (or `$XDG_CONFIG_HOME/cody/config.json`).

```json
{
  "base_url": "http://localhost:9931/v1",
  "model": "",
  "temperature": 1.0,
  "compact_threshold": 0.8,
  "compact_keep_tokens": 6000,
  "output_size_percent": 12,
  "connection_retries": 3,
  "agent_context": 196608,
  "subagent_context": 98304
}
```

Most settings can be changed in the TUI with `/config`. The model chosen by the startup picker is saved automatically.

### Context limits

Cody queries the server for the hard context limit. `agent_context` (default `196608` = 192k) is a soft ceiling: the effective limit is the smaller of the server-reported size and `agent_context`. Set it to `0` to use the server limit uncapped.

`output_size_percent` (default `12`) caps each response at that percentage of the context size. Set it to `0` to omit the cap.

### Compaction

When context reaches `compact_threshold` (default `0.8` = 80%) of the prompt budget, Cody compacts older conversation into a summary and keeps recent messages. `compact_keep_tokens` (default `6000`) sets how many recent tokens to preserve.

Run `/compact` to compact manually at any time.

### Connection retries

`connection_retries` (default `3`, range `0-10`) sets how many retries happen after the initial attempt. Delays are 1s, 2s, 4s, and so on.

## Web search

Cody exposes two read-only web tools in both modes:

- `web_search_exa` — describe the ideal page and an objective; returns clean text from top results
- `web_fetch_exa` — read one or more URLs as clean text

These use Exa's public MCP endpoint and do not require an API key. If you have an Exa key and want higher limits, set `EXA_API_KEY` in your environment. Web output is capped at 20,000 characters per call.

## Modes

Cody has two modes and defaults to **PLAN** on startup:

### PLAN mode

Analyze and plan. The agent sees read-only tools:

- File reading and searching
- Read-only git commands
- Web search
- `ask_user` for interactive clarification
- Plan-scoped write tools (`.cody/plans/*.md`, `.cody/project.md`, `.cody/progress.md`)

Shell and general file editing are not available in PLAN mode.

### BUILD mode

Normal coding agent. Full access to:

- All read/search tools
- File writing and editing
- Shell commands
- Test runner and linter
- Web search

Switch with `/plan`, `/build`, or `Shift+Tab`. Mode switches keep the current session and context. Switching is blocked while an agent run is active.

## Sessions

Cody saves sessions in `.cody/sessions/` so you can exit and resume later.

- On startup, Cody prompts to resume the most recent session, start a new one, or choose a saved session
- `/sessions` opens a picker to resume, rename, or delete saved sessions
- `/new` starts a new session
- `/clear` clears the current session transcript

## Sub-agents

Cody can spawn isolated child agents for parallel work or specialized tasks. Sub-agents:

- Run with a fresh context window
- Cannot see the parent conversation
- Return a concise report
- Can be restricted to a subset of tools
- Run at depth 1 (children cannot spawn grandchildren)

The `subagent` tool is only advertised when a `SubagentRunner` is configured.

## Skills system

Skills are reusable tool configurations with:

- A name and description
- An optional tool whitelist
- Optional skill-specific instructions

Built-in skills live in `src/cody/skills/`. Workspace skills can be placed in `.agents/skills/`.

## Safety notes

- **Shell commands** run without confirmation in BUILD mode
- **File tools** are scoped to the workspace directory
- **Git commands** are read-only and show only changes under the workspace
- **Web tools** send queries to Exa's public endpoint
- **Tool outputs** are truncated to keep context size manageable
- **Symlinks** are handled safely (workspace-scoped, no escapes)

## Development

Run tests:

```bash
PYTHONPATH=src python -m pytest -q
```

Run the TUI smoke test (requires a real terminal):

```bash
PYTHONPATH=src python tests/tui_smoke.py
```

## License

Cody is free software: you can redistribute it and/or modify it under the terms of the **GNU General Public License as published by the Free Software Foundation, either version 3 of the License** (see [LICENSE](LICENSE)).

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.