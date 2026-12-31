from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..runtime.cancel import AgentCancelled
from .files import (
    MAX_FILE_INFO_PATHS,
    MAX_READ_BYTES,
    MAX_READ_FILES,
    file_copy,
    file_delete,
    file_edit,
    file_info,
    glob_paths,
    grep_paths,
    list_dir,
    file_move,
    file_read,
    file_read_batch,
    file_write,
    read_image,
    resolve_workspace_path,
)
from .checks import lint, run_tests
from .git import git_diff, git_log, git_show, git_status
from .patch import MAX_EDITS, apply_patch
from .shell import MAX_TIMEOUT, run_shell
from .web import MAX_FETCH_CHARS, MAX_URLS, web_fetch, web_search


MAX_ASK_CHOICES = 8
SOMETHING_ELSE = "Something else..."


def _display_path(cwd: Path, path: Any) -> str:
    """Human-friendly, workspace-relative path for a diff header."""
    if not isinstance(path, str):
        return str(path)
    p = Path(path)
    if p.is_absolute():
        try:
            return str(p.relative_to(cwd))
        except ValueError:
            return str(p)
    return str(p)


def _read_or_empty(cwd: Path, path: Any) -> str:
    """Read a file's current text, or "" if missing/unreadable/outside workspace."""
    try:
        return resolve_workspace_path(cwd, str(path)).read_text(encoding="utf-8", errors="replace")
    except (ValueError, OSError, TypeError):
        return ""


def _wrote_ok(result: str) -> bool:
    # file_write returns "Wrote N characters to rel" on overwrite/create and
    # "Appended N characters to rel" on append; only the former gets a diff.
    return isinstance(result, str) and result.startswith("Wrote ")


def _edit_ok(result: str) -> bool:
    return isinstance(result, str) and result.startswith("Replaced ")


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    modes: frozenset[str] = frozenset({"plan", "build"})


class ToolRegistry:
    def __init__(
        self,
        cwd: Path,
        mode: str = "build",
        ask_user: Callable[[str, list[str] | None], str | None] | None = None,
        subagent_runner: Any = None,
        child: bool = False,
        list_models_fn: Callable[[], list[dict[str, Any]]] | None = None,
        emit: Callable[[Any], None] | None = None,
    ):
        self.cwd = cwd.resolve()
        self.mode = mode if mode in {"plan", "build"} else "build"
        self.cancel_token = None
        # Resolved absolute paths of images attached via image_read this run;
        # the agent re-reads/encodes these at request time. Cleared per turn.
        self.pending_images: list[Path] = []
        self.ask_user = ask_user
        # ``child`` marks a sub-agent registry: planning-file writes are not
        # offered to children (the parent owns plan files), and no subagent
        # runner is injected, so children cannot spawn grandchildren (depth 1).
        self.child = child
        self.subagent_runner = subagent_runner
        # Optional sink for tool-emitted UIEvents (currently inline diffs from
        # edit tools). Mirrors subagents' emit callback; None disables emission.
        self.emit = emit
        # Callable returning per-model name+capability dicts for the
        # list_models tool (wired by the CLI from the parent LLMClient).
        # Parent-only: children cannot switch models, so a child registry
        # never advertises list_models.
        self.list_models_fn = list_models_fn
        self._tools: dict[str, Tool] = {}
        # Files read through this registry instance: a full replacement of a
        # plan note requires the note to have been read first (session-scoped;
        # a fresh registry — mode switch, sub-agent — starts empty).
        self._read_paths: set[Path] = set()
        self._register_defaults()
        if child:
            for name in ("plan_write", "plan_edit", "plan_delete"):
                self._tools.pop(name, None)
        if subagent_runner is not None:
            self.register(self._subagent_tool())
        if list_models_fn is not None and not child:
            self.register(self._list_models_tool())

    def set_subagent_runner(self, runner: Any) -> None:
        """Attach a sub-agent runner after construction (CLI wires it once the
        parent Agent exists, since the runner reads settings from the agent)."""
        self.subagent_runner = runner
        if runner is not None and not any(t.name == "subagent" for t in self._tools.values()):
            self.register(self._subagent_tool())

    def emit_diff(self, display_path: str, before: str, after: str) -> None:
        """Compute a unified diff and emit a tool_diff UIEvent, if a sink is set.

        Presentation-only: the diff never reaches the model or the stored
        session, it only drives transcript rendering. No-op when no emit sink
        is wired (tests, sub-agents without a UI) or when the content is
        unchanged.
        """
        if self.emit is None:
            return
        from .diff import make_diff
        from ..ui.base import UIEvent

        diff = make_diff(display_path, before, after)
        if diff is None:
            return
        event = UIEvent(type="tool_diff", data={"diff": diff})
        try:
            self.emit(event)
        except Exception as exc:  # pragma: no cover - defensive
            # A broken UI sink must never break a tool call. Diff/event
            # construction above is deliberately outside the guard so a real
            # bug there surfaces instead of being swallowed.
            import logging

            logging.getLogger(__name__).debug("tool_diff emit failed: %s", exc)

    def _write_file(self, args: dict[str, Any], plan_only: bool) -> str:
        """file_write wrapper that emits an inline diff for overwrite/new files.

        Appends are skipped (a diff against the whole file would be misleading);
        only overwrites/creates get a diff, matching the edit-tool convention.
        """
        path = args.get("path")
        append = bool(args.get("append"))
        before = ""
        if not append and isinstance(path, str):
            before = _read_or_empty(self.cwd, path)
        result = file_write(self.cwd, plan_only=plan_only, read_paths=self._read_paths, **args)
        if not append and _wrote_ok(result):
            self.emit_diff(_display_path(self.cwd, path), before, str(args.get("content", "")))
        return result

    def _edit_file(self, args: dict[str, Any], plan_only: bool = False) -> str:
        """file_edit wrapper that emits an inline diff for successful edits."""
        path = args.get("path")
        before = _read_or_empty(self.cwd, path)
        result = file_edit(self.cwd, plan_only=plan_only, **args)
        if _edit_ok(result):
            after = _read_or_empty(self.cwd, path)
            self.emit_diff(_display_path(self.cwd, path), before, after)
        return result

    def _apply_patch(self, args: dict[str, Any]) -> str:
        """apply_patch wrapper that emits an inline diff per touched file.

        apply_patch is multi-file and atomic, so we snapshot each referenced
        file before the call and re-read after a successful apply, emitting one
        diff per file that actually changed.
        """
        edits = args.get("edits")
        paths: list[str] = []
        if isinstance(edits, list):
            for raw in edits:
                if isinstance(raw, dict) and isinstance(raw.get("path"), str):
                    paths.append(raw["path"])
        before_map = {p: _read_or_empty(self.cwd, p) for p in paths}
        result = apply_patch(self.cwd, args.get("edits", []), cancel_token=self.cancel_token)
        if isinstance(result, str) and result.startswith("Applied "):
            for p in paths:
                after = _read_or_empty(self.cwd, p)
                if before_map.get(p) != after:
                    self.emit_diff(_display_path(self.cwd, p), before_map.get(p, ""), after)
        return result

    def _list_models_tool(self) -> Tool:
        """The list_models tool: lets the parent agent query available model
        ids + capabilities so it can pass a specific model to subagent."""
        fn = self.list_models_fn
        def handler(args: dict[str, Any]) -> str:
            if fn is None:
                return "Error: model listing is unavailable."
            try:
                models = fn()
            except Exception as e:
                return f"Error: failed to list models: {e}"
            if not models:
                return "No models available."
            lines: list[str] = []
            for m in models:
                name = m.get("name", "?")
                caps: list[str] = []
                if m.get("vision") is True:
                    caps.append("vision")
                elif m.get("vision") is False:
                    caps.append("no-vision")
                ctx = m.get("context")
                if isinstance(ctx, int) and ctx > 0:
                    caps.append(f"ctx={ctx}")
                loaded = m.get("loaded")
                if loaded is True:
                    caps.append("loaded")
                elif loaded is False:
                    caps.append("not loaded")
                suffix = f" ({', '.join(caps)})" if caps else ""
                lines.append(f"- {name}{suffix}")
            return "Available models:\n" + "\n".join(lines)
        return Tool(
            name="list_models",
            description=(
                "List the models available on the server with their capabilities "
                "(vision, context length, load state). Use this to discover a model "
                "name to pass to the subagent tool's model parameter."
            ),
            parameters={
                "type": "object",
                "properties": {},
            },
            handler=handler,
            modes={"plan", "build"},
        )

    def _register_defaults(self) -> None:
        # PLAN mode may read files outside the workspace (a read-only research
        # escape hatch); BUILD stays workspace-scoped. The registry's mode
        # decision is applied after any model-supplied arguments, so callers
        # cannot smuggle ``allow_outside`` past the mode gate.
        read_outside_note = (
            " In PLAN mode this tool may also read files outside the workspace via absolute paths."
            if self.mode == "plan"
            else ""
        )
        self.register(
            Tool(
                name="file_read",
                description="Read a text file in the workspace. Returns content with line numbers." + read_outside_note,
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path, relative to workspace or absolute"},
                        "offset": {"type": "integer", "description": "1-based line number to start from", "minimum": 1},
                        "limit": {"type": "integer", "description": "Maximum number of lines to read", "minimum": 1},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
                handler=lambda args: file_read(
                    self.cwd, read_tracker=self._read_paths,
                    **{**args, "allow_outside": self.mode == "plan"},
                ),
            )
        )
        self.register(
            Tool(
                name="file_read_batch",
                description=(
                    "Read several text files in one call. Returns each file's content with line "
                    "numbers, up to a total output cap. Read-only; available in PLAN and BUILD "
                    "modes." + read_outside_note
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "files": {
                            "type": "array",
                            "description": f"Files to read (1-{MAX_READ_FILES})",
                            "minItems": 1,
                            "maxItems": MAX_READ_FILES,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "File path, relative to workspace or absolute"},
                                    "offset": {"type": "integer", "description": "1-based line number to start from", "minimum": 1},
                                    "limit": {"type": "integer", "description": "Maximum number of lines to read", "minimum": 1, "maximum": 5000},
                                },
                                "required": ["path"],
                                "additionalProperties": False,
                            },
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": "Total output cap in characters",
                            "minimum": 1000,
                            "maximum": MAX_READ_BYTES,
                            "default": MAX_READ_BYTES,
                        },
                    },
                    "required": ["files"],
                    "additionalProperties": False,
                },
                handler=lambda args: file_read_batch(
                    self.cwd,
                    args.get("files", []),
                    int(args.get("max_chars", MAX_READ_BYTES)),
                    cancel_token=self.cancel_token,
                    allow_outside=self.mode == "plan",
                    read_tracker=self._read_paths,
                ),
            )
        )
        self.register(
            Tool(
                name="image_read",
                description=(
                    "Attach a workspace image (png/jpg/jpeg/gif/webp/bmp) to the conversation so a "
                    "vision-capable model can see it. Returns the image's metadata (path, type, size, "
                    "dimensions); the image bytes are attached to this request as an image part and "
                    "are already in your context when you respond — describe or transcribe them "
                    "directly. They are NOT stored in the transcript. Only useful if the loaded "
                    "model supports vision; a non-vision model will ignore the image."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Workspace-relative image path"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
                handler=lambda args: self._image_read(args),
            )
        )
        self.register(
            Tool(
                name="file_info",
                description=(
                    "Return metadata for one or more workspace files, directories, or symlinks: "
                    "kind, size, modification time, permissions, binary flag, optional line count, "
                    "and whether a symlink target stays inside the workspace. Read-only; available "
                    "in PLAN and BUILD modes."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "paths": {
                            "type": "array",
                            "description": f"Paths to inspect (1-{MAX_FILE_INFO_PATHS})",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": MAX_FILE_INFO_PATHS,
                        },
                        "line_count": {
                            "type": "boolean",
                            "description": "Count lines in regular text files (capped at 5 MB per file)",
                            "default": False,
                        },
                    },
                    "required": ["paths"],
                    "additionalProperties": False,
                },
                handler=lambda args: file_info(
                    self.cwd,
                    args.get("paths", []),
                    bool(args.get("line_count", False)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="glob",
                description=(
                    "Find files, directories, or both in the workspace by glob pattern "
                    "(e.g. **/*.py). Read-only."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Glob pattern relative to search path"},
                        "path": {"type": "string", "description": "Directory/file base path", "default": "."},
                        "type": {
                            "type": "string",
                            "description": "Entry type to return",
                            "enum": ["file", "dir", "any"],
                            "default": "file",
                        },
                        "limit": {"type": "integer", "description": "Max results", "default": 200},
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
                handler=lambda args: "\n".join(glob_paths(
                    self.cwd,
                    args["pattern"],
                    args.get("path", "."),
                    int(args.get("limit", 200)),
                    cancel_token=self.cancel_token,
                    entry_type=args.get("type", "file"),
                )) or "(no matches)",
            )
        )
        self.register(
            Tool(
                name="grep",
                description=(
                    "Search file contents in the workspace with regex or literal text. "
                    "Skips common generated dirs. Read-only."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regex pattern, or literal text when literal=true"},
                        "path": {"type": "string", "description": "File or directory to search", "default": "."},
                        "include": {"type": "string", "description": "Glob filter for files, e.g. *.py"},
                        "exclude": {
                            "type": "array",
                            "description": "Glob patterns for files or directories to skip (up to 10)",
                            "items": {"type": "string"},
                            "maxItems": 10,
                        },
                        "literal": {"type": "boolean", "description": "Treat pattern as literal text", "default": False},
                        "ignore_case": {"type": "boolean", "description": "Case-insensitive search", "default": False},
                        "context": {
                            "type": "integer",
                            "description": "Lines of context before and after each match",
                            "minimum": 0,
                            "maximum": 10,
                            "default": 0,
                        },
                        "output": {
                            "type": "string",
                            "description": "Return matching lines or just file paths",
                            "enum": ["content", "files"],
                            "default": "content",
                        },
                        "limit": {"type": "integer", "description": "Max matches (or files for output=files)", "default": 200},
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
                handler=lambda args: _format_grep(grep_paths(
                    self.cwd,
                    args["pattern"],
                    args.get("path", "."),
                    args.get("include"),
                    bool(args.get("literal", False)),
                    int(args.get("limit", 200)),
                    cancel_token=self.cancel_token,
                    ignore_case=bool(args.get("ignore_case", False)),
                    exclude=args.get("exclude"),
                    context=int(args.get("context", 0)),
                    files_only=args.get("output", "content") == "files",
                )),
            )
        )
        self.register(
            Tool(
                name="list_dir",
                description="List files and directories in a workspace path. Read-only.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path", "default": "."},
                        "limit": {"type": "integer", "description": "Max entries", "default": 200},
                    },
                    "additionalProperties": False,
                },
                handler=lambda args: list_dir(self.cwd, args.get("path", "."), int(args.get("limit", 200)), cancel_token=self.cancel_token),
            )
        )
        self.register(
            Tool(
                name="git_status",
                description=(
                    "Show compact working-tree status and the current branch. "
                    "Read-only; available in PLAN and BUILD modes."
                ),
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                handler=lambda _args: git_status(self.cwd, cancel_token=self.cancel_token),
            )
        )
        self.register(
            Tool(
                name="git_diff",
                description=(
                    "Show a unified diff of unstaged or staged changes, optionally limited "
                    "to a workspace path. Read-only; available in PLAN and BUILD modes."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Optional workspace path to limit the diff"},
                        "staged": {"type": "boolean", "description": "Show staged changes instead of unstaged", "default": False},
                        "stat": {"type": "boolean", "description": "Show a change summary instead of the full diff", "default": False},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=lambda args: git_diff(
                    self.cwd,
                    args.get("path", ""),
                    bool(args.get("staged", False)),
                    bool(args.get("stat", False)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="git_log",
                description=(
                    "Show recent commits (hash, date, author, subject), optionally limited to a "
                    "workspace path. Read-only; available in PLAN and BUILD modes."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Optional workspace path to limit history"},
                        "limit": {
                            "type": "integer",
                            "description": "Number of commits to return",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 20,
                        },
                        "stat": {"type": "boolean", "description": "Include per-commit file statistics", "default": False},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=lambda args: git_log(
                    self.cwd,
                    args.get("path", ""),
                    int(args.get("limit", 20)),
                    bool(args.get("stat", False)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="git_show",
                description=(
                    "Show a commit, tag, or revision range, optionally limited to a workspace path. "
                    "Use git_log to find revisions. Read-only; available in PLAN and BUILD modes."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "rev": {"type": "string", "description": "Revision to show, e.g. HEAD or HEAD~2", "default": "HEAD"},
                        "path": {"type": "string", "description": "Optional workspace path to limit output"},
                        "stat": {"type": "boolean", "description": "Include file statistics", "default": False},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=lambda args: git_show(
                    self.cwd,
                    args.get("rev", "HEAD"),
                    args.get("path", ""),
                    bool(args.get("stat", False)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="web_search_exa",
                description=(
                    "Search the web for current information, news, facts, people, or companies. "
                    "Describe the ideal page rather than keywords, and state an objective: what should "
                    "rank first, what to exclude, and which facts to pull. Returns clean text from the "
                    "top results. Read-only; sends the query to Exa (mcp.exa.ai)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Semantically rich description of the ideal page, not just keywords. "
                                "Optionally include category:people or category:company."
                            ),
                            "minLength": 1,
                        },
                        "objective": {
                            "type": "string",
                            "description": (
                                "Goal for this search: which documents should rank first, which to "
                                "exclude, and which specific facts or figures to pull."
                            ),
                            "minLength": 1,
                            "maxLength": 4096,
                        },
                        "numResults": {
                            "type": "integer",
                            "description": "Number of search results to return",
                            "minimum": 1,
                            "maximum": 10,
                            "default": 10,
                        },
                    },
                    "required": ["query", "objective"],
                    "additionalProperties": False,
                },
                handler=lambda args: web_search(
                    args.get("query", ""),
                    args.get("objective", ""),
                    int(args.get("numResults", 10)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="web_fetch_exa",
                description=(
                    "Read one or more known web pages as clean markdown/text. Batch multiple URLs "
                    "in one call. Use after web_search_exa when highlights are insufficient. "
                    "GitHub pull/issue pages (github.com/<owner>/<repo>/pulls|issues|pull/<n>) are "
                    "fetched directly from the GitHub REST API in compact form. "
                    "Read-only; sends the URLs to Exa (mcp.exa.ai)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "urls": {
                            "type": "array",
                            "description": "URLs to read; batch multiple URLs in one call",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": MAX_URLS,
                        },
                        "maxCharacters": {
                            "type": "integer",
                            "description": "Maximum characters to extract per page",
                            "minimum": 1,
                            "maximum": MAX_FETCH_CHARS,
                            "default": 3000,
                        },
                    },
                    "required": ["urls"],
                    "additionalProperties": False,
                },
                handler=lambda args: web_fetch(
                    args.get("urls", []),
                    int(args.get("maxCharacters", 3000)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="file_write",
                description=(
                    "Create or overwrite a text file in the workspace. For large files, write a small first "
                    "chunk and then append more chunks; keep each tool call under about 4,000 characters. "
                    "Replacing an existing .cody note requires reading it first this session and "
                    "overwrite=true (backups are kept under .cody/backups/). Only available in BUILD mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path, relative to workspace or absolute"},
                        "content": {"type": "string", "description": "Content to write"},
                        "append": {"type": "boolean", "description": "Append to the file instead of overwriting", "default": False},
                        "overwrite": {"type": "boolean", "description": "Replace an existing .cody note deliberately (required for full note overwrites; the note must have been read this session)", "default": False},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: self._write_file(args, plan_only=False),
            )
        )
        self.register(
            Tool(
                name="file_edit",
                description=(
                    "Replace exact text in an existing file. Keep old_string/new_string small (under about "
                    "4,000 characters each). For large rewrites, use file_write in chunks (append=true) or "
                    "make multiple small file_edit calls. Only available in BUILD mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path, relative to workspace or absolute"},
                        "old_string": {"type": "string", "description": "Exact text to find"},
                        "new_string": {"type": "string", "description": "Replacement text"},
                        "replace_all": {"type": "boolean", "description": "Replace all occurrences"},
                    },
                    "required": ["path", "old_string", "new_string"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=self._edit_file,
            )
        )
        self.register(
            Tool(
                name="apply_patch",
                description=(
                    "Apply a preflighted batch of exact text replacements across one or more files. "
                    "All edits are checked before any file is written, and successful writes are "
                    "rolled back if a later write fails. Keep each old_string/new_string small "
                    "(under about 4,000 characters) and split large changes into multiple calls. "
                    "Only available in BUILD mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "edits": {
                            "type": "array",
                            "description": f"1-{MAX_EDITS} exact text replacements",
                            "minItems": 1,
                            "maxItems": MAX_EDITS,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "File path, relative to workspace or absolute"},
                                    "old_string": {"type": "string", "description": "Exact text to find"},
                                    "new_string": {"type": "string", "description": "Replacement text"},
                                    "replace_all": {"type": "boolean", "description": "Replace every occurrence", "default": False},
                                },
                                "required": ["path", "old_string", "new_string"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["edits"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=self._apply_patch,
            )
        )
        self.register(
            Tool(
                name="file_delete",
                description=(
                    "Delete a file or symlink in the workspace. Fails on directories; use "
                    "run_shell for recursive removal. Only available in BUILD mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path, relative to workspace or absolute"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: file_delete(self.cwd, plan_only=False, **args),
            )
        )
        self.register(
            Tool(
                name="file_move",
                description=(
                    "Move or rename a workspace file or directory, creating destination parents. "
                    "Set overwrite=true to replace an existing non-directory destination. "
                    "Only available in BUILD mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "Existing path to move"},
                        "destination": {"type": "string", "description": "New path"},
                        "overwrite": {
                            "type": "boolean",
                            "description": "Replace an existing non-directory destination",
                            "default": False,
                        },
                    },
                    "required": ["source", "destination"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: file_move(self.cwd, **args),
            )
        )
        self.register(
            Tool(
                name="file_copy",
                description=(
                    "Copy a workspace file, symlink, or directory, creating destination parents. "
                    "Set overwrite=true to replace an existing non-directory destination. "
                    "Only available in BUILD mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": "Existing path to copy"},
                        "destination": {"type": "string", "description": "New path"},
                        "overwrite": {
                            "type": "boolean",
                            "description": "Replace an existing non-directory destination",
                            "default": False,
                        },
                    },
                    "required": ["source", "destination"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: file_copy(self.cwd, **args),
            )
        )
        self.register(
            Tool(
                name="plan_write",
                description=(
                    "Create or overwrite a planning note. Allowed paths: .cody/plans/*.md, "
                    ".cody/project.md, .cody/progress.md. "
                    "Always pass append=true when adding to an existing note — replacing one "
                    "requires reading it first this session plus overwrite=true (backups go to "
                    ".cody/backups/). For large notes, write a small first chunk and append more "
                    "chunks; keep each tool call under about 4,000 characters. "
                    "Only available in PLAN mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Planning file path, relative to workspace or absolute"},
                        "content": {"type": "string", "description": "Content to write"},
                        "append": {"type": "boolean", "description": "Append to the file instead of overwriting", "default": False},
                        "overwrite": {"type": "boolean", "description": "Replace the note deliberately (the note must have been read this session)", "default": False},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
                modes=frozenset({"plan"}),
                handler=lambda args: self._write_file(args, plan_only=True),
            )
        )
        self.register(
            Tool(
                name="plan_edit",
                description=(
                    "Replace exact text in an existing planning note. Allowed paths: "
                    ".cody/plans/*.md, .cody/project.md, .cody/progress.md. "
                    "Keep old_string/new_string small (under about 4,000 characters each); for large "
                    "changes use plan_write in chunks (append=true) or multiple small edits. "
                    "Only available in PLAN mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Planning file path, relative to workspace or absolute"},
                        "old_string": {"type": "string", "description": "Exact text to find"},
                        "new_string": {"type": "string", "description": "Replacement text"},
                        "replace_all": {"type": "boolean", "description": "Replace all occurrences"},
                    },
                    "required": ["path", "old_string", "new_string"],
                    "additionalProperties": False,
                },
                modes=frozenset({"plan"}),
                handler=lambda args: self._edit_file(args, plan_only=True),
            )
        )
        self.register(
            Tool(
                name="plan_delete",
                description=(
                    "Delete an existing planning note. Allowed paths: .cody/plans/*.md, "
                    ".cody/project.md, .cody/progress.md. Only available in PLAN mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Planning file path, relative to workspace or absolute"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
                modes=frozenset({"plan"}),
                handler=lambda args: file_delete(self.cwd, plan_only=True, **args),
            )
        )
        self.register(
            Tool(
                name="ask_user",
                description=(
                    "Ask the user a clarifying question in the TUI and wait for their answer. "
                    "Optional choices (1-8 strings) show a numbered picker; Cody appends "
                    "'Something else...' for free text. Without choices, the user types a "
                    "multiline answer. Esc skips the question. Only available in PLAN mode."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Question to show the user"},
                        "choices": {
                            "type": "array",
                            "description": f"Optional predefined answers (1-{MAX_ASK_CHOICES}); Cody adds '{SOMETHING_ELSE}'",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": MAX_ASK_CHOICES,
                        },
                    },
                    "required": ["question"],
                    "additionalProperties": False,
                },
                modes=frozenset({"plan"}),
                handler=self._ask_user,
            )
        )
        self.register(
            Tool(
                name="run_shell",
                description="Run a shell command in the workspace. Use for tests, git, builds, and other CLI tasks. Only available in BUILD mode.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute"},
                        "timeout": {"type": "integer", "description": "Timeout in seconds (max 300)", "minimum": 1, "maximum": 300},
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: run_shell(self.cwd, cancel_token=self.cancel_token, **args),
            )
        )
        self.register(
            Tool(
                name="run_tests",
                description=(
                    "Run the pytest suite in the workspace without a shell. Use after "
                    "making changes to verify them. Optional workspace-relative 'target' "
                    "(file or directory) narrows the run; 'keyword' applies a -k filter. "
                    "Runs under the interpreter Cody itself uses; for a different "
                    "environment use run_shell."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Optional workspace-relative path (file or directory) to test"},
                        "keyword": {"type": "string", "description": "Optional pytest -k filter expression"},
                        "timeout": {"type": "integer", "description": "Timeout in seconds (default 300, max 300)"},
                    },
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: run_tests(
                    self.cwd,
                    target=args.get("target", ""),
                    keyword=args.get("keyword", ""),
                    timeout=int(args.get("timeout", MAX_TIMEOUT)),
                    cancel_token=self.cancel_token,
                ),
            )
        )
        self.register(
            Tool(
                name="lint",
                description=(
                    "Run the workspace linter without a shell. Auto-detects an installed "
                    "linter (prefers ruff, then flake8, pylint, pyflakes) unless 'tool' "
                    "names one. 'path' defaults to the "
                    "workspace root. Use before finishing a change to catch style issues."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Workspace-relative path or directory to lint (default '.')"},
                        "tool": {"type": "string", "enum": ["ruff", "flake8", "pylint", "pyflakes"], "description": "Linter to run; defaults to the configured/auto-detected one"},
                        "timeout": {"type": "integer", "description": "Timeout in seconds (default 300, max 300)"},
                    },
                    "additionalProperties": False,
                },
                modes=frozenset({"build"}),
                handler=lambda args: lint(
                    self.cwd,
                    path=args.get("path", "."),
                    tool=args.get("tool"),
                    timeout=int(args.get("timeout", MAX_TIMEOUT)),
                    cancel_token=self.cancel_token,
                ),
            )
        )

    def _subagent_tool(self) -> Tool:
        return Tool(
            name="subagent",
            description=(
                "Delegate one self-contained task to a sub-agent with its own fresh context "
                "window. Use it for work that would flood this conversation: broad codebase "
                "exploration, noisy multi-step research, test runs, or log analysis. The "
                "sub-agent cannot see this conversation or ask the user questions; the task "
                "brief must include all needed context and file paths. It returns a concise "
                "final report. Optional mode: 'plan' for a read-only researcher or 'build' "
                "for an implementer; defaults to the current mode (PLAN mode can only spawn "
                "PLAN sub-agents). An optional `tools` whitelist (names from your own "
                "toolset) restricts what the child may use; combine it with a role-framed "
                "brief to shape specialists (researcher, reviewer). An optional "
                "`skill` names a skill from the Skills catalog: its SKILL.md becomes "
                "the child's authoritative playbook, and its allowed-tools "
                "frontmatter seeds or restricts the `tools` whitelist."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Self-contained task brief for the sub-agent"},
                    "context": {"type": "string", "description": "Optional background the sub-agent needs (relevant files, constraints, prior findings)"},
                    "label": {"type": "string", "description": "Optional short name shown in progress output"},
                    "mode": {"type": "string", "enum": ["plan", "build"], "description": "Sub-agent mode; defaults to the current mode"},
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional whitelist of tool names the sub-agent may use; "
                            "defaults to the full toolset for its mode. Shape the child's "
                            "role with the whitelist plus a role-framed task brief "
                            "(e.g. research: file_read/grep/glob/web only; review: "
                            "read/search/git plus run_tests/lint, no write tools)."
                        ),
                    },
                    "skill": {
                        "type": "string",
                        "description": (
                            "Optional skill name (from the Skills catalog): its SKILL.md "
                            "instructions drive the child, and its allowed-tools "
                            "frontmatter seeds or restricts the tools whitelist."
                        ),
                    },
                    "model": {
                        "type": "string",
                        "description": (
                            "Optional model id for the sub-agent to run on (e.g. a "
                            "dedicated vision/OCR model). Call list_models to see "
                            "available model names and capabilities. Defaults to "
                            "this session's model when omitted."
                        ),
                    },
                },
                "required": ["task"],
                "additionalProperties": False,
            },
            handler=self._handle_subagent,
        )

    def _handle_subagent(self, args: dict[str, Any]) -> str:
        runner = self.subagent_runner
        if runner is None:
            return "Error: sub-agent runner is not available"
        task = str(args.get("task", "") or "").strip()
        if not task:
            return "Error: task must be a non-empty string"
        context = args.get("context") or ""
        if not isinstance(context, str):
            raise ValueError("context must be a string")
        label = args.get("label") or ""
        if not isinstance(label, str):
            raise ValueError("label must be a string")
        mode = args.get("mode")
        if mode is not None and mode not in {"plan", "build"}:
            raise ValueError("mode must be 'plan' or 'build'")
        tools = args.get("tools")
        if tools is not None:
            if not isinstance(tools, list):
                raise ValueError("tools must be an array of tool names")
            if not all(isinstance(t, str) for t in tools):
                raise ValueError("tools entries must be strings")
        skill = args.get("skill")
        if skill is not None and not isinstance(skill, str):
            raise ValueError("skill must be a string")
        model = args.get("model")
        if model is not None:
            if not isinstance(model, str):
                raise ValueError("model must be a string")
            model = model.strip()
            if not model:
                model = None
        return runner.run(task=task, context=context, label=label.strip(), mode=mode, tools=tools, skill=skill, model=model)

    def _ask_user(self, args: dict[str, Any]) -> str:
        if self.cancel_token is not None and getattr(self.cancel_token, "is_cancelled", False):
            raise AgentCancelled("Run cancelled")
        question = str(args.get("question", "")).strip()
        if not question:
            return "Error: question must be a non-empty string"
        choices = self._normalize_ask_choices(args.get("choices"))
        if self.ask_user is None:
            return "Error: ask_user is not available in this UI"
        answer = self.ask_user(question, choices)
        if self.cancel_token is not None and getattr(self.cancel_token, "is_cancelled", False):
            raise AgentCancelled("Run cancelled")
        if answer is None:
            return "User did not provide an answer."
        answer = answer.strip()
        if not answer:
            return "User provided an empty answer."
        return f"User answer: {answer}"

    @staticmethod
    def _normalize_ask_choices(value: Any) -> list[str] | None:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("choices must be an array")
        if not 1 <= len(value) <= MAX_ASK_CHOICES:
            raise ValueError(f"choices must contain 1-{MAX_ASK_CHOICES} items")
        cleaned: list[str] = []
        for i, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"choices[{i}] must be a string")
            text = item.strip()
            if not text:
                raise ValueError(f"choices[{i}] must be a non-empty string")
            if text not in cleaned:
                cleaned.append(text)
        return cleaned

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def keep_only(self, names: list[str]) -> None:
        """Restrict the registry to ``names``, dropping every other tool.

        Callers validate the names first (e.g. the sub-agent runner checks
        them against ``specs()``); unknown names are simply ignored here.
        """
        keep = set(names)
        for name in list(self._tools):
            if name not in keep:
                self._tools.pop(name, None)

    def specs(self) -> list[dict[str, Any]]:
        specs = []
        for t in self._tools.values():
            if self.mode not in t.modes:
                continue
            if t.name == "ask_user" and self.ask_user is None:
                continue
            specs.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            })
        return specs

    def dispatch(self, name: str, arguments: str | dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if not tool:
            return f"Error: unknown tool '{name}'"
        if self.mode not in tool.modes:
            target = "BUILD" if self.mode == "plan" else "PLAN"
            return f"Error: tool '{name}' is not available in {self.mode.upper()} mode; switch to {target} mode to use it"
        try:
            if isinstance(arguments, str):
                args = json.loads(arguments) if arguments.strip() else {}
            elif isinstance(arguments, dict):
                args = arguments
            else:
                return "Error: tool arguments must be an object or JSON string"
            if not isinstance(args, dict):
                return "Error: tool arguments must decode to an object"
            args = self._coerce_args(name, args)
            return str(tool.handler(args))
        except AgentCancelled:
            raise
        except json.JSONDecodeError as e:
            return f"Error: invalid JSON arguments for {name}: {e}"
        except (TypeError, ValueError) as e:
            return f"Error: invalid arguments for {name}: {e}"
        except Exception as e:
            return f"Error: {name} failed: {e}"

    def _image_read(self, args: dict[str, Any]) -> str:
        from .. import images

        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("image_read requires a 'path' argument")
        info = read_image(self.cwd, path.strip())
        # Record the absolute path for the agent to attach at request time.
        target = (self.cwd / info["path"]).resolve()
        if target not in self.pending_images:
            self.pending_images.append(target)
        dims = info["dimensions"]
        dim_str = f", {dims[0]}x{dims[1]}" if dims else ""
        return (
            f"Image attached: {info['path']} ({info['mime']}, "
            f"{images.human_size(info['size'])}{dim_str}). "
            "The image is attached to this request as an image part and is in your context now — you can see it."
        )

    @staticmethod
    def _coerce_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
        out = dict(args)
        def _bool(key: str) -> None:
            if key in out and not isinstance(out[key], bool):
                raise ValueError(f"{key} must be a boolean")
        def _int(key: str, *, minimum: int | None = None, maximum: int | None = None) -> None:
            if key not in out:
                return
            v = out[key]
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{key} must be an integer")
            if minimum is not None and v < minimum:
                raise ValueError(f"{key} must be >= {minimum}")
            if maximum is not None and v > maximum:
                raise ValueError(f"{key} must be <= {maximum}")
        if name == "file_read":
            _int("offset", minimum=1)
            _int("limit", minimum=1, maximum=5000)
        elif name == "file_read_batch":
            files = out.get("files")
            if not isinstance(files, list):
                raise ValueError("files must be an array")
            if not files:
                raise ValueError("files must contain at least one item")
            if len(files) > MAX_READ_FILES:
                raise ValueError(f"files must contain at most {MAX_READ_FILES} items")
            for i, spec in enumerate(files):
                prefix = f"files[{i}]"
                if not isinstance(spec, dict):
                    raise ValueError(f"{prefix} must be an object")
                if "path" in spec and not isinstance(spec["path"], str):
                    raise ValueError(f"{prefix}.path must be a string")
                for key in ("offset", "limit"):
                    if key in spec:
                        value = spec[key]
                        if isinstance(value, bool) or not isinstance(value, int):
                            raise ValueError(f"{prefix}.{key} must be an integer")
                        if value < 1:
                            raise ValueError(f"{prefix}.{key} must be >= 1")
            _int("max_chars", minimum=1000, maximum=MAX_READ_BYTES)
        elif name == "file_info":
            paths = out.get("paths")
            if not isinstance(paths, list):
                raise ValueError("paths must be an array")
            if not paths:
                raise ValueError("paths must contain at least one item")
            if len(paths) > MAX_FILE_INFO_PATHS:
                raise ValueError(f"paths must contain at most {MAX_FILE_INFO_PATHS} items")
            for i, path in enumerate(paths):
                if not isinstance(path, str):
                    raise ValueError(f"paths[{i}] must be a string")
            _bool("line_count")
        elif name in {"glob", "list_dir"}:
            _int("limit", minimum=1, maximum=1000)
            if name == "glob" and "type" in out:
                if out["type"] not in {"file", "dir", "any"}:
                    raise ValueError("type must be 'file', 'dir', or 'any'")
        elif name == "grep":
            _bool("literal")
            _bool("ignore_case")
            _int("limit", minimum=1, maximum=1000)
            _int("context", minimum=0, maximum=10)
            if "output" in out and out["output"] not in {"content", "files"}:
                raise ValueError("output must be 'content' or 'files'")
            if "exclude" in out:
                exclude = out["exclude"]
                if not isinstance(exclude, list):
                    raise ValueError("exclude must be an array")
                if len(exclude) > 10:
                    raise ValueError("exclude must contain at most 10 items")
                for i, pattern in enumerate(exclude):
                    if not isinstance(pattern, str):
                        raise ValueError(f"exclude[{i}] must be a string")
        elif name == "web_search_exa":
            for key in ("query", "objective"):
                if key in out and not isinstance(out[key], str):
                    raise ValueError(f"{key} must be a string")
            _int("numResults", minimum=1, maximum=10)
        elif name == "web_fetch_exa":
            urls = out.get("urls")
            if not isinstance(urls, list):
                raise ValueError("urls must be an array")
            if not urls:
                raise ValueError("urls must contain at least one URL")
            if len(urls) > MAX_URLS:
                raise ValueError(f"urls must contain at most {MAX_URLS} items")
            for i, url in enumerate(urls):
                if not isinstance(url, str):
                    raise ValueError(f"urls[{i}] must be a string")
            _int("maxCharacters", minimum=1, maximum=MAX_FETCH_CHARS)
        elif name in {"file_write", "plan_write"}:
            _bool("append")
            _bool("overwrite")
        elif name in {"file_edit", "plan_edit"}:
            _bool("replace_all")
        elif name == "run_shell":
            _int("timeout", minimum=1, maximum=300)
        elif name in {"run_tests", "lint"}:
            _int("timeout", minimum=1, maximum=300)
            keys = ("target", "keyword") if name == "run_tests" else ("path", "tool")
            for key in keys:
                if key in out and not isinstance(out[key], str):
                    raise ValueError(f"{key} must be a string")
        elif name == "git_diff":
            if "path" in out and not isinstance(out["path"], str):
                raise ValueError("path must be a string")
            _bool("staged")
            _bool("stat")
        elif name == "git_log":
            if "path" in out and not isinstance(out["path"], str):
                raise ValueError("path must be a string")
            _int("limit", minimum=1, maximum=100)
            _bool("stat")
        elif name == "git_show":
            for key in ("rev", "path"):
                if key in out and not isinstance(out[key], str):
                    raise ValueError(f"{key} must be a string")
            _bool("stat")
        elif name in {"file_move", "file_copy"}:
            for key in ("source", "destination"):
                if not isinstance(out.get(key), str) or not out[key].strip():
                    raise ValueError(f"{key} must be a non-empty string")
            _bool("overwrite")
        elif name == "file_delete":
            if not isinstance(out.get("path"), str) or not out["path"].strip():
                raise ValueError("path must be a non-empty string")
        elif name == "apply_patch":
            edits = out.get("edits")
            if not isinstance(edits, list):
                raise ValueError("edits must be an array")
            if len(edits) > MAX_EDITS:
                raise ValueError(f"edits must contain at most {MAX_EDITS} items")
            for i, edit in enumerate(edits):
                prefix = f"edits[{i}]"
                if not isinstance(edit, dict):
                    raise ValueError(f"{prefix} must be an object")
                for key in ("path", "old_string", "new_string"):
                    if key in edit and not isinstance(edit[key], str):
                        raise ValueError(f"{prefix}.{key} must be a string")
                if "replace_all" in edit and not isinstance(edit["replace_all"], bool):
                    raise ValueError(f"{prefix}.replace_all must be a boolean")
        elif name == "ask_user":
            if "question" in out and not isinstance(out["question"], str):
                raise ValueError("question must be a string")
        return out


def _format_grep(matches: list[Any]) -> str:
    if not matches:
        return "(no matches)"
    if matches and all(isinstance(m, str) for m in matches):
        return "\n".join(matches)
    lines: list[str] = []
    last_path: str | None = None
    last_line: int | None = None
    for m in matches:
        path = str(m["path"])
        line = int(m["line"])
        text = str(m["text"])
        is_match = bool(m.get("is_match", True))
        if last_path is not None and last_line is not None:
            if path == last_path and line > last_line + 1:
                lines.append("--")
            elif path != last_path and lines and lines[-1] != "--":
                lines.append("--")
        if is_match:
            lines.append(f"{path}:{line}: {text}")
        else:
            lines.append(f"{path}-{line}- {text}")
        last_path = path
        last_line = line
    return "\n".join(lines)
