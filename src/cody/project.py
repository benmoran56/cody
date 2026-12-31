from __future__ import annotations

from pathlib import Path


PROJECT_DIR_NAME = ".cody"
PROJECT_FILE = "project.md"
PROGRESS_FILE = "progress.md"

PROJECT_TEMPLATE = """# Project

Add project-specific instructions, conventions, and architecture notes here.
Cody includes this file in its system prompt when present.

## Learned notes

<!-- Agent-maintained durable memory: corrections, environment quirks,
     decisions, gotchas. One short line each; prune stale entries; keep
     the file compact. Never put secrets here. -->
"""

PROGRESS_TEMPLATE = """# Progress

## Goals

## Current Plan

## Decisions

## Done

## Next
"""


def project_dir(cwd: Path) -> Path:
    return cwd / PROJECT_DIR_NAME


def is_initialized(cwd: Path) -> bool:
    return project_dir(cwd).is_dir()


def context_path(cwd: Path) -> Path:
    """Back-compat alias; returns preferred project file path."""
    return project_dir(cwd) / PROJECT_FILE


def project_file_path(cwd: Path) -> Path:
    return project_dir(cwd) / PROJECT_FILE


def progress_path(cwd: Path) -> Path:
    return project_dir(cwd) / PROGRESS_FILE


def initialize(cwd: Path) -> Path:
    pdir = project_dir(cwd)
    pdir.mkdir(parents=True, exist_ok=True)
    _write_if_missing(pdir / PROJECT_FILE, PROJECT_TEMPLATE)
    _write_if_missing(pdir / PROGRESS_FILE, PROGRESS_TEMPLATE)
    return pdir


def _write_if_missing(path: Path, content: str) -> None:
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def load_project_context(cwd: Path) -> str | None:
    parts = []
    agents = cwd / "AGENTS.md"
    if agents.is_file():
        try:
            t = agents.read_text(encoding="utf-8").strip()
            if t:
                parts.append(f"# AGENTS.md\n\n{t}")
        except OSError:
            pass

    path = project_dir(cwd) / PROJECT_FILE
    if path.is_file():
        try:
            t = path.read_text(encoding="utf-8").strip()
            if t:
                parts.append(f"# .cody/{PROJECT_FILE}\n\n{t}")
        except OSError:
            pass

    return "\n\n".join(parts) if parts else None


def prompt_for_init(cwd: Path) -> bool:
    """Legacy console prompt (unused by TUI startup)."""
    print("This is a new cody project. Do you want to initialize a cody project folder?")
    print("  1. No")
    print("  2. Yes")
    try:
        answer = input("Select (blank = No): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer == "2"


def ensure_initialized(cwd: Path, *, init_flag: bool = False) -> bool:
    """Initialize if requested. Returns True if initialized."""
    if is_initialized(cwd):
        return True
    if init_flag:
        initialize(cwd)
        return True
    return False
