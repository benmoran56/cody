from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

from .files import resolve_workspace_path
from .shell import MAX_TIMEOUT, run_argv

# Auto-detection preference order for the ``lint`` tool.
LINTER_PREFS = ("ruff", "flake8", "pylint", "pyflakes")


def detect_linter(finder: Callable[[str], Any] | None = None) -> str | None:
    """Return the first installed linter in preference order, else None."""
    finder = finder or importlib.util.find_spec
    for tool in LINTER_PREFS:
        try:
            if finder(tool) is not None:
                return tool
        except (ImportError, ValueError):
            # A broken/partial install can make find_spec raise for one
            # candidate; keep looking instead of failing the whole probe.
            continue
    return None


def _linter_argv(tool: str, path: str) -> list[str]:
    if tool == "ruff":
        return [sys.executable, "-m", "ruff", "check", path]
    if tool in {"flake8", "pyflakes"}:
        return [sys.executable, "-m", tool, path]
    if tool == "pylint":
        return [sys.executable, "-m", "pylint", path]
    raise ValueError(f"unsupported linter: {tool}")


def _relabel(out: str, label: str) -> str:
    """Rewrite run_argv's status markers: ``[ok]`` -> ``[<label> · ok]`` etc.

    Covers the status-line forms (``[ok]``, ``[exit N]``, ``[capped at …]``)
    and both cancellation forms (bare ``[cancelled]`` or the marker appended
    after partial output). Timeout error texts pass through unchanged.
    """
    first, sep, rest = out.partition("\n")
    if first.startswith("[ok]"):
        first = f"[{label} · ok]" + first[len("[ok]"):]
    elif first.startswith("[exit ") and first.endswith("]"):
        first = f"[{label} · {first[1:-1]}]"
    elif first.startswith("[capped at "):
        first = f"[{label} · " + first[1:]
    elif first == "[cancelled]":
        first = f"[{label} · cancelled]"
    elif sep:
        # Cancellation with partial output: the marker is the last line.
        marker = "[cancelled]"
        if rest == marker:
            rest = f"[{label} · {marker[1:-1]}]"
        elif rest.endswith("\n" + marker):
            rest = rest[: -len("\n" + marker)] + f"\n[{label} · cancelled]"
    return first + sep + rest


def run_tests(
    cwd: Path,
    target: str = "",
    keyword: str = "",
    timeout: int = MAX_TIMEOUT,
    cancel_token: Any = None,
) -> str:
    """Run pytest in ``cwd`` without a shell.

    ``target`` is a workspace-relative path (file or directory); ``keyword``
    becomes pytest's ``-k`` filter. Tests run under the interpreter Cody
    itself uses (``sys.executable``); workspaces that need a different
    environment should use ``run_shell``.
    """
    if importlib.util.find_spec("pytest") is None:
        return "Error: pytest is not installed — install it, or run tests via run_shell"
    argv = [sys.executable, "-m", "pytest"]
    tgt = str(target or "").strip()
    if tgt:
        argv.append(str(resolve_workspace_path(cwd, tgt)))
    kw = str(keyword or "").strip()
    if kw:
        argv += ["-k", kw]
    out = run_argv(cwd, argv, timeout=timeout, cancel_token=cancel_token)
    return _relabel(out, "pytest")


def lint(
    cwd: Path,
    path: str = ".",
    tool: str | None = None,
    timeout: int = MAX_TIMEOUT,
    cancel_token: Any = None,
    finder: Callable[[str], Any] | None = None,
) -> str:
    """Run the workspace linter without a shell.

    Auto-detection prefers ruff > flake8 > pylint > pyflakes; ``tool``
    forces one. ``path`` is workspace-scoped.
    """
    finder = finder or importlib.util.find_spec
    chosen = str(tool or "").strip().lower()
    if chosen and chosen not in LINTER_PREFS:
        return f"Error: unsupported lint tool {tool!r}; choose one of: {', '.join(LINTER_PREFS)}"
    if not chosen:
        chosen = detect_linter(finder) or ""
    if not chosen:
        return (
            "Error: no linter available — install ruff, flake8, pylint, or pyflakes"
        )
    if finder(chosen) is None:
        return f"Error: lint tool {chosen!r} is not installed"
    p = str(path or ".").strip() or "."
    resolved = resolve_workspace_path(cwd, p)
    argv = _linter_argv(chosen, str(resolved))
    label = f"{chosen} check" if chosen == "ruff" else chosen
    out = run_argv(cwd, argv, timeout=timeout, cancel_token=cancel_token)
    return _relabel(out, label)
