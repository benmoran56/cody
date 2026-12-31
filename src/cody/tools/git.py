from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from .files import resolve_workspace_path


MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT = 30
MAX_LOG_LIMIT = 100


def _workspace_rel(cwd: Path, path: str) -> str:
    resolved = resolve_workspace_path(cwd, path)
    return os.path.relpath(str(resolved), str(cwd.resolve()))


def git_status(cwd: Path, cancel_token: Any = None) -> str:
    """Return compact working-tree status for the workspace."""
    # ``-- .`` keeps a workspace nested inside a larger repository from
    # reporting changes outside the directory the user opened.
    return _run_git(cwd, ["status", "--short", "--branch", "--", "."], "status", cancel_token)


def git_diff(
    cwd: Path,
    path: str = "",
    staged: bool = False,
    stat: bool = False,
    cancel_token: Any = None,
) -> str:
    """Return a unified diff, optionally limited to a workspace path."""
    args = ["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--relative"]
    label = "diff"
    if staged:
        args.append("--cached")
        label = "diff --cached"
    if stat:
        args.append("--stat")
        label += " --stat"
    args.append("--")
    if path and path.strip():
        args.append(_workspace_rel(cwd, path))
    else:
        args.append(".")
    return _run_git(cwd, args, label, cancel_token)


def git_log(
    cwd: Path,
    path: str = "",
    limit: int = 20,
    stat: bool = False,
    cancel_token: Any = None,
) -> str:
    """Return recent commits, optionally limited to a workspace path."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LOG_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_LOG_LIMIT}")
    args = [
        "log",
        "--no-color",
        "--date=short",
        "--pretty=format:%h%x09%ad%x09%an%x09%s",
        f"-n{limit}",
    ]
    if stat:
        args.append("--stat")
    args.append("--")
    args.append(_workspace_rel(cwd, path) if path and path.strip() else ".")
    return _run_git(cwd, args, "log" + (" --stat" if stat else ""), cancel_token)


def git_show(
    cwd: Path,
    rev: str = "HEAD",
    path: str = "",
    stat: bool = False,
    cancel_token: Any = None,
) -> str:
    """Show one commit (or revision range), optionally limited to a workspace path."""
    rev = str(rev).strip() if rev is not None else "HEAD"
    if not rev:
        raise ValueError("rev must be a non-empty string")
    if len(rev) > 200:
        raise ValueError("rev is too long")
    if rev.startswith("-") or not re.fullmatch(r"[A-Za-z0-9._/~^@{}+:-]+", rev):
        raise ValueError(f"Invalid revision: {rev}")
    args = ["show", "--no-ext-diff", "--no-textconv", "--no-color"]
    if stat:
        args.append("--stat")
    args.append(rev)
    args.append("--")
    args.append(_workspace_rel(cwd, path) if path and path.strip() else ".")
    return _run_git(cwd, args, "show" + (" --stat" if stat else ""), cancel_token)


# Environment variables that redirect git at another repository. A caller's
# shell should not be able to make these tools inspect or modify a different
# repository than the workspace.
_GIT_REPO_ENV = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
)


def _run_git(cwd: Path, args: list[str], label: str, cancel_token: Any) -> str:
    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
        return "[cancelled]"

    env = os.environ.copy()
    for key in _GIT_REPO_ENV:
        env.pop(key, None)
    env["GIT_PAGER"] = "cat"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    # Treat user-supplied paths (e.g. ``[abc].txt``) as literal filenames.
    env["GIT_LITERAL_PATHSPECS"] = "1"

    try:
        proc = subprocess.Popen(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except FileNotFoundError:
        return "Error: git is not installed or not available on PATH"
    except Exception as e:
        return f"Error: failed to start git: {e}"

    parts: list[str] = []
    out_len = 0
    capped = False
    failure: str | None = None
    start = time.monotonic()

    try:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)
        while True:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                _kill_git(proc)
                failure = "cancelled"
                break
            if time.monotonic() - start > DEFAULT_TIMEOUT:
                _kill_git(proc)
                failure = "timeout"
                break
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                chunk = b""
            except Exception:
                chunk = b""
            if chunk:
                text = chunk.decode("utf-8", errors="replace")
                remaining = MAX_OUTPUT_CHARS - out_len
                if remaining > 0:
                    parts.append(text[:remaining])
                    out_len += min(len(text), remaining)
                if out_len >= MAX_OUTPUT_CHARS:
                    capped = True
                    _kill_git(proc)
                    failure = "capped"
                    break
            if proc.poll() is not None and not chunk:
                break
            if not chunk:
                time.sleep(0.02)
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass

    body = "".join(parts).strip()
    truncated = f"\n... truncated ({MAX_OUTPUT_CHARS} chars cap)" if capped else ""

    if failure == "cancelled":
        return (body + "\n[cancelled]" + truncated).strip()
    if failure == "timeout":
        msg = f"Error: git {label} timed out after {DEFAULT_TIMEOUT}s"
        return (msg + "\n" + body + truncated).strip() if body else msg + truncated

    rc = proc.poll()
    if rc is None:
        rc = -1
    if rc != 0 and not capped:
        if label.startswith("log") and "does not have any commits yet" in body:
            return f"[git {label}]\n(no commits)"
        msg = f"Error: git {label} failed (exit {rc})"
        return (msg + "\n" + body + truncated).strip() if body else msg + truncated

    if label == "status":
        lines = body.splitlines() if body else []
        branch_rows = [line for line in lines if line.startswith("## ")]
        branch = branch_rows[0][3:].strip() if branch_rows else ""
        changes = [line for line in lines if not line.startswith("## ")]
        rows = [f"[branch {branch}]" if branch else "[git status]"]
        rows.extend(changes if changes else ["(clean)"])
    else:
        if label.startswith("log"):
            empty = "(no commits)"
        elif label.startswith("diff"):
            empty = "(no changes)"
        else:
            empty = "(no output)"
        rows = [f"[git {label}]", body or empty]

    result = "\n".join(rows)
    return result + truncated if capped else result


def _kill_git(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass
