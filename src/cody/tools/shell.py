from __future__ import annotations

import codecs
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 300

def run_shell(
    cwd: Path,
    command: str,
    timeout: int = DEFAULT_TIMEOUT,
    cancel_token: Any = None,
) -> str:
    """Run a shell command string in ``cwd``."""
    if not command or not command.strip():
        raise ValueError("command must not be empty")
    return _run_process(cwd, command, timeout=timeout, cancel_token=cancel_token, shell=True)


def run_argv(
    cwd: Path,
    argv: list[str],
    timeout: int = DEFAULT_TIMEOUT,
    cancel_token: Any = None,
) -> str:
    """Run ``argv`` directly in ``cwd`` without a shell.

    Argument elements are never reinterpreted by a shell, so caller-supplied
    text cannot inject commands or rely on quoting.
    """
    argv = [str(a) for a in argv]
    if not argv:
        raise ValueError("argv must not be empty")
    return _run_process(cwd, argv, timeout=timeout, cancel_token=cancel_token, shell=False)


def _run_process(
    cwd: Path,
    target: "str | list[str]",
    timeout: int,
    cancel_token: Any,
    shell: bool,
) -> str:
    if timeout < 1:
        raise ValueError("timeout must be >= 1")
    timeout = min(int(timeout), MAX_TIMEOUT)

    try:
        proc = subprocess.Popen(
            target,
            cwd=str(cwd),
            shell=shell,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception as e:
        return f"Error: failed to start command: {e}"

    out_parts: list[str] = []
    out_len = 0
    cap_hit = False
    # Decode across chunk boundaries: a multibyte character can straddle two
    # os.read() results, and decoding each chunk separately would corrupt it.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def combined_output() -> str:
        return "".join(out_parts) + decoder.decode(b"", final=True)

    start = time.monotonic()
    try:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)
        while True:
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                _kill_proc_group(proc)
                return _truncate(combined_output()) + "\n[cancelled]" if out_parts else "[cancelled]"
            if time.monotonic() - start > timeout:
                _kill_proc_group(proc)
                tail = _truncate(combined_output())
                msg = f"Error: command timed out after {timeout}s"
                return f"{msg}\n{tail}".strip() if tail else msg
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                chunk = b""
            except Exception:
                chunk = b""
            if chunk:
                text = decoder.decode(chunk)
                remaining = MAX_OUTPUT_CHARS - out_len
                if remaining > 0:
                    out_parts.append(text[:remaining])
                    out_len += min(len(text), remaining)
                if out_len >= MAX_OUTPUT_CHARS:
                    cap_hit = True
                    _kill_proc_group(proc)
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

    combined = _truncate(combined_output().strip())
    rc = proc.poll()
    if cap_hit:
        # The process was killed for producing too much output; do not report
        # the SIGKILL return code as if the command itself failed.
        status = f"capped at {MAX_OUTPUT_CHARS} chars"
        combined = (combined + f"\n... truncated ({MAX_OUTPUT_CHARS} chars cap)").strip()
    else:
        status = "ok" if rc == 0 else f"exit {rc}"
    if combined:
        return f"[{status}]\n{combined}"
    return f"[{status}] (no output)"


def _kill_proc_group(proc: subprocess.Popen[str]) -> None:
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


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... truncated ({len(text)} chars total)"
