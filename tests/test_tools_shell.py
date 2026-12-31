from pathlib import Path

from cody.runtime.cancel import CancelToken
from cody.tools.shell import MAX_OUTPUT_CHARS, run_shell


def test_shell_stdin_is_closed(tmp_path: Path):
    # A command that reads stdin must see EOF instead of blocking on the TUI.
    out = run_shell(tmp_path, "cat", timeout=5)

    assert out.startswith("[ok]")
    assert "(no output)" in out


def test_shell_output_cap_is_not_reported_as_exit_signal(tmp_path: Path):
    (tmp_path / "big.txt").write_text("x" * (MAX_OUTPUT_CHARS * 2), encoding="utf-8")

    out = run_shell(tmp_path, "cat big.txt", timeout=10)

    assert out.startswith(f"[capped at {MAX_OUTPUT_CHARS} chars]")
    assert "exit -9" not in out
    assert "truncated" in out


def test_shell_reports_exit_status_and_cancellation(tmp_path: Path):
    assert run_shell(tmp_path, "exit 3", timeout=5).startswith("[exit 3]")

    token = CancelToken()
    token.cancel()
    assert run_shell(tmp_path, "printf hi", timeout=5, cancel_token=token) == "[cancelled]"


def test_shell_timeout_still_reports_error(tmp_path: Path):
    out = run_shell(tmp_path, "sleep 5", timeout=1)

    assert out.startswith("Error: command timed out after 1s")


def test_shell_preserves_multibyte_utf8_across_read_boundaries(tmp_path: Path):
    import shlex
    import sys

    # Emit 4095 ASCII bytes followed by a 3-byte euro sign so the character
    # straddles the 4096-byte os.read() boundary.
    script = "import sys; sys.stdout.buffer.write(b'a' * 4095 + '\\u20ac'.encode('utf-8'))"
    (tmp_path / "emit.py").write_text(script, encoding="utf-8")
    command = f"{shlex.quote(sys.executable)} emit.py"

    out = run_shell(tmp_path, command, timeout=10)

    assert out.startswith("[ok]")
    assert "€" in out
    assert "\ufffd" not in out
