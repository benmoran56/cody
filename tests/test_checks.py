import sys
from pathlib import Path

import pytest

from cody.tools import ToolRegistry
from cody.tools import checks
from cody.tools.checks import LINTER_PREFS, detect_linter, lint, run_tests
from cody.tools.files import resolve_workspace_path


def _write(tmp_path: Path, body: str, name: str = "test_sample.py") -> Path:
    p = tmp_path / name
    p.write_text(body)
    return p


# --- run_tests ---------------------------------------------------------------------


def test_run_tests_passing(tmp_path: Path):
    _write(tmp_path, "def test_ok():\n    assert True\n")
    out = run_tests(tmp_path, target="test_sample.py", timeout=120)
    assert out.startswith("[pytest · ok]")
    assert "1 passed" in out


def test_run_tests_failing_reports_exit_status(tmp_path: Path):
    _write(tmp_path, "def test_fail():\n    assert False\n")
    out = run_tests(tmp_path, target="test_sample.py", timeout=120)
    assert out.startswith("[pytest · exit 1]")


def test_run_tests_keyword_filter(tmp_path: Path):
    _write(
        tmp_path,
        "def test_alpha():\n    assert True\n\n\ndef test_beta():\n    assert False\n",
    )
    out = run_tests(tmp_path, target="test_sample.py", keyword="alpha", timeout=120)
    assert out.startswith("[pytest · ok]")
    assert "1 passed" in out


def test_run_tests_argv_is_shell_free(tmp_path: Path, monkeypatch):
    captured: dict = {}

    def fake_run_argv(cwd, argv, timeout=None, cancel_token=None):
        captured["argv"] = argv
        return "[ok]\n"

    monkeypatch.setattr(checks, "run_argv", fake_run_argv)
    monkeypatch.setattr(checks.importlib.util, "find_spec", lambda name: object())
    out = run_tests(tmp_path, target="tests", keyword="fast")
    argv = captured["argv"]
    assert argv[0] == sys.executable
    assert argv[1:3] == ["-m", "pytest"]
    assert str(resolve_workspace_path(tmp_path, "tests")) in argv
    assert "-k" in argv and "fast" in argv
    assert out == "[pytest · ok]\n"


def test_run_tests_pytest_missing_message(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(checks.importlib.util, "find_spec", lambda name: None)
    out = run_tests(tmp_path)
    assert out.startswith("Error: pytest is not installed")


def test_run_tests_rejects_path_escape(tmp_path: Path):
    with pytest.raises(ValueError, match="escapes workspace"):
        run_tests(tmp_path, target="/etc")


# --- lint --------------------------------------------------------------------------


def test_detect_linter_prefers_first_installed():
    seen = []

    def finder(name):
        seen.append(name)
        return object() if name == "flake8" else None

    assert detect_linter(finder) == "flake8"
    # Stops at the first hit: ruff probed, then flake8.
    assert seen == ["ruff", "flake8"]


def test_detect_linter_none_available():
    assert detect_linter(lambda name: None) is None


def test_detect_linter_swallows_finder_errors():
    def finder(name):
        if name == "ruff":
            raise ImportError("broken install")
        return object() if name == "pylint" else None

    assert detect_linter(finder) == "pylint"


def test_lint_no_linter_available(tmp_path: Path):
    out = lint(tmp_path, finder=lambda name: None)
    assert out.startswith("Error: no linter available")


def test_lint_unsupported_forced_tool(tmp_path: Path):
    out = lint(tmp_path, tool="ultra")
    assert "unsupported" in out
    for name in LINTER_PREFS:
        assert name in out


def test_lint_forced_tool_not_installed(tmp_path: Path):
    out = lint(tmp_path, tool="flake8", finder=lambda name: None)
    assert "not installed" in out


def test_lint_builds_argv_and_relables(tmp_path: Path, monkeypatch):
    captured: dict = {}

    def fake_run_argv(cwd, argv, timeout=None, cancel_token=None):
        captured["argv"] = argv
        return "[exit 1]\nsome findings\n"

    monkeypatch.setattr(checks, "run_argv", fake_run_argv)
    out = lint(tmp_path, path="src", tool="ruff", finder=lambda name: object())
    argv = captured["argv"]
    assert argv[1:4] == ["-m", "ruff", "check"]
    assert argv[-1] == str(resolve_workspace_path(tmp_path, "src"))
    assert out == "[ruff check · exit 1]\nsome findings\n"


def test_lint_path_escape_raises(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(checks.importlib.util, "find_spec", lambda name: object())
    with pytest.raises(ValueError, match="escapes workspace"):
        lint(tmp_path, path="/etc")


def test_relabel_variants():
    assert checks._relabel("[ok]\nstuff", "pytest") == "[pytest · ok]\nstuff"
    assert checks._relabel("[ok] (no output)", "lint") == "[lint · ok] (no output)"
    assert checks._relabel("[exit 2]\nbad", "pytest") == "[pytest · exit 2]\nbad"
    assert checks._relabel("[cancelled]", "pytest") == "[pytest · cancelled]"
    assert (
        checks._relabel("[capped at 20000 chars]\nlots", "pytest")
        == "[pytest · capped at 20000 chars]\nlots"
    )
    # Cancellation with partial output: marker is the last line.
    assert checks._relabel("partial\n[cancelled]", "pytest") == "partial\n[pytest · cancelled]"
    assert checks._relabel("a\nb\n[cancelled]", "pytest") == "a\nb\n[pytest · cancelled]"
    untouched = "Error: command timed out after 5s"
    assert checks._relabel(untouched, "pytest") == untouched
    # Plain output without any marker passes through untouched.
    assert checks._relabel("normal\noutput", "pytest") == "normal\noutput"


# --- registry wiring ---------------------------------------------------------------


def test_checks_tools_are_build_mode_only(tmp_path: Path):
    plan_reg = ToolRegistry(tmp_path, mode="plan")
    build_reg = ToolRegistry(tmp_path, mode="build")
    plan_names = {s["function"]["name"] for s in plan_reg.specs()}
    build_names = {s["function"]["name"] for s in build_reg.specs()}
    assert "run_tests" not in plan_names
    assert "lint" not in plan_names
    assert "run_tests" in build_names
    assert "lint" in build_names
    out = plan_reg.dispatch("run_tests", {})
    assert out.startswith("Error: tool 'run_tests' is not available in PLAN mode")


def test_run_tests_dispatch_reports_escape(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build")
    out = reg.dispatch("run_tests", {"target": "/etc"})
    assert out.startswith("Error: invalid arguments for run_tests")
    assert "escapes workspace" in out


def test_checks_dispatch_coerces_args(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build")
    assert "timeout must be an integer" in reg.dispatch("run_tests", {"timeout": "x"})
    assert "path must be a string" in reg.dispatch("lint", {"path": 5})
    assert "keyword must be a string" in reg.dispatch("run_tests", {"keyword": 5})
