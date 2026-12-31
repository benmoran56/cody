import shutil
import subprocess
from pathlib import Path

import pytest

from cody.runtime.cancel import CancelToken
from cody.tools import ToolRegistry
from cody.tools.git import git_diff, git_log, git_show, git_status


pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required for git tool tests")


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_git_status_reports_branch_and_changes(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    (repo / "b.txt").write_text("new\n", encoding="utf-8")

    out = git_status(repo)

    assert "[branch" in out
    assert " M a.txt" in out
    assert "?? b.txt" in out


def test_git_status_clean_tree(tmp_path: Path):
    repo = _repo(tmp_path)

    out = git_status(repo)

    assert "[branch" in out
    assert "(clean)" in out


def test_git_diff_unstaged_and_staged(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")

    unstaged = git_diff(repo)
    assert "[git diff]" in unstaged
    assert "-one" in unstaged
    assert "+changed" in unstaged

    _git(repo, "add", "a.txt")
    staged = git_diff(repo, staged=True)
    assert "[git diff --cached]" in staged
    assert "+changed" in staged
    assert "(no changes)" in git_diff(repo)


def test_git_diff_path_is_workspace_scoped(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")

    out = git_diff(repo, path="a.txt")
    assert "a.txt" in out
    assert "+changed" in out

    with pytest.raises(ValueError, match="escapes workspace"):
        git_diff(repo, path="../outside.txt")


def test_git_tools_report_not_a_repository(tmp_path: Path):
    assert "Error: git status failed" in git_status(tmp_path)
    assert "Error: git diff failed" in git_diff(tmp_path)


def test_git_tools_honor_cancellation(tmp_path: Path):
    repo = _repo(tmp_path)
    token = CancelToken()
    token.cancel()

    assert git_status(repo, cancel_token=token) == "[cancelled]"
    assert git_diff(repo, cancel_token=token) == "[cancelled]"

    reg = ToolRegistry(repo)
    reg.cancel_token = token
    assert reg.dispatch("git_status", {}) == "[cancelled]"
    assert reg.dispatch("git_diff", {}) == "[cancelled]"


def test_git_diff_rejects_invalid_arguments(tmp_path: Path):
    repo = _repo(tmp_path)
    reg = ToolRegistry(repo)

    path_err = reg.dispatch("git_diff", {"path": 42})
    staged_err = reg.dispatch("git_diff", {"staged": "true"})

    assert "path must be a string" in path_err
    assert "staged must be a boolean" in staged_err


def test_git_tools_scope_nested_workspace(tmp_path: Path):
    repo = _repo(tmp_path)
    ws = repo / "ws"
    ws.mkdir()
    (ws / "inside.txt").write_text("inside\n", encoding="utf-8")
    _git(repo, "add", "ws/inside.txt")
    _git(repo, "commit", "-qm", "workspace")

    (ws / "inside.txt").write_text("inside changed\n", encoding="utf-8")
    (ws / "new.txt").write_text("new\n", encoding="utf-8")
    (repo / "a.txt").write_text("root changed\n", encoding="utf-8")

    status = git_status(ws)

    assert "inside.txt" in status
    assert "new.txt" in status
    assert "a.txt" not in status

    diff = git_diff(ws)

    assert "+inside changed" in diff
    assert "root changed" not in diff


def test_git_diff_treats_pathspec_literally(tmp_path: Path):
    repo = _repo(tmp_path)
    weird = repo / "[abc].txt"
    weird.write_text("base\n", encoding="utf-8")
    _git(repo, "add", "[abc].txt")
    _git(repo, "commit", "-qm", "weird")
    weird.write_text("changed weird\n", encoding="utf-8")
    (repo / "a.txt").write_text("changed root\n", encoding="utf-8")

    out = git_diff(repo, path="[abc].txt")

    assert "a/[abc].txt" in out
    assert "+changed weird" in out
    assert "a/a.txt" not in out
    assert "changed root" not in out


def test_git_tools_ignore_repo_redirect_environment(tmp_path: Path, monkeypatch):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing.git"))

    out = git_status(repo)

    assert " M a.txt" in out


def test_git_log_lists_recent_commits_and_limits(tmp_path: Path):
    repo = _repo(tmp_path)
    for i in range(3):
        (repo / "a.txt").write_text(f"v{i}\n", encoding="utf-8")
        _git(repo, "add", "a.txt")
        _git(repo, "commit", "-qm", f"commit {i}")

    out = git_log(repo, limit=2)

    assert "[git log]" in out
    assert "commit 2" in out
    assert "commit 1" in out
    assert "commit 0" not in out
    assert "init" not in out

    assert "[git log --stat]" in git_log(repo, limit=1, stat=True)


def test_git_log_path_scoping_and_empty_history(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "other.txt").write_text("other\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-qm", "other")

    assert "other" in git_log(repo, path="other.txt")
    assert "other" not in git_log(repo, path="a.txt")

    empty = tmp_path / "empty"
    empty.mkdir()
    _git(empty, "init", "-q")
    assert "(no commits)" in git_log(empty)


def test_git_show_displays_revision_and_path(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-qm", "second")

    out = git_show(repo)
    assert "[git show]" in out
    assert "second" in out
    assert "+two" in out

    scoped = git_show(repo, path="a.txt")
    assert "a/a.txt" in scoped

    assert "[git show --stat]" in git_show(repo, rev="HEAD~1", stat=True)


def test_git_show_rejects_invalid_revisions(tmp_path: Path):
    repo = _repo(tmp_path)
    reg = ToolRegistry(repo)

    for rev in ("--help", "HEAD;rm", "HEAD\nnext"):
        msg = reg.dispatch("git_show", {"rev": rev})
        assert "Invalid revision" in msg


def test_git_log_rejects_invalid_arguments(tmp_path: Path):
    repo = _repo(tmp_path)
    reg = ToolRegistry(repo)

    assert "limit must be an integer" in reg.dispatch("git_log", {"limit": "5"})
    assert "limit must be >=" in reg.dispatch("git_log", {"limit": 0})
    assert "limit must be <=" in reg.dispatch("git_log", {"limit": 101})
    assert "stat must be a boolean" in reg.dispatch("git_log", {"stat": "yes"})


def test_git_diff_stat_summary(tmp_path: Path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")

    out = git_diff(repo, stat=True)

    assert "[git diff --stat]" in out
    assert "a.txt" in out
    assert "+" in out
