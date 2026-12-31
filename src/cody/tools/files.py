from __future__ import annotations

import errno
import fnmatch
import os
import shutil
import stat
import time
import uuid
from pathlib import Path
from typing import Any

from ..runtime.cancel import AgentCancelled


MAX_READ_BYTES = 200_000
MAX_LINES_DEFAULT = 2000
MAX_READ_FILES = 20
MAX_FILE_INFO_PATHS = 50
FILE_INFO_LINE_COUNT_MAX_BYTES = 5_000_000
GREP_CONTEXT_MAX_BYTES = 5_000_000
MAX_TOOL_TEXT_CHARS = 20_000
PROJECT_DIR_NAME = ".cody"
PLAN_DIR_NAME = "plans"
# Plan notes are living documents; replacing one requires read-in-session plus
# an explicit overwrite=true, and every replacement is backed up first.
PLAN_BACKUP_KEEP = 3


def _check_cancel(cancel_token: Any | None) -> None:
    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
        raise AgentCancelled("Run cancelled")


def _workspace_entry_rel(cwd_resolved: Path, path: Path) -> str | None:
    """Return a workspace-relative display path for an entry, following links only for checks.

    Directory listings and searches must show the name the user can actually open
    (``link.txt``), not the resolved target (``real/file.txt``). The resolved
    target is still checked against the workspace so symlinks cannot escape it.
    """
    try:
        target = path.resolve()
    except (OSError, RuntimeError):
        return None
    try:
        target.relative_to(cwd_resolved)
    except ValueError:
        return None
    try:
        return path.relative_to(cwd_resolved).as_posix()
    except ValueError:
        return None


def _atomic_write_bytes(path: Path, data: bytes, mode: int) -> None:
    """Replace a file atomically while preserving its permission bits."""
    tmp = path.with_name(f"{path.name}.tmp.cody-{uuid.uuid4().hex}")
    try:
        tmp.write_bytes(data)
        os.chmod(tmp, mode & 0o7777)
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def resolve_workspace_path(cwd: Path, path: str, allow_outside: bool = False) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = cwd / p
    resolved = p.resolve()
    if allow_outside:
        # Read-only escape hatch (PLAN-mode file_read/file_read_batch): the
        # containment check is skipped, so paths may point outside the
        # workspace. Every other caller keeps the default and stays scoped.
        return resolved
    cwd_resolved = cwd.resolve()
    try:
        resolved.relative_to(cwd_resolved)
    except ValueError as e:
        raise ValueError(f"Path escapes workspace: {path}") from e
    return resolved


def _workspace_entry_path(cwd: Path, path: str) -> tuple[Path, str]:
    """Resolve an entry path without following a final symlink.

    The parent is resolved and checked against the workspace, so a symlinked
    directory component cannot escape. The final component is intentionally left
    unresolved: read-only metadata tools can report escaping links, and mutation
    tools operate on the link itself rather than its target.
    """
    cwd_resolved = cwd.resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = cwd_resolved / candidate
    candidate = Path(os.path.abspath(candidate))
    if candidate == cwd_resolved:
        return cwd_resolved, "."
    parent = candidate.parent.resolve()
    try:
        parent.relative_to(cwd_resolved)
    except ValueError as e:
        raise ValueError(f"Path escapes workspace: {path}") from e
    target = parent / candidate.name
    try:
        rel = target.relative_to(cwd_resolved).as_posix()
    except ValueError as e:
        raise ValueError(f"Path escapes workspace: {path}") from e
    return target, rel


def _cap_text(text: str) -> str:
    if len(text) <= MAX_TOOL_TEXT_CHARS:
        return text
    return text[:MAX_TOOL_TEXT_CHARS] + f"\n... truncated ({len(text)} chars total)"


def ensure_project_write_allowed(cwd: Path, target: Path) -> None:
    cwd_resolved = cwd.resolve()
    project_dir = (cwd_resolved / PROJECT_DIR_NAME).resolve()
    try:
        target.relative_to(project_dir)
    except ValueError:
        return
    if not project_dir.is_dir():
        raise ValueError(".cody/ project folder is not initialized. Run Cody in this workspace to initialize it.")


def _ensure_plan_write_allowed(cwd: Path, target: Path) -> None:
    cwd_resolved = cwd.resolve()
    plan_dir = (cwd_resolved / PROJECT_DIR_NAME / PLAN_DIR_NAME).resolve()
    project_file = (cwd_resolved / PROJECT_DIR_NAME / "project.md").resolve()
    progress_file = (cwd_resolved / PROJECT_DIR_NAME / "progress.md").resolve()
    if target in {project_file, progress_file}:
        return
    try:
        target.relative_to(plan_dir)
    except ValueError as e:
        raise ValueError(
            "PLAN mode can only write .cody/project.md, or .cody/progress.md. Switch to BUILD mode for normal file changes."
        ) from e
    if target.suffix.lower() != ".md":
        raise ValueError("PLAN mode plan files must use the .md extension")


def _is_plan_note(cwd: Path, target: Path) -> bool:
    """True for .cody/project.md, .cody/progress.md, and .cody/plans/*.md."""
    cwd_resolved = cwd.resolve()
    project_file = (cwd_resolved / PROJECT_DIR_NAME / "project.md").resolve()
    progress_file = (cwd_resolved / PROJECT_DIR_NAME / "progress.md").resolve()
    if target in {project_file, progress_file}:
        return True
    plan_dir = (cwd_resolved / PROJECT_DIR_NAME / PLAN_DIR_NAME).resolve()
    try:
        target.relative_to(plan_dir)
    except ValueError:
        return False
    return target.suffix.lower() == ".md"


def _backup_plan_note(cwd: Path, file_path: Path) -> Path | None:
    """Copy a plan note into .cody/backups/, keeping the newest PLAN_BACKUP_KEEP."""
    cody_dir = (cwd.resolve() / PROJECT_DIR_NAME).resolve()
    try:
        rel = file_path.relative_to(cody_dir)
    except ValueError:
        return None
    backup_dir = cody_dir / "backups"
    stem = rel.with_suffix("").as_posix().replace("/", "__")
    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    backup = backup_dir / f"{stem}.{ts}.md"
    counter = 0
    while backup.exists():
        counter += 1
        backup = backup_dir / f"{stem}.{ts}-{counter}.md"
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, backup)
        for stale in sorted(backup_dir.glob(f"{stem}.*.md"))[:-PLAN_BACKUP_KEEP]:
            stale.unlink(missing_ok=True)
    except OSError:
        return None
    return backup


def _guard_note_overwrite(
    cwd: Path, file_path: Path, overwrite: bool, read_paths: set[Path] | None,
) -> None:
    """Gate full replacements of plan notes: read-in-session + overwrite=true.

    A forgotten append=true once wiped a whole progress file. The registry's
    read tracker ensures the current content is in context before a replace,
    the explicit flag makes it deliberate, and every replacement is backed up
    first — so a wrong call stays recoverable.
    """
    if not _is_plan_note(cwd, file_path):
        return
    try:
        file_path.stat()
    except OSError:
        return
    try:
        shown = file_path.relative_to(cwd.resolve()).as_posix()
    except ValueError:
        shown = file_path.name
    if read_paths is None or file_path not in read_paths:
        raise ValueError(
            f"Refusing to replace {shown}: read it with file_read first — "
            "replacing a plan note requires its current content in context. "
            "(Append with append=true if you are only adding to it.)"
        )
    if not overwrite:
        raise ValueError(
            f"Refusing to replace {shown}: pass overwrite=true to replace it "
            "deliberately (a backup is kept under .cody/backups/), or use "
            "append=true to add to it."
        )
    _backup_plan_note(cwd, file_path)


def file_read(
    cwd: Path,
    path: str,
    offset: int = 1,
    limit: int = MAX_LINES_DEFAULT,
    allow_outside: bool = False,
    read_tracker: set[Path] | None = None,
) -> str:
    file_path = resolve_workspace_path(cwd, path, allow_outside=allow_outside)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if file_path.is_dir():
        entries = sorted(file_path.iterdir(), key=lambda p: p.name.lower())
        lines = [f"{'[dir]' if e.is_dir() else '[file]'} {e.name}" for e in entries[:limit]]
        return "\n".join(lines) if lines else "(empty directory)"
    if not file_path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    if offset < 1:
        raise ValueError("offset must be >= 1")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    # Stream the file instead of loading it all: offsets far into large files
    # must work without the first MAX_READ_BYTES hiding everything after it.
    start = offset - 1
    out: list[str] = []
    used = 0
    total_lines = 0
    truncated = False
    with file_path.open("r", encoding="utf-8", errors="replace", newline=None) as f:
        for line_no, raw in enumerate(f, start=1):
            total_lines = line_no
            if line_no <= start:
                continue
            if len(out) >= limit:
                truncated = True
                continue
            line = raw[:-1] if raw.endswith("\n") else raw
            if line.endswith("\r"):
                line = line[:-1]
            rendered = f"{line_no}: {line}"
            encoded = rendered.encode("utf-8", errors="replace")
            remaining = MAX_READ_BYTES - used
            if remaining <= 0:
                truncated = True
                continue
            if len(encoded) + 1 > remaining:
                piece = encoded[:remaining].decode("utf-8", errors="ignore")
                out.append(piece)
                used += len(piece.encode("utf-8"))
                truncated = True
                continue
            out.append(rendered)
            used += len(encoded) + 1
    if read_tracker is not None:
        read_tracker.add(file_path)
    if not out:
        return "(no lines in requested range)"
    if truncated:
        shown_end = offset + len(out) - 1
        out.append(f"... truncated (showing lines {offset}-{shown_end} of {total_lines})")
    return "\n".join(out)


def _count_lines(path: Path, cancel_token: Any | None) -> int:
    count = 0
    last = b""
    with path.open("rb") as fh:
        while True:
            _check_cancel(cancel_token)
            chunk = fh.read(65536)
            if not chunk:
                break
            count += chunk.count(b"\n")
            last = chunk[-1:]
    if path.stat().st_size and last != b"\n":
        count += 1
    return count


def file_info(
    cwd: Path,
    paths: list[str],
    line_count: bool = False,
    cancel_token: Any | None = None,
) -> str:
    """Return type/size/mtime/mode metadata for one or more workspace entries."""
    _check_cancel(cancel_token)
    if not isinstance(paths, list) or not paths:
        raise ValueError("paths must be a non-empty array")
    if len(paths) > MAX_FILE_INFO_PATHS:
        raise ValueError(f"paths must contain at most {MAX_FILE_INFO_PATHS} items")

    cwd_resolved = cwd.resolve()
    rows: list[str] = []
    for raw in paths:
        _check_cancel(cancel_token)
        if not isinstance(raw, str) or not raw.strip():
            rows.append(f"{raw!r}: error: path must be a non-empty string")
            continue
        try:
            target, rel = _workspace_entry_path(cwd, raw)
        except (OSError, ValueError) as e:
            rows.append(f"{raw}: error: {e}")
            continue
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            rows.append(f"{rel}: error: not found")
            continue
        except OSError as e:
            rows.append(f"{rel}: error: {e}")
            continue

        mode = oct(stat.S_IMODE(st.st_mode))
        mtime = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))
        if stat.S_ISLNK(st.st_mode):
            try:
                link_target = os.readlink(target)
            except OSError:
                link_target = "?"
            try:
                inside = "yes" if target.resolve().is_relative_to(cwd_resolved) else "no"
            except (OSError, RuntimeError):
                inside = "unknown"
            rows.append(f"[symlink] {rel} -> {link_target} target_inside={inside}")
        elif stat.S_ISDIR(st.st_mode):
            entries = 0
            try:
                with os.scandir(target) as it:
                    for _entry in it:
                        entries += 1
                        if entries % 1000 == 0:
                            _check_cancel(cancel_token)
            except OSError as e:
                rows.append(f"[dir] {rel} entries=error ({e})")
                continue
            rows.append(f"[dir] {rel} entries={entries}")
        elif stat.S_ISREG(st.st_mode):
            binary = "unknown"
            try:
                with target.open("rb") as fh:
                    binary = "yes" if b"\x00" in fh.read(4096) else "no"
            except OSError:
                pass
            extra = ""
            if line_count:
                if st.st_size > FILE_INFO_LINE_COUNT_MAX_BYTES:
                    extra = f" lines=skipped(size>{FILE_INFO_LINE_COUNT_MAX_BYTES})"
                elif binary == "yes":
                    extra = " lines=skipped(binary)"
                else:
                    try:
                        extra = f" lines={_count_lines(target, cancel_token)}"
                    except OSError as e:
                        extra = f" lines=error({e})"
            rows.append(
                f"[file] {rel} size={st.st_size} mtime={mtime} mode={mode} "
                f"binary={binary}{extra}"
            )
        else:
            rows.append(f"[other] {rel} mode={mode}")

    return _cap_text("\n".join(rows)) if rows else "(no paths)"


def file_read_batch(
    cwd: Path,
    files: list[dict[str, Any]],
    max_chars: int = MAX_READ_BYTES,
    cancel_token: Any | None = None,
    allow_outside: bool = False,
    read_tracker: set[Path] | None = None,
) -> str:
    """Read several files in one call, capped by a total character budget."""
    _check_cancel(cancel_token)
    if not isinstance(files, list) or not files:
        raise ValueError("files must be a non-empty array")
    if len(files) > MAX_READ_FILES:
        raise ValueError(f"files must contain at most {MAX_READ_FILES} items")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    max_chars = min(int(max_chars), MAX_READ_BYTES)

    blocks: list[str] = []
    used = 0
    for i, spec in enumerate(files):
        _check_cancel(cancel_token)
        if not isinstance(spec, dict):
            blocks.append(f"Error: files[{i}] must be an object")
            continue
        path = spec.get("path")
        if not isinstance(path, str) or not path.strip():
            blocks.append(f"Error: files[{i}].path must be a non-empty string")
            continue
        offset = spec.get("offset", 1)
        limit = spec.get("limit", MAX_LINES_DEFAULT)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
            blocks.append(f"Error: files[{i}].offset must be an integer >= 1")
            continue
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            blocks.append(f"Error: files[{i}].limit must be an integer >= 1")
            continue
        try:
            text = file_read(cwd, path, offset=offset, limit=min(limit, 5000),
                             allow_outside=allow_outside, read_tracker=read_tracker)
        except Exception as e:
            text = f"Error: {e}"
        block = f"===== {path} =====\n{text}"
        if used + len(block) + 1 > max_chars:
            remaining = max_chars - used
            if remaining > 0:
                blocks.append(block[:remaining])
            blocks.append(f"... batch truncated ({len(files) - i} file(s) not fully shown)")
            break
        blocks.append(block)
        used += len(block) + 1
    return "\n".join(blocks)


def file_write(cwd: Path, path: str, content: str, plan_only: bool = False,
               append: bool = False, overwrite: bool = False,
               read_paths: set[Path] | None = None) -> str:
    file_path = resolve_workspace_path(cwd, path)
    ensure_project_write_allowed(cwd, file_path)
    if plan_only:
        _ensure_plan_write_allowed(cwd, file_path)
    if not bool(append) and file_path.is_file():
        # Plan notes are living documents: replacing one requires read-in-session
        # plus an explicit overwrite=true, and every replacement is backed up —
        # a forgotten append=true once wiped a whole progress file.
        _guard_note_overwrite(cwd, file_path, bool(overwrite), read_paths)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if bool(append) else "w"
    with file_path.open(mode, encoding="utf-8") as f:
        f.write(content)
    verb = "Appended" if mode == "a" else "Wrote"
    return f"{verb} {len(content)} characters to {file_path.relative_to(cwd.resolve())}"


def file_edit(cwd: Path, path: str, old_string: str, new_string: str, replace_all: bool = False, plan_only: bool = False) -> str:
    if not old_string:
        raise ValueError("old_string must not be empty")
    if old_string == new_string:
        raise ValueError("old_string and new_string must differ")
    file_path = resolve_workspace_path(cwd, path)
    ensure_project_write_allowed(cwd, file_path)
    if plan_only:
        _ensure_plan_write_allowed(cwd, file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if file_path.is_dir():
        raise IsADirectoryError(f"Not a file: {path}")
    if not file_path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    if file_path.stat().st_size > MAX_READ_BYTES * 5:
        raise ValueError("File too large to edit safely with file_edit")
    data = file_path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"File is not valid UTF-8: {path}") from e
    count = text.count(old_string)
    if count == 0:
        raise ValueError("old_string not found")
    if count > 1 and not replace_all:
        raise ValueError(f"old_string found {count} times; provide more context or set replace_all=true")
    if replace_all:
        new_text = text.replace(old_string, new_string)
        replaced = count
    else:
        new_text = text.replace(old_string, new_string, 1)
        replaced = 1
    mode = file_path.stat().st_mode & 0o7777
    _atomic_write_bytes(file_path, new_text.encode("utf-8"), mode)
    rel = file_path.relative_to(cwd.resolve())
    return f"Replaced {replaced} occurrence(s) in {rel}"


def _remove_entry(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def file_delete(cwd: Path, path: str, plan_only: bool = False) -> str:
    file_path, rel = _workspace_entry_path(cwd, path)
    if plan_only:
        _ensure_plan_write_allowed(cwd, file_path)
    if not os.path.lexists(file_path):
        raise FileNotFoundError(f"File not found: {path}")
    ensure_project_write_allowed(cwd, file_path)
    if file_path.is_dir() and not file_path.is_symlink():
        raise IsADirectoryError(f"Not a file: {path}")
    os.unlink(file_path)
    return f"Deleted {rel}"


def _mutation_pair(
    cwd: Path,
    source: str,
    destination: str,
    action: str,
) -> tuple[Path, str, Path, str]:
    src, src_rel = _workspace_entry_path(cwd, source)
    dst, dst_rel = _workspace_entry_path(cwd, destination)
    if src == dst:
        raise ValueError("source and destination are the same path")
    if not os.path.lexists(src):
        raise FileNotFoundError(f"Source not found: {source}")
    if os.path.isdir(src) and not os.path.islink(src):
        src_resolved = src.resolve()
        dst_resolved = dst.resolve(strict=False)
        if dst_resolved == src_resolved or src_resolved in dst_resolved.parents:
            raise ValueError(f"Cannot {action} a directory into itself")
    return src, src_rel, dst, dst_rel


def _prepare_destination(cwd: Path, dst: Path, destination: str, overwrite: bool) -> None:
    ensure_project_write_allowed(cwd, dst)
    if os.path.lexists(dst):
        if not overwrite:
            raise ValueError(f"Destination already exists: {destination}")
        if dst.is_dir() and not dst.is_symlink():
            raise ValueError("Cannot overwrite a directory")
    dst.parent.mkdir(parents=True, exist_ok=True)


def file_move(
    cwd: Path,
    source: str,
    destination: str,
    overwrite: bool = False,
) -> str:
    src, src_rel, dst, dst_rel = _mutation_pair(cwd, source, destination, "move")
    _prepare_destination(cwd, dst, destination, overwrite)
    try:
        os.replace(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        # shutil.move cannot replace an existing destination itself; the
        # overwrite policy was already validated above.
        if os.path.lexists(dst) and not (dst.is_dir() and not dst.is_symlink()):
            os.unlink(dst)
        shutil.move(str(src), str(dst))
    return f"Moved {src_rel} -> {dst_rel}"


def file_copy(
    cwd: Path,
    source: str,
    destination: str,
    overwrite: bool = False,
) -> str:
    src, src_rel, dst, dst_rel = _mutation_pair(cwd, source, destination, "copy")
    _prepare_destination(cwd, dst, destination, overwrite)
    tmp = dst.with_name(f".{dst.name}.tmp.cody-{uuid.uuid4().hex}")
    try:
        if src.is_symlink():
            os.symlink(os.readlink(src), tmp)
        elif src.is_dir():
            shutil.copytree(src, tmp, symlinks=True)
        else:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        try:
            if os.path.lexists(tmp):
                _remove_entry(tmp)
        except OSError:
            pass
    return f"Copied {src_rel} -> {dst_rel}"


SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules", ".venv", "venv", "dist", "build"}


def _is_skipped(rel: str) -> bool:
    return any(p in SKIP_DIRS for p in rel.split("/"))


def _is_skipped_search(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in SKIP_DIRS for p in parts):
        return True
    # Session transcripts are noisy and may contain prior tool output; keep
    # plan/project/progress docs searchable. Explicit path=".cody/sessions" overrides.
    return parts[:2] == [PROJECT_DIR_NAME, "sessions"]


def _entry_rel_fast(cwd_resolved: Path, path: Path) -> str | None:
    """Workspace-relative path without resolving non-symlink entries.

    os.walk(followlinks=False) means only the leaf can be a symlink. For regular
    files we avoid per-file resolve() syscalls; symlink leaves still go through the
    full escape check.
    """
    try:
        if path.is_symlink():
            return _workspace_entry_rel(cwd_resolved, path)
        rel = os.path.relpath(path, cwd_resolved)
    except (OSError, RuntimeError, ValueError):
        return None
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return None
    return rel.replace(os.sep, "/")


def _iter_workspace_entries(
    cwd: Path,
    base: Path,
    *,
    include_dirs: bool = False,
    exclude: list[str] | None = None,
    cancel_token: Any | None = None,
):
    """Yield (path, rel, is_dir) for entries under base, pruning skipped dirs early."""
    _check_cancel(cancel_token)
    cwd_resolved = cwd.resolve()
    base_rel = _workspace_entry_rel(cwd_resolved, base) or ""
    if base_rel == ".":
        base_rel = ""
    # An explicitly targeted skipped dir (path="build", path=".cody/sessions")
    # is searched in full; otherwise skipped trees are never walked.
    allow_skipped = bool(base_rel and _is_skipped_search(base_rel))
    excludes = [pattern for pattern in (exclude or []) if pattern]

    def excluded(rel: str, name: str) -> bool:
        return any(
            fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(name, pattern)
            for pattern in excludes
        )

    if base.is_file():
        rel = _entry_rel_fast(cwd_resolved, base)
        if rel is None:
            return
        if not allow_skipped and _is_skipped_search(rel):
            return
        if excluded(rel, base.name):
            return
        yield base, rel, False
        return

    for root, dirs, files in os.walk(base, followlinks=False):
        _check_cancel(cancel_token)
        root_path = Path(root)
        kept: list[str] = []
        for name in sorted(dirs):
            child = root_path / name
            rel = _entry_rel_fast(cwd_resolved, child)
            if rel is None:
                continue
            if not allow_skipped and _is_skipped_search(rel):
                continue
            if excluded(rel, name):
                continue
            kept.append(name)
            if include_dirs:
                yield child, rel, True
        dirs[:] = kept
        for name in sorted(files):
            p = root_path / name
            rel = _entry_rel_fast(cwd_resolved, p)
            if rel is None:
                continue
            if not allow_skipped and _is_skipped_search(rel):
                continue
            if excluded(rel, name):
                continue
            yield p, rel, False


def _iter_workspace_files(
    cwd: Path,
    base: Path,
    *,
    include: str | None = None,
    exclude: list[str] | None = None,
    cancel_token: Any | None = None,
):
    """Yield (path, rel) for searchable files under base."""
    for path, rel, is_dir in _iter_workspace_entries(
        cwd,
        base,
        exclude=exclude,
        cancel_token=cancel_token,
    ):
        if is_dir:
            continue
        if include and not fnmatch.fnmatch(rel, include) and not fnmatch.fnmatch(path.name, include):
            continue
        yield path, rel


def _glob_match_parts(path_parts: tuple[str, ...], pat_parts: tuple[str, ...]) -> bool:
    if not pat_parts:
        return not path_parts
    head, rest = pat_parts[0], pat_parts[1:]
    if head == "**":
        if _glob_match_parts(path_parts, rest):
            return True
        return bool(path_parts) and _glob_match_parts(path_parts[1:], pat_parts)
    if not path_parts:
        return False
    name = path_parts[0]
    pattern = head
    if os.name == "nt":
        name = name.lower()
        pattern = pattern.lower()
    if not fnmatch.fnmatchcase(name, pattern):
        return False
    return _glob_match_parts(path_parts[1:], rest)


def _glob_match(rel: str, pattern: str) -> bool:
    rel_norm = rel.replace(os.sep, "/")
    pat_norm = pattern.replace("\\", "/")
    while pat_norm.startswith("./"):
        pat_norm = pat_norm[2:]
    while "//" in pat_norm:
        pat_norm = pat_norm.replace("//", "/")
    # pathlib treats embedded "**" inside a segment like "*".
    pat_parts = []
    for part in pat_norm.split("/"):
        if part != "**" and "**" in part:
            part = part.replace("**", "*")
        pat_parts.append(part)
    return _glob_match_parts(tuple(rel_norm.split("/")), tuple(pat_parts))


def glob_paths(
    cwd: Path,
    pattern: str,
    path: str = ".",
    limit: int = 200,
    cancel_token: Any | None = None,
    entry_type: str = "file",
) -> list[str]:
    _check_cancel(cancel_token)
    if entry_type not in {"file", "dir", "any"}:
        raise ValueError("entry_type must be 'file', 'dir', or 'any'")
    base = resolve_workspace_path(cwd, path)
    if not base.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    root = base if base.is_dir() else base.parent
    cap = max(1, min(limit, 1000))
    pat = pattern.replace("\\", "/")

    if "**" in pat:
        # Recursive patterns: a pruned walk avoids visiting build/venv/.git.
        # Patterns are relative to the search root (pathlib semantics), so strip
        # the root prefix before matching and return the workspace-relative path.
        cwd_resolved = cwd.resolve()
        root_rel = _workspace_entry_rel(cwd_resolved, root) or ""
        if root_rel == ".":
            root_rel = ""
        prefix = root_rel.rstrip("/") + "/" if root_rel else ""
        matches = []
        for _, rel, is_dir in _iter_workspace_entries(
            cwd,
            root,
            include_dirs=entry_type != "file",
            cancel_token=cancel_token,
        ):
            if entry_type == "file" and is_dir:
                continue
            if entry_type == "dir" and not is_dir:
                continue
            match_rel = rel[len(prefix):] if prefix and rel.startswith(prefix) else rel
            if _glob_match(match_rel, pat):
                matches.append(rel)
                if len(matches) >= cap:
                    break
        return sorted(matches)

    # Non-recursive patterns only visit the exact depth, so pathlib's matcher is
    # both fast and a precise source of truth.
    cwd_resolved = cwd.resolve()
    base_rel = _workspace_entry_rel(cwd_resolved, base) or ""
    if base_rel == ".":
        base_rel = ""
    allow_skipped = bool(base_rel and _is_skipped_search(base_rel))
    matches = []
    for i, m in enumerate(root.glob(pat)):
        if i % 64 == 0:
            _check_cancel(cancel_token)
        is_dir = m.is_dir()
        if entry_type == "file" and is_dir:
            continue
        if entry_type == "dir" and not is_dir:
            continue
        rel = _entry_rel_fast(cwd_resolved, m)
        if rel is None:
            continue
        if not allow_skipped and _is_skipped_search(rel):
            continue
        matches.append(rel)
    return sorted(matches)[:cap]


def _match_snippet(line: str, match_start: int) -> str:
    if len(line) <= 400:
        return line
    start = max(0, match_start - 120)
    end = min(len(line), start + 400)
    snippet = line[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(line):
        snippet = snippet + "..."
    return snippet


def _context_text(line: str) -> str:
    return line if len(line) <= 400 else line[:400] + "..."


def grep_paths(
    cwd: Path,
    pattern: str,
    path: str = ".",
    include: str | None = None,
    literal: bool = False,
    limit: int = 200,
    cancel_token: Any | None = None,
    *,
    ignore_case: bool = False,
    exclude: list[str] | None = None,
    context: int = 0,
    files_only: bool = False,
) -> list[Any]:
    import re
    _check_cancel(cancel_token)
    if len(pattern) > 1000:
        raise ValueError("pattern too long")
    base = resolve_workspace_path(cwd, path)
    if not base.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    flags = re.MULTILINE | (re.IGNORECASE if ignore_case else 0)
    try:
        rx = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error as e:
        raise ValueError(f"Invalid pattern: {e}") from e

    cap = max(1, min(limit, 1000))
    context = max(0, min(int(context), 10))
    excludes = [str(p) for p in (exclude or []) if str(p).strip()]
    out: list[Any] = []
    matched = 0
    for f, rel in _iter_workspace_files(
        cwd,
        base,
        include=include,
        exclude=excludes,
        cancel_token=cancel_token,
    ):
        _check_cancel(cancel_token)
        try:
            if files_only:
                with f.open("r", encoding="utf-8", errors="replace") as fh:
                    if "\x00" in fh.read(4096):
                        continue
                    fh.seek(0)
                    for i, raw_line in enumerate(fh, start=1):
                        if i % 256 == 0:
                            _check_cancel(cancel_token)
                        line = raw_line.rstrip("\r\n")
                        scan_line = line if len(line) <= 4000 else line[:4000]
                        if rx.search(scan_line):
                            out.append(rel)
                            break
                if len(out) >= cap:
                    return out
                continue

            if context > 0:
                try:
                    size = f.stat().st_size
                except OSError:
                    size = 0
                if size <= GREP_CONTEXT_MAX_BYTES:
                    with f.open("r", encoding="utf-8", errors="replace") as fh:
                        if "\x00" in fh.read(4096):
                            continue
                        fh.seek(0)
                        lines = fh.readlines()
                    matches: list[tuple[int, int, str]] = []
                    for idx, raw_line in enumerate(lines):
                        if idx % 256 == 0:
                            _check_cancel(cancel_token)
                        line = raw_line.rstrip("\r\n")
                        scan_line = line if len(line) <= 4000 else line[:4000]
                        match = rx.search(scan_line)
                        if match:
                            matches.append((idx, match.start(), line))
                            if len(matches) >= cap - matched:
                                break
                    if not matches:
                        continue
                    match_indices = {idx for idx, _, _ in matches}
                    snippets = {idx: _match_snippet(line, start) for idx, start, line in matches}
                    ranges: list[tuple[int, int]] = []
                    for idx, _, _ in matches:
                        start = max(0, idx - context)
                        end = min(len(lines) - 1, idx + context)
                        if ranges and start <= ranges[-1][1] + 1:
                            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
                        else:
                            ranges.append((start, end))
                    for start, end in ranges:
                        for idx in range(start, end + 1):
                            if idx % 256 == 0:
                                _check_cancel(cancel_token)
                            is_match = idx in match_indices
                            text = snippets[idx] if is_match else _context_text(lines[idx].rstrip("\r\n"))
                            out.append({
                                "path": rel,
                                "line": idx + 1,
                                "text": text,
                                "is_match": is_match,
                            })
                    matched += len(matches)
                    if matched >= cap:
                        return out
                    continue

            # Stream line-by-line so files larger than the read cap can still be
            # searched without loading the whole file into memory. Large files
            # also fall back to this path when context was requested.
            with f.open("r", encoding="utf-8", errors="replace") as fh:
                if "\x00" in fh.read(4096):
                    continue
                fh.seek(0)
                for i, raw_line in enumerate(fh, start=1):
                    if i % 256 == 0:
                        _check_cancel(cancel_token)
                    line = raw_line.rstrip("\r\n")
                    scan_line = line if len(line) <= 4000 else line[:4000]
                    match = rx.search(scan_line)
                    if match:
                        out.append({
                            "path": rel,
                            "line": i,
                            "text": _match_snippet(line, match.start()),
                        })
                        matched += 1
                        if matched >= cap:
                            return out
        except OSError:
            continue
    return out


def list_dir(cwd: Path, path: str = ".", limit: int = 200, cancel_token: Any | None = None) -> str:
    _check_cancel(cancel_token)
    base = resolve_workspace_path(cwd, path)
    if not base.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    if not base.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    entries = []
    cwd_resolved = cwd.resolve()
    base_rel = _workspace_entry_rel(cwd_resolved, base) or ""
    if base_rel == ".":
        base_rel = ""
    for e in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        _check_cancel(cancel_token)
        rel = _workspace_entry_rel(cwd_resolved, e)
        if rel is None:
            continue
        # Skip generated dirs during normal listing, but allow explicit listing of a skipped dir.
        if _is_skipped(rel) and not (base_rel and (rel == base_rel or rel.startswith(base_rel.rstrip('/') + '/'))):
            continue
        kind = "dir" if e.is_dir() else "file"
        size = ""
        if e.is_file():
            try:
                size = f" {e.stat().st_size}"
            except OSError:
                size = ""
        entries.append(f"[{kind}]{size} {rel}")
        if len(entries) >= max(1, min(limit, 1000)):
            break
    return "\n".join(entries) if entries else "(empty directory)"


def read_image(cwd: Path, path: str) -> dict[str, Any]:
    """Validate and describe an image file for the ``image_read`` tool.

    Returns metadata only — no image bytes. The caller (the agent) keeps the
    resolved path as a pending reference and re-reads/encodes at request time,
    so image data never bloats the session transcript.
    """
    from .. import images

    _check_cancel(None)
    target = resolve_workspace_path(cwd, path)
    try:
        rel = target.relative_to(cwd.resolve()).as_posix()
    except ValueError:
        rel = path
    mime = images.image_mime(target)
    if mime is None:
        raise ValueError(
            f"Unsupported image type '{target.suffix or '(no extension)'}' for {rel}. "
            f"Supported: {', '.join(sorted(images.IMAGE_MIME))}."
        )
    try:
        size = target.stat().st_size
    except OSError as e:
        raise FileNotFoundError(f"Image not found: {rel}") from e
    if size == 0:
        raise ValueError(f"Image file is empty: {rel}")
    dims = images.sniff_dimensions(target)
    if dims and dims[0] * dims[1] > images.IMAGE_MAX_PIXELS:
        w, h = dims
        raise ValueError(
            f"Image too large: {rel} is {w}x{h} ({w * h} pixels, limit "
            f"{images.IMAGE_MAX_PIXELS}). Resize it before attaching."
        )
    return {"path": rel, "mime": mime, "size": size, "dimensions": dims}
