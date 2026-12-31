from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .files import MAX_READ_BYTES, ensure_project_write_allowed, resolve_workspace_path


MAX_FILE_BYTES = MAX_READ_BYTES * 5
MAX_EDITS = 20


class _PatchCancelled(Exception):
    pass


@dataclass
class _Edit:
    path: str
    old_string: str
    new_string: str
    replace_all: bool


@dataclass
class _FilePlan:
    path: Path
    original: bytes
    mode: int
    text: str


def apply_patch(cwd: Path, edits: list[Any], cancel_token: Any = None) -> str:
    """Apply a preflighted batch of exact text replacements atomically per file."""
    if not isinstance(edits, list) or not edits:
        return "Error: edits must be a non-empty array"
    if len(edits) > MAX_EDITS:
        return f"Error: edits must contain at most {MAX_EDITS} items"

    plans: dict[Path, _FilePlan] = {}
    order: list[Path] = []
    total = 0

    for index, raw in enumerate(edits):
        if _cancelled(cancel_token):
            return "[cancelled]"
        try:
            edit = _parse_edit(raw, index)
            resolved = resolve_workspace_path(cwd, edit.path)
            ensure_project_write_allowed(cwd, resolved)
            plan = plans.get(resolved)
            if plan is None:
                plan = _load_plan(cwd, resolved, edit.path)
                plans[resolved] = plan
                order.append(resolved)
            count = plan.text.count(edit.old_string)
            if count == 0:
                raise ValueError("old_string not found")
            if count > 1 and not edit.replace_all:
                raise ValueError(
                    f"old_string found {count} times; provide more context or set replace_all=true"
                )
            if edit.replace_all:
                plan.text = plan.text.replace(edit.old_string, edit.new_string)
                replaced = count
            else:
                plan.text = plan.text.replace(edit.old_string, edit.new_string, 1)
                replaced = 1
            total += replaced
        except (TypeError, ValueError, OSError) as e:
            return f"Error: edit {index + 1}: {e}"

    written: list[_FilePlan] = []
    try:
        for resolved in order:
            if _cancelled(cancel_token):
                raise _PatchCancelled()
            plan = plans[resolved]
            _atomic_write(plan.path, plan.text.encode("utf-8"), plan.mode)
            written.append(plan)
            if _cancelled(cancel_token):
                raise _PatchCancelled()
    except _PatchCancelled:
        _rollback(written)
        return "[cancelled]"
    except Exception as e:
        failed = _rollback(written)
        suffix = f"; rollback failed for {', '.join(failed)}" if failed else ""
        return f"Error: failed to write patch: {e}{suffix}"

    names = ", ".join(str(_rel(cwd, plans[p].path)) for p in order)
    return f"Applied {total} replacement(s) across {len(order)} file(s): {names}"


def _cancelled(cancel_token: Any) -> bool:
    return cancel_token is not None and getattr(cancel_token, "is_cancelled", False)


def _parse_edit(raw: Any, index: int) -> _Edit:
    prefix = f"edits[{index}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{prefix} must be an object")
    for key in ("path", "old_string", "new_string"):
        if key not in raw:
            raise ValueError(f"{prefix} missing {key}")
        if not isinstance(raw[key], str):
            raise ValueError(f"{prefix}.{key} must be a string")
    path = raw["path"]
    if not path.strip():
        raise ValueError(f"{prefix}.path must not be empty")
    old_string = raw["old_string"]
    if not old_string:
        raise ValueError(f"{prefix}.old_string must not be empty")
    new_string = raw["new_string"]
    if old_string == new_string:
        raise ValueError(f"{prefix}.old_string and new_string must differ")
    replace_all = raw.get("replace_all", False)
    if not isinstance(replace_all, bool):
        raise ValueError(f"{prefix}.replace_all must be a boolean")
    return _Edit(path, old_string, new_string, replace_all)


def _load_plan(cwd: Path, resolved: Path, display: str) -> _FilePlan:
    if not resolved.exists():
        raise ValueError(f"File not found: {display}")
    if resolved.is_dir():
        raise ValueError(f"Not a file: {display}")
    if not resolved.is_file():
        raise ValueError(f"Not a regular file: {display}")
    size = resolved.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ValueError("File too large to patch safely")
    try:
        data = resolved.read_bytes()
    except OSError as e:
        raise ValueError(f"Could not read file: {display}: {e}") from e
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"File is not valid UTF-8: {display}") from e
    mode = resolved.stat().st_mode & 0o7777
    return _FilePlan(path=resolved, original=data, mode=mode, text=text)


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    tmp = path.with_name(f"{path.name}.tmp.cody-patch-{uuid.uuid4().hex}")
    try:
        tmp.write_bytes(data)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _rollback(written: list[_FilePlan]) -> list[str]:
    failed: list[str] = []
    for plan in reversed(written):
        try:
            _atomic_write(plan.path, plan.original, plan.mode)
        except Exception:
            failed.append(str(plan.path))
    return failed


def _rel(cwd: Path, path: Path) -> Path:
    try:
        return path.relative_to(cwd.resolve())
    except ValueError:
        return path
