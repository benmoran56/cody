from __future__ import annotations

"""Unified-diff helpers for edit tools.

Edit-producing tools (file_write, file_edit, apply_patch) capture the file's
content before and after a write and hand it to :func:`make_diff`, which
returns a compact structure the TUI renders as colored transcript lines. The
diffs are presentation-only: the string returned to the model is unchanged, so
these pure helpers never affect tool behavior or session persistence.

Design mirrors the current coding-agent consensus (Codex CLI, Gemini CLI,
Aider): a header with ``(+N −M)`` counts and a gap marker between distant
changes. Stdlib ``difflib`` only.
"""

import difflib

# Context lines kept around each change; a longer run of unchanged lines
# between two changes collapses into a single "..." gap marker.
CONTEXT = 3


def make_diff(path: str, before: str, after: str) -> dict | None:
    """Return a diff payload for a file that changed, or None if unchanged.

    The payload is JSON-safe (only lists/strings/ints) so the TUI can render it
    without touching anything else::

        {"path": "src/foo.py", "added": 4, "removed": 1, "hunks": [
            {"old_start": 10, "new_start": 10,
             "lines": ["  10 |  keep", "  11 |-old", "  11 |+new"]}]}

    Each entry in ``lines`` is a pre-rendered transcript line carrying a gutter
    sign (``+`` added, ``-`` removed, `` `` context) and a line number; a
    ``"..."`` entry is a gap marker between distant changes.
    """
    if before == after:
        return None

    before_lines = before.splitlines()
    after_lines = after.splitlines()
    matcher = difflib.SequenceMatcher(a=before_lines, b=after_lines, autojunk=False)

    # Flat stream of rows: (kind, text, old_no, new_no), kind in ctx/+/- .
    rows: list[tuple[str, str, int, int]] = []
    old_no = new_no = 1
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for idx in range(i1, i2):
                rows.append(("ctx", before_lines[idx], old_no, new_no))
                old_no += 1
                new_no += 1
        elif tag == "delete":
            for idx in range(i1, i2):
                rows.append(("-", before_lines[idx], old_no, new_no))
                old_no += 1
        elif tag == "insert":
            for idx in range(j1, j2):
                rows.append(("+", after_lines[idx], old_no, new_no))
                new_no += 1
        else:  # replace
            for idx in range(i1, i2):
                rows.append(("-", before_lines[idx], old_no, new_no))
                old_no += 1
            for idx in range(j1, j2):
                rows.append(("+", after_lines[idx], old_no, new_no))
                new_no += 1

    # Trim leading/trailing context so hunks hug the changes.
    a = 0
    while a < len(rows) and rows[a][0] == "ctx":
        a += 1
    b = len(rows)
    while b > a and rows[b - 1][0] == "ctx":
        b -= 1
    body = rows[a:b]
    if not body:
        return None

    hunks = _collapse(body)
    added = sum(1 for kind, *_rest in body if kind == "+")
    removed = sum(1 for kind, *_rest in body if kind == "-")
    return {"path": path, "added": added, "removed": removed, "hunks": hunks}


def _collapse(body: list[tuple[str, str, int, int]]) -> list[dict]:
    """Group rows into hunks, collapsing long context runs into gap markers.

    A hunk is a maximal run of rows containing at least one change, plus up to
    ``CONTEXT`` lines of surrounding context. Two changes separated by more
    than ``2 * CONTEXT`` context lines are split into distinct hunks; the
    boundary is recorded with ``gap_before`` so the TUI can render "..." between
    them.
    """
    # Walk the body, collecting change clusters split at long context runs.
    clusters: list[list[tuple[str, str, int, int]]] = []
    gap_before: list[bool] = []  # parallel to clusters: did a long gap precede?
    current: list[tuple[str, str, int, int]] = []
    current_had_gap = False
    i = 0
    n = len(body)

    def flush() -> None:
        nonlocal current, current_had_gap
        if current:
            clusters.append(current)
            gap_before.append(current_had_gap)
        current = []
        current_had_gap = False

    while i < n:
        kind, text, old_no, new_no = body[i]
        if kind == "ctx":
            j = i
            while j < n and body[j][0] == "ctx":
                j += 1
            run = body[i:j]
            has_change_after = any(r[0] in ("+", "-") for r in body[j:])
            if current and has_change_after and len(run) > CONTEXT * 2:
                # Long gap between two change clusters: bounded lead-in, flush,
                # then bounded trailing context leads the next cluster.
                current.extend(run[:CONTEXT])
                flush()
                current = run[-CONTEXT:]
                current_had_gap = True
            elif current:
                current.extend(run)
            # Leading context with no preceding change is dropped.
            i = j
        else:
            current.append(body[i])
            i += 1
    flush()

    hunks: list[dict] = []
    for idx, cluster in enumerate(clusters):
        first_change = next(k for k, r in enumerate(cluster) if r[0] in ("+", "-"))
        last_change = next(
            k for k in range(len(cluster) - 1, -1, -1) if cluster[k][0] in ("+", "-")
        )
        lo = max(0, first_change - CONTEXT)
        hi = min(len(cluster), last_change + 1 + CONTEXT)
        window = cluster[lo:hi]
        old_start = next((r[2] for r in window), 1)
        new_start = next((r[3] for r in window), 1)
        hunk = {
            "old_start": old_start,
            "new_start": new_start,
            "gap_before": idx > 0 and gap_before[idx],
            "lines": [_render(r) for r in window],
        }
        hunks.append(hunk)
    return hunks


def _render(row: tuple[str, str, int, int]) -> str:
    kind, text, old_no, new_no = row
    if kind == "ctx":
        return f"{new_no:>4} | {text}"
    if kind == "-":
        # A removed line exists only in the old file: number it by old_no.
        return f"{old_no:>4} |-{text}"
    # Insertions and context are numbered by their position in the new file.
    return f"{new_no:>4} |{kind}{text}"
