"""Small stdlib-only Markdown renderer for the Cody TUI.

This intentionally supports a practical terminal subset rather than full
CommonMark: headings, emphasis, inline code, fenced code, lists, quotes,
rules, links, and simple tables. Output is a list of wrapped rows with abstract
style names that the TUI maps to curses attributes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .highlight import highlight_line


STYLE_SEP = "|"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_TASK_RE = re.compile(r"^\[([ xX])\]\s+(.*)$")
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
_CODE_RE = re.compile(r"(`+)(.+?)\1", re.DOTALL)
_RULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_TABLE_DELIM_CELL_RE = re.compile(r":?-{3,}:?")
_SPECIALS = "`*_[]\\"


@dataclass(frozen=True)
class StyledSpan:
    start: int
    end: int
    style: str


@dataclass(frozen=True)
class RenderedLine:
    text: str
    spans: tuple[StyledSpan, ...] = ()
    prefix: str = ""
    prefix_style: str = ""


@dataclass(frozen=True)
class _Segment:
    text: str
    styles: tuple[str, ...] = ()

    @property
    def style(self) -> str:
        return STYLE_SEP.join(self.styles)


def _style(styles: tuple[str, ...], extra: str) -> tuple[str, ...]:
    if extra in styles:
        return styles
    return (*styles, extra)


def _inline_segments(text: str, styles: tuple[str, ...] = ()) -> list[_Segment]:
    """Tokenize inline Markdown into styled segments."""
    out: list[_Segment] = []
    pos = 0
    size = len(text)
    while pos < size:
        ch = text[pos]

        if ch == "\\" and pos + 1 < size and text[pos + 1] in _SPECIALS:
            out.append(_Segment(text[pos + 1], styles))
            pos += 2
            continue

        if ch == "`":
            match = _CODE_RE.match(text, pos)
            if match and match.start(1) == pos:
                out.append(_Segment(match.group(2), _style(styles, "md_code")))
                pos = match.end()
                continue

        if ch == "[":
            match = _LINK_RE.match(text, pos)
            if match:
                label = match.group(1) or match.group(2)
                out.extend(_inline_segments(label, _style(styles, "md_link")))
                pos = match.end()
                continue

        matched = False
        for delimiter, style in (("**", "md_bold"), ("__", "md_bold"), ("*", "md_italic"), ("_", "md_italic")):
            if not text.startswith(delimiter, pos):
                continue
            end = text.find(delimiter, pos + len(delimiter))
            if end <= pos + len(delimiter):
                continue
            if delimiter.endswith("_"):
                # Underscores inside identifiers (snake_case, ANSWER_X) are
                # literal, not emphasis markers.
                before = text[pos - 1] if pos > 0 else ""
                after = text[end + len(delimiter)] if end + len(delimiter) < size else ""
                if before.isalnum() or after.isalnum():
                    continue
            out.extend(_inline_segments(text[pos + len(delimiter):end], _style(styles, style)))
            pos = end + len(delimiter)
            matched = True
            break
        if matched:
            continue

        out.append(_Segment(ch, styles))
        pos += 1
    return _merge_segments(out)


def _merge_segments(segments: list[_Segment]) -> list[_Segment]:
    merged: list[_Segment] = []
    for seg in segments:
        if not seg.text:
            continue
        if merged and merged[-1].styles == seg.styles:
            merged[-1] = _Segment(merged[-1].text + seg.text, seg.styles)
        else:
            merged.append(seg)
    return merged


def _segments_from_chars(chars: list[str], styles: list[str]) -> list[_Segment]:
    segments: list[_Segment] = []
    for index, style in enumerate(styles):
        if segments and segments[-1].style == style:
            segments[-1] = _Segment(segments[-1].text + chars[index], segments[-1].styles)
        else:
            segments.append(_Segment(chars[index], tuple(style.split(STYLE_SEP)) if style else ()))
    return segments


def _spans(segments: list[_Segment]) -> tuple[StyledSpan, ...]:
    spans: list[StyledSpan] = []
    pos = 0
    for seg in segments:
        end = pos + len(seg.text)
        spans.append(StyledSpan(pos, end, seg.style))
        pos = end
    return tuple(spans)


def _wrap_segments(segments: list[_Segment], width: int) -> list[list[_Segment]]:
    """Greedy word-wrap; separator whitespace is consumed at breaks."""
    width = max(1, width)
    chars: list[str] = []
    styles: list[str] = []
    for seg in segments:
        chars.extend(seg.text)
        style = seg.style
        styles.extend([style] * len(seg.text))

    rows: list[list[_Segment]] = []
    pos = 0
    size = len(chars)
    while pos < size:
        end = min(pos + width, size)
        if end < size:
            scan_end = min(end + 1, size)
            cut = -1
            for i in range(scan_end - 1, pos - 1, -1):
                if chars[i].isspace():
                    cut = i
                    break
            if cut > pos:
                next_pos = cut + 1
                while next_pos < size and chars[next_pos].isspace():
                    next_pos += 1
                rows.append(_segments_from_chars(chars[pos:cut], styles[pos:cut]))
                pos = next_pos
                continue
        rows.append(_segments_from_chars(chars[pos:end], styles[pos:end]))
        pos = end
    return rows or [[]]


def _emit_inline(
    out: list[RenderedLine],
    text: str,
    width: int,
    *,
    prefix: str = "",
    prefix_style: str = "",
    extra_style: str = "",
) -> None:
    segments = _inline_segments(text)
    if extra_style:
        segments = [_Segment(seg.text, _style(seg.styles, extra_style)) for seg in segments]
    body_width = max(1, width - len(prefix))
    rows = _wrap_segments(segments, body_width)
    for index, row in enumerate(rows):
        row_prefix = prefix if index == 0 else " " * len(prefix)
        row_text = "".join(seg.text for seg in row)
        out.append(RenderedLine(row_text, _spans(row), row_prefix, prefix_style))


def _slice_tokens(tokens, start: int, end: int) -> tuple[StyledSpan, ...]:
    """Clip non-overlapping highlighted spans to one hard-wrapped chunk."""
    spans: list[StyledSpan] = []
    for tok in tokens:
        s = max(tok.start, start)
        e = min(tok.end, end)
        if s < e:
            spans.append(StyledSpan(s - start, e - start, tok.style))
    return tuple(spans)


def _emit_code_block(out: list[RenderedLine], lines: list[str], width: int, lang: str = "") -> None:
    body_width = max(1, width - 2)
    for raw in lines or [""]:
        if not raw:
            out.append(RenderedLine("", (), "  ", "md_code_block"))
            continue
        tokens = highlight_line(raw, lang)
        for start in range(0, len(raw), body_width):
            end = start + body_width
            out.append(RenderedLine(raw[start:end], _slice_tokens(tokens, start, end), "  ", "md_code_block"))


def _split_table_row(raw: str) -> list[str] | None:
    """Split a simple table row, ignoring pipes in code spans and escapes."""
    s = raw.strip()
    if not s or "|" not in s:
        return None
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    code_ticks = 0
    index = 0
    while index < len(s):
        ch = s[index]
        if ch == "\\" and index + 1 < len(s) and s[index + 1] == "|":
            buf.append("|")
            index += 2
            continue
        if ch == "`":
            end = index
            while end < len(s) and s[end] == "`":
                end += 1
            run = end - index
            if in_code:
                if run == code_ticks:
                    in_code = False
                    code_ticks = 0
            else:
                in_code = True
                code_ticks = run
            buf.append(s[index:end])
            index = end
            continue
        if ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
            index += 1
            continue
        buf.append(ch)
        index += 1
    cells.append("".join(buf).strip())
    if s.startswith("|") and cells and cells[0] == "":
        cells.pop(0)
    if s.endswith("|") and cells and cells[-1] == "":
        cells.pop()
    return cells if len(cells) >= 2 else None


def _table_alignments(cells: list[str] | None) -> list[str] | None:
    if not cells:
        return None
    alignments: list[str] = []
    for cell in cells:
        value = cell.strip()
        if not _TABLE_DELIM_CELL_RE.fullmatch(value):
            return None
        left = value.startswith(":")
        right = value.endswith(":")
        alignments.append("center" if left and right else "right" if right else "left")
    return alignments


def _segments_text(segments: list[_Segment]) -> str:
    return "".join(seg.text for seg in segments)


def _truncate_segments(segments: list[_Segment], width: int) -> list[_Segment]:
    if width <= 0:
        return []
    if len(_segments_text(segments)) <= width:
        return segments
    keep = width - 1
    chars: list[str] = []
    styles: list[str] = []
    for seg in segments:
        for ch in seg.text:
            if len(chars) >= keep:
                break
            chars.append(ch)
            styles.append(seg.style)
        if len(chars) >= keep:
            break
    chars.append("…")
    styles.append("")
    return _segments_from_chars(chars, styles)


def _align_segments(segments: list[_Segment], width: int, align: str, extra_style: str = "") -> list[_Segment]:
    styled = _truncate_segments(segments, width)
    if extra_style:
        styled = [_Segment(seg.text, _style(seg.styles, extra_style)) for seg in styled]
    padding = max(0, width - sum(len(seg.text) for seg in styled))
    if align == "right":
        left, right = padding, 0
    elif align == "center":
        left = padding // 2
        right = padding - left
    else:
        left, right = 0, padding
    pad_style = (extra_style,) if extra_style else ()
    out: list[_Segment] = []
    if left:
        out.append(_Segment(" " * left, pad_style))
    out.extend(styled)
    if right:
        out.append(_Segment(" " * right, pad_style))
    return out


def _allocate_widths(max_lengths: list[int], budget: int) -> list[int]:
    count = len(max_lengths)
    budget = max(count, budget)
    base = max(1, budget // count)
    widths = [min(max(1, length), base) for length in max_lengths]
    remaining = budget - sum(widths)
    while remaining > 0:
        candidates = [i for i in range(count) if widths[i] < max_lengths[i]]
        if not candidates:
            break
        for i in candidates:
            if remaining == 0:
                break
            widths[i] += 1
            remaining -= 1
    return widths


def _emit_table_row(
    out: list[RenderedLine],
    cells: list[list[_Segment]],
    widths: list[int],
    alignments: list[str],
    *,
    header: bool = False,
    padding: bool = True,
) -> None:
    parts: list[_Segment] = [_Segment("│", ("md_table_border",))]
    for index, segments in enumerate(cells):
        if padding:
            parts.append(_Segment(" "))
        parts.extend(_align_segments(
            segments,
            widths[index],
            alignments[index],
            "md_table_header" if header else "",
        ))
        if padding:
            parts.append(_Segment(" "))
        parts.append(_Segment("│", ("md_table_border",)))
    out.append(RenderedLine(_segments_text(parts), _spans(parts)))


def _emit_table_separator(out: list[RenderedLine], widths: list[int], padding: bool) -> None:
    span = 2 if padding else 0
    text = "├" + "┼".join("─" * (width + span) for width in widths) + "┤"
    out.append(RenderedLine(text, (StyledSpan(0, len(text), "md_table_border"),)))


def _clip_line(line: RenderedLine, width: int) -> RenderedLine:
    """Hard-clip a rendered row so it never exceeds the requested width."""
    if width <= 0 or len(line.text) <= width:
        return line
    spans = tuple(
        StyledSpan(span.start, min(span.end, width), span.style)
        for span in line.spans
        if span.start < width
    )
    return RenderedLine(line.text[:width], spans, line.prefix, line.prefix_style)


def _emit_table(
    out: list[RenderedLine],
    header_cells: list[str],
    body_rows: list[list[str]],
    alignments: list[str],
    width: int,
) -> None:
    count = len(alignments)
    start = len(out)
    # A table needs at least one separator plus one character per column.
    # Drop trailing columns on very narrow terminals instead of emitting rows
    # wider than the screen.
    max_cols = max(1, (width - 1) // 2)
    omitted = 0
    if count > max_cols:
        omitted = count - max_cols
        header_cells = header_cells[:max_cols]
        body_rows = [row[:max_cols] for row in body_rows]
        alignments = alignments[:max_cols]
        count = max_cols
    header = [_inline_segments(cell) for cell in header_cells]
    body = [[_inline_segments(cell) for cell in row] for row in body_rows]
    max_lengths: list[int] = []
    for index in range(count):
        lengths = [len(_segments_text(header[index]))]
        lengths.extend(len(_segments_text(row[index])) for row in body)
        max_lengths.append(max(lengths) or 1)
    padding = width >= 4 * count + 1
    overhead = 3 * count + 1 if padding else count + 1
    widths = _allocate_widths(max_lengths, max(count, width - overhead))
    _emit_table_row(out, header, widths, alignments, header=True, padding=padding)
    _emit_table_separator(out, widths, padding)
    for row in body:
        _emit_table_row(out, row, widths, alignments, padding=padding)
    if omitted:
        note = f"… ({omitted} more column{'s' if omitted != 1 else ''} not shown)"
        out.append(RenderedLine(note))
    for index in range(start, len(out)):
        out[index] = _clip_line(out[index], width)


def render_markdown(text: str, width: int) -> list[RenderedLine]:
    """Render Markdown text into wrapped, styled TUI rows."""
    width = max(1, width)
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[RenderedLine] = []
    paragraph: list[str] = []
    list_indent: str | None = None
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            _emit_inline(out, " ".join(paragraph), width)
            paragraph.clear()

    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()

        if not stripped:
            flush_paragraph()
            out.append(RenderedLine(""))
            list_indent = None
            index += 1
            continue

        fence_match = re.match(r"^\s*(`{3,}|~{3,})\s*([^`~]*)$", raw)
        if fence_match:
            flush_paragraph()
            list_indent = None
            fence = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            lang = fence_match.group(2).strip()
            index += 1
            code: list[str] = []
            while index < len(lines):
                candidate = lines[index].strip()
                closes = bool(re.match(rf"^{re.escape(fence)}{{{fence_len},}}\s*$", candidate))
                if closes:
                    index += 1
                    break
                code.append(lines[index])
                index += 1
            _emit_code_block(out, code, width, lang)
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            flush_paragraph()
            list_indent = None
            level = min(len(heading.group(1)), 3)
            _emit_inline(out, heading.group(2), width, extra_style=f"md_h{level}")
            index += 1
            continue

        header_cells = _split_table_row(raw)
        if header_cells and index + 1 < len(lines):
            alignments = _table_alignments(_split_table_row(lines[index + 1]))
            if alignments and len(alignments) == len(header_cells):
                flush_paragraph()
                list_indent = None
                index += 2
                body_rows: list[list[str]] = []
                while index < len(lines):
                    cells = _split_table_row(lines[index])
                    if cells is None:
                        break
                    body_rows.append((cells + [""] * len(alignments))[:len(alignments)])
                    index += 1
                _emit_table(out, header_cells, body_rows, alignments, width)
                continue

        if _RULE_RE.match(stripped):
            flush_paragraph()
            list_indent = None
            out.append(RenderedLine("─" * width, (StyledSpan(0, width, "md_rule"),)))
            index += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            list_indent = None
            quote = stripped[1:].strip()
            _emit_inline(out, quote, width, prefix="▌ ", prefix_style="md_quote", extra_style="md_quote")
            index += 1
            continue

        list_match = _LIST_RE.match(raw)
        if list_match:
            flush_paragraph()
            indent = list_match.group(1).replace("\t", "    ")
            marker = list_match.group(2)
            rest = list_match.group(3)
            task = _TASK_RE.match(rest)
            if task:
                done = task.group(1).lower() == "x"
                marker_prefix = "☑ " if done else "☐ "
                marker_style = "md_task_done" if done else "md_task_open"
                rest = task.group(2)
            elif marker in {"-", "*", "+"}:
                marker_prefix = "• "
                marker_style = "md_bullet"
            else:
                marker_prefix = f"{marker} "
                marker_style = "md_olist"
            indent = indent[:max(0, width - len(marker_prefix) - 1)]
            _emit_inline(out, rest, width, prefix=indent + marker_prefix, prefix_style=marker_style)
            list_indent = indent
            index += 1
            continue

        if list_indent is not None:
            leading = raw[:len(raw) - len(raw.lstrip())].replace("\t", "    ")
            if len(leading) >= len(list_indent):
                flush_paragraph()
                _emit_inline(out, stripped, width, prefix=leading[:max(0, width - 1)])
                index += 1
                continue
            list_indent = None

        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    return out
