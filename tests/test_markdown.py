from cody.ui.markdown import render_markdown


def test_headings_are_unmarked_and_styled():
    lines = render_markdown("# One\n## Two\n### Three", 80)
    assert [line.text for line in lines] == ["One", "Two", "Three"]
    assert [line.spans[0].style for line in lines] == ["md_h1", "md_h2", "md_h3"]


def test_inline_emphasis_code_and_links():
    lines = render_markdown("Hello **bold** *italic* `code` [label](http://x)", 120)
    line = lines[0]
    assert line.text == "Hello bold italic code label"
    styles = [span.style for span in line.spans]
    assert "md_bold" in styles
    assert "md_italic" in styles
    assert "md_code" in styles
    assert "md_link" in styles


def test_nested_inline_styles_combine():
    line = render_markdown("**bold _italic_**", 80)[0]
    assert line.text == "bold italic"
    assert "md_bold|md_italic" in [span.style for span in line.spans]


def test_wrap_consumes_separator_and_preserves_styles():
    rows = render_markdown("alpha **beta gamma** delta", 14)
    assert [row.text for row in rows] == ["alpha beta", "gamma delta"]
    assert all(not row.text.startswith(" ") for row in rows)
    assert any(span.style == "md_bold" for row in rows for span in row.spans)


def test_lists_quotes_tasks_and_rules():
    lines = render_markdown("- first\n1. second\n- [x] done\n> quoted\n---", 80)
    assert lines[0].prefix == "• "
    assert lines[1].prefix == "1. "
    assert lines[2].prefix == "☑ "
    assert lines[3].prefix == "▌ "
    assert lines[4].text.startswith("─")
    assert lines[4].spans[0].style == "md_rule"


def test_fenced_code_preserves_indentation_and_unterminated_fence():
    lines = render_markdown("```py\n  indented\nplain\n```", 80)
    assert [line.text for line in lines] == ["  indented", "plain"]
    assert all(line.prefix == "  " and line.spans == () for line in lines)

    unterminated = render_markdown("```\nabc", 80)
    assert [line.text for line in unterminated] == ["abc"]


def test_code_block_syntax_highlighting():
    lines = render_markdown("```python\ndef greet():\n    return 'hi'  # note\n```", 80)
    assert [line.text for line in lines] == ["def greet():", "    return 'hi'  # note"]
    first = {lines[0].text[s.start:s.end]: s.style for s in lines[0].spans}
    assert first["def greet"] == "syn_function"
    second = {lines[1].text[s.start:s.end]: s.style for s in lines[1].spans}
    assert second["'hi'"] == "syn_string"
    assert second["# note"] == "syn_comment"


def test_code_block_unknown_language_uses_generic():
    lines = render_markdown("```\nx = 1  # note\n```", 80)
    spans = {lines[0].text[s.start:s.end]: s.style for s in lines[0].spans}
    assert spans["1"] == "syn_number"
    assert spans["# note"] == "syn_comment"


def test_code_block_diff_highlighting():
    lines = render_markdown("```diff\n+added\n-removed\n@@ meta @@\n```", 80)
    styles = [s.style for line in lines for s in line.spans]
    assert styles == ["syn_added", "syn_removed", "syn_diff_meta"]


def test_task_marker_styles():
    lines = render_markdown("- [x] done\n- [ ] open", 80)
    assert lines[0].prefix == "☑ "
    assert lines[0].prefix_style == "md_task_done"
    assert lines[1].prefix == "☐ "
    assert lines[1].prefix_style == "md_task_open"


def test_ordered_list_marker_style():
    lines = render_markdown("1. first\n2. second\n- bullet", 80)
    assert lines[0].prefix_style == "md_olist"
    assert lines[1].prefix_style == "md_olist"
    assert lines[2].prefix_style == "md_bullet"


def test_plain_text_and_escapes_are_readable():
    lines = render_markdown("a\\*b and snake_case ANSWER_QUEUED_SECOND", 80)
    assert lines[0].text == "a*b and snake_case ANSWER_QUEUED_SECOND"
    assert all(not span.style for span in lines[0].spans)


def test_nested_list_markers_keep_source_indentation():
    sample = (
        "2. In maybe_plot():\n"
        "   - Add check at the start: if not args.plot: return\n"
        "   - Remove show = args.plot or gui_available() line\n"
        "3. In main():\n"
        "   - Add check before calling maybe_plot(): if args.plot:"
    )
    lines = render_markdown(sample, 80)
    assert [line.prefix for line in lines] == [
        "2. ",
        "   • ",
        "   • ",
        "3. ",
        "   • ",
    ]
    assert [line.text for line in lines] == [
        "In maybe_plot():",
        "Add check at the start: if not args.plot: return",
        "Remove show = args.plot or gui_available() line",
        "In main():",
        "Add check before calling maybe_plot(): if args.plot:",
    ]


def test_indented_continuation_keeps_list_indentation():
    lines = render_markdown("2. In maybe_plot():\n   continued explanation", 80)
    assert [line.prefix for line in lines] == ["2. ", "   "]
    assert lines[1].text == "continued explanation"


def test_deep_indentation_is_clamped_to_terminal_width():
    lines = render_markdown("1. parent\n" + " " * 200 + "- child", 20)
    assert len(lines[1].prefix) == 19
    assert "".join(line.text for line in lines[1:]) == "child"


def test_simple_table_renders_borders_and_preserves_inline_styles():
    sample = (
        "| Name | Value |\n"
        "| :--- | ---: |\n"
        "| alpha | 1 |\n"
        "| **bold** | `a|b` |\n"
    )
    lines = render_markdown(sample, 80)

    assert [line.text for line in lines[:2]] == [
        "│ Name  │ Value │",
        "├───────┼───────┤",
    ]
    assert lines[2].text == "│ alpha │     1 │"
    assert "bold" in lines[3].text
    assert "a|b" in lines[3].text
    assert any(span.style == "md_table_border" for line in lines for span in line.spans)
    assert any(span.style == "md_table_header" for line in lines[:1] for span in line.spans)


def test_table_allows_missing_outer_pipes_and_alignment_markers():
    sample = "Left | Center | Right\n:--- | :---: | ---:\na | b | c"
    lines = render_markdown(sample, 80)

    assert len(lines) == 3
    assert lines[1].text.startswith("├")
    assert "│ a" in lines[2].text
    assert "│   b    │" in lines[2].text
    assert "│     c │" in lines[2].text


def test_table_does_not_split_escaped_or_coded_pipes():
    sample = "Cell | Other\n--- | ---\na \\| b | `c|d`"
    lines = render_markdown(sample, 80)

    assert "a | b" in lines[2].text
    assert "c|d" in lines[2].text


def test_table_truncates_for_narrow_width_and_reveals_on_widen():
    long = "averylongvaluethatneedstruncationwhentheterminalisnarrow"
    sample = f"| Item | Detail |\n|---|---|\n| x | {long} |"

    narrow = render_markdown(sample, 40)[-1].text
    wide = render_markdown(sample, 120)[-1].text

    assert "…" in narrow
    assert long not in narrow
    assert long in wide
    assert "…" not in wide


def test_plain_pipe_lines_are_not_tables():
    lines = render_markdown("a | b\nnot a table", 80)

    assert len(lines) == 1
    assert lines[0].text == "a | b not a table"


def test_many_column_table_never_exceeds_narrow_width():
    header = "| " + " | ".join(f"c{i}" for i in range(10)) + " |"
    delimiter = "| " + " | ".join("---" for _ in range(10)) + " |"
    body = "| " + " | ".join(str(i) for i in range(10)) + " |"
    sample = "\n".join([header, delimiter, body])

    for width in (5, 10, 15, 21):
        lines = render_markdown(sample, width)
        assert lines
        assert all(len(line.text) <= width for line in lines), (width, [line.text for line in lines])

    narrow = render_markdown(sample, 15)
    assert any("3 more" in line.text for line in narrow)
