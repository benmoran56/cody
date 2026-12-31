from cody.ui.highlight import Token, highlight_line


def _pairs(line: str, lang: str) -> list[tuple[str, str]]:
    return [(line[tok.start:tok.end], tok.style) for tok in highlight_line(line, lang)]


def test_python_keywords_strings_comments():
    styles = dict(_pairs("value = greet('hi')  # greet the user", "python"))
    assert styles["'hi'"] == "syn_string"
    assert styles["# greet the user"] == "syn_comment"


def test_python_def_and_function_names():
    # opencode system theme: ``def`` + its function name render as functions.
    styles = dict(_pairs("def greet(name):", "python"))
    assert styles["def greet"] == "syn_function"


def test_python_builtins():
    styles = dict(_pairs("flag = True or None", "python"))
    assert styles["True"] == "syn_builtin"
    assert styles["None"] == "syn_builtin"


def test_python_calls_stay_uncolored():
    # opencode leaves function *calls* at the default foreground; only the
    # string argument gets a token.
    styles = [style for _text, style in _pairs("greet('hi')", "python")]
    assert styles == ["syn_string"]


def test_python_keyword_word_boundaries():
    # "main" must not highlight the "in" inside it.
    styles = dict(_pairs("main = 1", "python"))
    assert "in" not in styles
    assert styles["1"] == "syn_number"


def test_python_decorator_and_fstring():
    styles = dict(_pairs("@staticmethod def f(x=f\"v\"):", "python"))
    assert styles["@staticmethod"] == "syn_keyword"
    assert styles["f\"v\""] == "syn_string"


def test_bash_tokens():
    styles = dict(_pairs('if [ -f "$HOME/x" ]; then echo $PATH; fi  # done', "bash"))
    assert styles["if"] == "syn_keyword"
    assert styles["fi"] == "syn_keyword"
    assert styles["$PATH"] == "syn_variable"
    assert styles['"$HOME/x"'] == "syn_string"
    assert styles["# done"] == "syn_comment"


def test_json_tokens():
    styles = dict(_pairs('{"name": "cody", "n": 42, "ok": true}', "json"))
    assert styles['"name"'] == "syn_string"
    assert styles["42"] == "syn_number"
    assert styles["true"] == "syn_boolean"


def test_diff_tokens():
    assert _pairs("+added", "diff") == [("+added", "syn_added")]
    assert _pairs("-removed", "diff") == [("-removed", "syn_removed")]
    assert _pairs("@@ -1,4 +1,4 @@", "diff") == [("@@ -1,4 +1,4 @@", "syn_diff_meta")]
    assert _pairs("+++ b/file.py", "diff") == [("+++ b/file.py", "syn_diff_meta")]
    assert _pairs(" context line", "diff") == []
    assert _pairs("", "diff") == []


def test_generic_fallback():
    styles = dict(_pairs("x = 1  # note", ""))
    assert styles["1"] == "syn_number"
    assert styles["# note"] == "syn_comment"


def test_language_aliases():
    assert dict(_pairs("def f(): pass", "py"))["def f"] == "syn_function"
    assert dict(_pairs("if true; then fi", "sh"))["if"] == "syn_keyword"
    assert _pairs("+x", "patch") == [("+x", "syn_added")]


def test_unclosed_constructs_do_not_crash():
    assert highlight_line("unclosed \"quote", "python") == []
    assert highlight_line("# comment only", "python") == [
        Token(0, 14, "syn_comment")
    ]