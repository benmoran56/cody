"""Tiny stdlib syntax highlighter for fenced code blocks in the TUI.

``highlight_line`` tokenizes one source line into (start, end, style) spans
using abstract style names that the TUI maps to curses attributes. Tokenizers
are deliberately conservative: a line that merely looks like code is never
worse than plain text, and the source text is never modified. Multi-line
constructs (e.g. Python triple-quoted strings) are highlighted on their
opening line only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Token:
    start: int
    end: int
    style: str


_TOKENIZER = Callable[[str], "list[Token]"]


def _scan(line: str, patterns: list[tuple[re.Pattern, str]]) -> list[Token]:
    """Left-to-right anchored scan; the first pattern matching at a position wins."""
    tokens: list[Token] = []
    pos = 0
    size = len(line)
    while pos < size:
        for pattern, style in patterns:
            match = pattern.match(line, pos)
            if match is not None and match.end() > pos:
                tokens.append(Token(pos, match.end(), style))
                pos = match.end()
                break
        else:
            pos += 1
    return tokens


def _alternation(words: tuple[str, ...]) -> str:
    # Longest first: regex alternation picks the first match, not the longest.
    return "|".join(sorted(words, key=len, reverse=True))


_PY_KEYWORDS = (
    "and", "as", "assert", "async", "await", "break",
    "case", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
    "match", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
)

# opencode system theme: builtins render red (constant.builtin), and the
# ``def`` keyword plus its function name render as functions (blue). Calls
# stay uncolored, matching opencode's function.call scope.
_PY_BUILTINS = ("False", "None", "True")

_BASH_KEYWORDS = (
    "case", "do", "done", "elif", "else", "esac", "export", "fi", "for",
    "function", "if", "in", "local", "readonly", "return", "select", "then",
    "until", "while",
)

_PYTHON: list[tuple[re.Pattern, str]] = [
    (re.compile(r'"""[^"]*"""'), "syn_string"),
    (re.compile(r"'''[^']*'''"), "syn_string"),
    (re.compile(r'(?:[fFrRbB]{1,2})?"[^"\n]*"'), "syn_string"),
    (re.compile(r"(?:[fFrRbB]{1,2})?'[^'\n]*'"), "syn_string"),
    (re.compile(r"#[^\n]*"), "syn_comment"),
    (re.compile(r"@[A-Za-z_][A-Za-z0-9_]*"), "syn_keyword"),
    (re.compile(r"\bdef\s+[A-Za-z_][A-Za-z0-9_]*"), "syn_function"),
    (re.compile(r"\bdef\b"), "syn_function"),
    (re.compile(rf"\b(?:{_alternation(_PY_BUILTINS)})\b"), "syn_builtin"),
    (re.compile(rf"\b(?:{_alternation(_PY_KEYWORDS)})\b"), "syn_keyword"),
    (re.compile(r"\b0[xX][0-9a-fA-F_]+\b"), "syn_number"),
    (re.compile(r"\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?\b"), "syn_number"),
]

_BASH: list[tuple[re.Pattern, str]] = [
    (re.compile(r"#[^\n]*"), "syn_comment"),
    (re.compile(r'"[^"\n]*"'), "syn_string"),
    (re.compile(r"'[^'\n]*'"), "syn_string"),
    (re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}"), "syn_variable"),
    (re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*"), "syn_variable"),
    (re.compile(rf"\b(?:{_alternation(_BASH_KEYWORDS)})\b"), "syn_keyword"),
    (re.compile(r"\b\d+\b"), "syn_number"),
]

_JSON: list[tuple[re.Pattern, str]] = [
    (re.compile(r'"[^"\n]*"'), "syn_string"),
    # opencode maps the boolean scope to the number color (yellow).
    (re.compile(r"\b(?:true|false|null)\b"), "syn_boolean"),
    (re.compile(r"-?\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?"), "syn_number"),
]

# Conservative fallback for unknown/empty languages: only constructs that are
# unambiguous across languages, so mis-highlighting stays unlikely.
_GENERIC: list[tuple[re.Pattern, str]] = [
    (re.compile(r"//[^\n]*|#[^\n]*"), "syn_comment"),
    (re.compile(r"/\*[^*]*\*/"), "syn_comment"),
    (re.compile(r'"[^"\n]*"'), "syn_string"),
    (re.compile(r"'[^'\n]*'"), "syn_string"),
    (re.compile(r"\b\d[\d_]*(?:\.\d+)?\b"), "syn_number"),
]


def _python_tokens(line: str) -> list[Token]:
    return _scan(line, _PYTHON)


def _bash_tokens(line: str) -> list[Token]:
    return _scan(line, _BASH)


def _json_tokens(line: str) -> list[Token]:
    return _scan(line, _JSON)


def _generic_tokens(line: str) -> list[Token]:
    return _scan(line, _GENERIC)


def _diff_tokens(line: str) -> list[Token]:
    if not line:
        return []
    if (
        line.startswith("@@")
        or line.startswith("diff ")
        or line.startswith("index ")
        or line.startswith("+++ ")
        or line.startswith("--- ")
        or line.startswith("new file mode")
        or line.startswith("deleted file mode")
        or line.startswith("rename ")
        or line.startswith("similarity ")
        or line.startswith("Binary ")
    ):
        return [Token(0, len(line), "syn_diff_meta")]
    if line.startswith("+"):
        return [Token(0, len(line), "syn_added")]
    if line.startswith("-"):
        return [Token(0, len(line), "syn_removed")]
    return []


_LANGUAGES: dict[str, _TOKENIZER] = {
    "python": _python_tokens,
    "bash": _bash_tokens,
    "json": _json_tokens,
    "diff": _diff_tokens,
}

_ALIASES = {
    "py": "python",
    "python2": "python",
    "python3": "python",
    "sh": "bash",
    "zsh": "bash",
    "shell": "bash",
    "console": "bash",
    "patch": "diff",
}


def highlight_line(line: str, lang: str = "") -> list[Token]:
    """Tokenize one code line into styled spans for ``lang``.

    Unknown or empty languages fall back to a conservative generic tokenizer.
    Token spans never overlap and never rewrite the source text.
    """
    key = (lang or "").strip().lower()
    key = _ALIASES.get(key, key)
    tokenizer = _LANGUAGES.get(key, _generic_tokens)
    try:
        return tokenizer(line)
    except Exception:
        return []