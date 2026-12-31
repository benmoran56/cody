from pathlib import Path

import pytest

from cody.runtime.cancel import AgentCancelled, CancelToken
from cody.tools import MAX_ASK_CHOICES, ToolRegistry


def test_ask_user_returns_answer(tmp_path: Path):
    seen: list[tuple[str, list[str] | None]] = []

    def ask(question: str, choices: list[str] | None = None) -> str:
        seen.append((question, choices))
        return "blue\nfast"

    out = ToolRegistry(tmp_path, mode="plan", ask_user=ask).dispatch(
        "ask_user", {"question": "Pick a color and a speed"}
    )

    assert seen == [("Pick a color and a speed", None)]
    assert out == "User answer: blue\nfast"


def test_ask_user_forwards_normalized_choices(tmp_path: Path):
    seen: list[list[str] | None] = []

    def ask(question: str, choices: list[str] | None = None) -> str:
        seen.append(choices)
        return (choices or [""])[0]

    out = ToolRegistry(tmp_path, mode="plan", ask_user=ask).dispatch(
        "ask_user", {"question": "Pick one", "choices": ["  One  ", "Two", "One"]}
    )

    assert seen == [["One", "Two"]]
    assert out == "User answer: One"


def test_ask_user_without_callback_is_an_error(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="plan")
    out = reg.dispatch("ask_user", {"question": "Pick one"})
    assert "not available in this UI" in out


def test_ask_user_handles_skip_and_empty_answer(tmp_path: Path):
    skipped = ToolRegistry(tmp_path, mode="plan", ask_user=lambda _q, _c=None: None).dispatch(
        "ask_user", {"question": "Pick one"}
    )
    empty = ToolRegistry(tmp_path, mode="plan", ask_user=lambda _q, _c=None: "  \n ").dispatch(
        "ask_user", {"question": "Pick one"}
    )
    skipped_with_choices = ToolRegistry(
        tmp_path, mode="plan", ask_user=lambda _q, _c=None: None
    ).dispatch("ask_user", {"question": "Pick one", "choices": ["A", "B"]})

    assert skipped == "User did not provide an answer."
    assert empty == "User provided an empty answer."
    assert skipped_with_choices == "User did not provide an answer."


def test_ask_user_rejects_empty_or_non_string_question(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="plan", ask_user=lambda _q, _c=None: "yes")
    assert "non-empty string" in reg.dispatch("ask_user", {"question": "   "})
    assert "must be a string" in reg.dispatch("ask_user", {"question": 42})


@pytest.mark.parametrize("choices", [
    "A,B",
    [],
    ["A", ""],
    ["A", 2],
    [f"Choice {i}" for i in range(MAX_ASK_CHOICES + 1)],
])
def test_ask_user_rejects_invalid_choices(tmp_path: Path, choices):
    reg = ToolRegistry(tmp_path, mode="plan", ask_user=lambda _q, _c=None: "yes")
    out = reg.dispatch("ask_user", {"question": "Pick one", "choices": choices})
    assert out.startswith("Error: invalid arguments for ask_user: choices")


def test_ask_user_honors_cancellation(tmp_path: Path):
    token = CancelToken()
    token.cancel()
    reg = ToolRegistry(tmp_path, mode="plan", ask_user=lambda _q, _c=None: "yes")
    reg.cancel_token = token

    with pytest.raises(AgentCancelled):
        reg.dispatch("ask_user", {"question": "Pick one"})


def test_ask_user_is_hidden_in_build_mode(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="build", ask_user=lambda _q, _c=None: "yes")
    out = reg.dispatch("ask_user", {"question": "Pick one"})
    assert "not available in BUILD mode" in out


def test_ask_user_is_not_advertised_without_ui_callback(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="plan")
    names = [spec["function"]["name"] for spec in reg.specs()]
    assert "ask_user" not in names

    reg.ask_user = lambda _q, _c=None: "yes"
    names = [spec["function"]["name"] for spec in reg.specs()]
    assert "ask_user" in names


def test_ask_user_schema_advertises_choices(tmp_path: Path):
    reg = ToolRegistry(tmp_path, mode="plan", ask_user=lambda _q, _c=None: "yes")
    spec = next(s["function"] for s in reg.specs() if s["function"]["name"] == "ask_user")
    choices = spec["parameters"]["properties"]["choices"]

    assert choices["type"] == "array"
    assert choices["minItems"] == 1
    assert choices["maxItems"] == MAX_ASK_CHOICES
