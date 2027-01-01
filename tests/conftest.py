"""Shared pytest fixtures and test doubles for the Cody test suite.

The ``FakeUI`` here is the canonical Session-level UI test double. It is a
superset of the old ``tests/fake_ui.py`` double (it also records ``set_mode``
and ``set_status`` calls), so Session tests that only need the older surface
still work unchanged.

Single-use fakes (curses stand-ins, scripted LLM stubs) deliberately stay
next to the tests that use them — they differ enough per test that a shared
base class would be more ceremony than savings.
"""

from collections import deque
from types import SimpleNamespace


class FakeUI:
    """Minimal UI test double for Session-level unit tests."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.state = SimpleNamespace(
            verbose_tools=verbose,
            pending_prompts=deque(),
            lines=[],
            model="",
            ctx_used=0,
            ctx_limit=0,
            ctx_estimated=True,
            tok_s=0.0,
            mode="plan",
            status="Ready",
            session_title="New session",
            session_id="",
            tool_strip=[],
        )
        self.events = []
        self.infos = []
        self.errors = []
        self.confirm_result = False
        self.modes = []
        self.statuses = []

    def emit(self, event):
        self.events.append(event)

    def confirm(self, prompt):
        return self.confirm_result

    def pick_model(self, models, current):
        return None

    def pick_option(self, title, options, current=0):
        return None

    def prompt_text(self, prompt, initial=""):
        return None

    def ask_user(self, question, choices=None):
        return None

    def show_help(self, lines, title="Help"):
        pass

    def info(self, message):
        self.infos.append(str(message))

    def error(self, message):
        self.errors.append(str(message))

    def set_mode(self, mode):
        self.modes.append(mode)

    def set_status(self, status):
        self.statuses.append(status)

    def set_input_history(self, history):
        pass


import pytest


@pytest.fixture
def fake_ui():
    """A fresh FakeUI for tests that want it injected as a fixture."""
    return FakeUI()