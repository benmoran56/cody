"""Shared test double for Session-level unit tests.

Note: during the test-suite reorganisation the canonical FakeUI moved to
tests/conftest.py (it is a superset of this one — it also tracks mode/status/
tool_strip state). This narrower variant stays where it is for now; migrating
callers is part of the later split batches, not the groundwork.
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