from __future__ import annotations

import concurrent.futures
import curses
import itertools
import os
import queue
import signal
import sys
import threading
import textwrap
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import __version__
from ..runtime.cancel import AgentCancelled, CancelToken
from .base import UIEvent
from .markdown import STYLE_SEP, StyledSpan, render_markdown


SOMETHING_ELSE = "Something else..."
_LINE_IDS = itertools.count(1)

# Context-usage bar: braille cells (8 sub-levels each) with a dim
# middle-dot track for empty cells. The ramp fills by vertical slice:
# the left column fills bottom-to-top, then the right column, so each
# step adds exactly one dot (positions 1→2→3→4→5→6→7→8) and
# partial cells read as clean vertical strips.
_BRAILLE_RAMP = "⠀⠁⠃⠇⠏⠟⠿⡿⣿"
_TRACK_CHAR = "·"


def _context_bar(pct: float, cells: int) -> str:
    """Braille fill bar for a 0-100 percentage: fill bright, track dim."""
    cells = max(0, int(cells))
    total = cells * 8
    filled = int(round(max(0.0, min(100.0, pct)) / 100.0 * total))
    out = []
    for i in range(cells):
        s = min(8, max(0, filled - i * 8))
        out.append(_BRAILLE_RAMP[s] if s else _TRACK_CHAR)
    return "".join(out)


@dataclass
class Line:
    text: str
    role: str = "info"  # info,user,assistant,tool,tool_ok,tool_error,error,status
    box: bool = False
    markdown: bool = False
    uid: int = field(default_factory=lambda: next(_LINE_IDS))
    rev: int = 0


@dataclass
class ToolStripItem:
    name: str
    status: str = "running"  # running, ok, error
    detail: str = ""
    call_id: str = ""


# Modality glyphs shown right of model names (title bar, models modal):
# 📝 memo for text, 📷 camera for image, 🎤 microphone for audio,
# 🎬 clapper for video.
MODALITY_GLYPHS: dict[str, str] = {"text": "📝", "image": "📷", "audio": "🎤", "video": "🎬"}


def modality_icons(modalities: set[str] | None) -> str:
    """Render modality glyphs in a stable order, e.g. ' 📝 📷'."""
    if not modalities:
        return ""
    glyphs = [MODALITY_GLYPHS[m] for m in ("text", "image", "audio", "video") if m in modalities and m in MODALITY_GLYPHS]
    return (" " + " ".join(glyphs)) if glyphs else ""


@dataclass
class _WrappedRow:
    text: str
    start: int  # source index in the logical line where this row begins
    end: int  # source index where the next row begins (includes dropped separator)


@dataclass
class _OutputRow:
    text: str
    role: str
    prefix: str = ""
    spans: tuple[StyledSpan, ...] = ()
    md_prefix: str = ""
    md_prefix_style: str = ""


@dataclass
class _State:
    lines: list[Line] = field(default_factory=list)
    input_buf: str = ""
    cursor: int = 0
    status: str = "Ready"
    model: str = ""
    base_url: str = ""
    cwd: str = ""
    mode: str = "plan"
    session_title: str = "New session"
    session_id: str = ""
    scroll: int = 0  # lines from bottom
    verbose_tools: bool = False
    running: bool = False
    quit: bool = False
    modal: dict[str, Any] | None = None
    tick: int = 0
    pending_prompts: deque[str] = field(default_factory=deque)
    active_run_id: int = 0
    run_counter: int = 0
    cancel_token: CancelToken | None = None
    esc_armed_at: float | None = None
    pending_clear: bool = False
    ctx_used: int = 0
    ctx_limit: int = 0
    ctx_estimated: bool = True
    tok_s: float = 0.0
    operation: str = "idle"
    thinking_step: int = 0
    modalities: set[str] = field(default_factory=set)
    input_history: list[str] = field(default_factory=list)
    history_index: int | None = None
    history_saved_input: str = ""
    tool_strip: list[ToolStripItem] = field(default_factory=list)
    tool_scroll: int = 0  # items from newest (0 = bottom/newest)
    # Run totals for the Tools strip header. The strip itself is capped at the
    # newest 20 items (display window), so the header counter reads these
    # totals instead of summing the window — otherwise it saturates at 20 on
    # long runs. Reset per run alongside the strip.
    tool_ok_total: int = 0
    tool_err_total: int = 0
    reasoning: str = ""
    reasoning_step: int = 0


from ..commands import busy_blocked, classify_command, completion_names

SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
# Tool-strip details are stored nearly in full and only truncated to the
# visible width at draw time, so a wider terminal (or a resize) reveals more
# of a tool's detail without rewriting stored state. The cap just bounds
# memory for pathological arguments.
MAX_TOOL_DETAIL_CHARS = 2000
CONFIRM_OPTIONS = ("Yes", "No")
ESCAPE_DELAY_MS = 25

# Bracketed paste: when enabled, the terminal wraps pasted content in the
# markers below so the TUI can insert it verbatim instead of dispatching each
# newline as a key (which would submit the input at the first line).
BRACKETED_PASTE_ENABLE = "\x1b[?2004h"
BRACKETED_PASTE_DISABLE = "\x1b[?2004l"
PASTE_END_SUFFIX = "[201~"  # follows the ESC that opens the paste-end marker


class TuiUI:
    def __init__(self, *, model: str, base_url: str, cwd: str, verbose: bool = False):
        self.state = _State(model=model, base_url=base_url, cwd=str(cwd), verbose_tools=verbose)
        self.events: queue.Queue[UIEvent | None] = queue.Queue()
        self.styles: dict[str, int] = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="cody")
        self.agent_future: concurrent.futures.Future[Any] | None = None
        self._handler: Callable[[str, "TuiUI", int, Any], bool] | None = None
        self._clear_handler: Callable[[], None] | None = None
        self._modal_lock = threading.Lock()
        self._pending_modal_queues: dict[queue.Queue[Any], Any] = {}
        self._tool_box_rect: tuple[int, int, int, int] | None = None
        self._ask_box_rect: tuple[int, int, int, int] | None = None
        self._output_box_rect: tuple[int, int, int, int] | None = None
        self._tool_visible_rows: int = 0
        self._last_mouse_xy: tuple[int, int] | None = None
        # Ctrl-C (SIGINT) lands here and is consumed by _poll_key().
        self._sigint_pending: bool = False
        # Per-line wrapped rows, keyed by Line.uid. Rebuilt/pruned every draw
        # so lines dropped by the transcript cap cannot be retained.
        self._line_render_cache: dict[int, tuple[int, int, list["_OutputRow"]]] = {}
        self._needs_redraw = True
        self._last_anim_draw = 0.0

    # UI protocol - called from worker threads
    def emit(self, event: UIEvent) -> None:
        self.events.put(event)
        self._needs_redraw = True

    def _await_modal(self, event: UIEvent, cancelled_value: Any) -> Any:
        q: queue.Queue[Any] = queue.Queue()
        with self._modal_lock:
            self._pending_modal_queues[q] = cancelled_value
        self.events.put(UIEvent(event.type, {**event.data, "response_q": q}))
        try:
            return q.get()
        finally:
            with self._modal_lock:
                self._pending_modal_queues.pop(q, None)

    def _release_pending_modals(self) -> None:
        with self._modal_lock:
            pending = list(self._pending_modal_queues.items())
            self._pending_modal_queues.clear()
        for q, value in pending:
            try:
                q.put(value)
            except Exception:
                pass
        if self.state.modal is not None:
            self.state.modal = None

    def confirm(self, prompt: str) -> bool:
        return bool(self._await_modal(UIEvent("modal", {"kind": "confirm", "prompt": prompt}), False))

    def prompt_text(self, prompt: str, initial: str = "") -> str | None:
        value = self._await_modal(
            UIEvent("modal", {"kind": "prompt", "prompt": prompt, "value": initial, "cursor": len(initial)}),
            None,
        )
        return str(value) if value is not None else None

    def ask_user(self, question: str, choices: list[str] | None = None) -> str | None:
        value = self._await_modal(
            UIEvent("modal", {
                "kind": "ask",
                "title": "Ask user",
                "question": str(question),
                "choices": list(choices) if choices else [],
                "value": "",
                "cursor": 0,
                "question_top": 0,
                "selected": 0,
                "choice_top": 0,
                "text_mode": not bool(choices),
            }),
            None,
        )
        return str(value) if value is not None else None

    def pick_model(self, models: list[str], current: str) -> str | None:
        icons = {m: modality_icons(self.state.modalities) if m == current else "" for m in models}
        value = self._await_modal(UIEvent("modal", {"kind": "models", "models": models, "current": current, "icons": icons}), None)
        return str(value) if value is not None else None

    def pick_option(self, title: str, options: list[str], current: int = 0) -> int | None:
        value = self._await_modal(UIEvent("modal", {"kind": "options", "title": title, "options": options, "selected": current}), None)
        return int(value) if isinstance(value, int) else None

    def show_help(self, lines: list[str], title: str = "Help") -> None:
        # Non-blocking: handle_input may run on the UI thread, so we must not wait.
        self.events.put(UIEvent("modal", {"kind": "help", "title": title, "lines": list(lines), "view_top": 0, "response_q": None}))

    def info(self, message: str) -> None:
        self.emit(UIEvent("info", {"message": message}))

    def error(self, message: str) -> None:
        self.emit(UIEvent("error", {"message": message}))

    def run(self, handler: Callable[[str, "TuiUI", int, Any], bool]) -> int:
        try:
            # Fallback for curses builds without set_escdelay(); ncurses reads
            # ESCDELAY during initialization. Avoid overriding a user-provided value.
            if not hasattr(curses, "set_escdelay"):
                os.environ.setdefault("ESCDELAY", str(ESCAPE_DELAY_MS))
            return curses.wrapper(lambda stdscr: self._main(stdscr, handler))
        except KeyboardInterrupt:
            return 130
        except curses.error as e:
            print(f"TUI error: {e}", file=sys.stderr)
            return 1
        finally:
            try:
                if self.state.cancel_token is not None and self.state.running:
                    self.state.cancel_token.cancel()
            except Exception:
                pass
            self._restore_sigint_handler()
            # Unblock worker threads waiting on a confirmation/prompt modal.
            self._release_pending_modals()
            # Give an active worker a brief chance to finish before the session is saved.
            self._wait_for_active_worker(timeout=1.0)
            try:
                sys.stdout.write("\x1b[?1000l\x1b[?1006l" + BRACKETED_PASTE_DISABLE)
                sys.stdout.flush()
            except Exception:
                pass
            self.executor.shutdown(wait=False, cancel_futures=True)

    def _init_colors(self) -> None:
        self.has_colors = False
        keys = [
            "header", "header_dim", "header_badge", "status_ready", "status_running", "status_error",
            "user", "assistant", "assistant_stream", "tool", "tool_ok", "tool_error",
            "error", "info", "prompt", "prompt_dim", "modal", "modal_border",
            "modal_selected", "separator", "gutter_user", "gutter_assistant", "gutter_tool", "gutter_err",
            "input_box", "input_border", "output_box", "output_border",
            "user_box_border", "user_box_body", "thinking", "thinking_box",
            "ask", "ask_answer",
            "md_h1", "md_h2", "md_h3", "md_bold", "md_italic", "md_code",
            "md_code_block", "md_quote", "md_bullet", "md_olist", "md_link",
            "md_rule", "md_task_done", "md_task_open", "md_table_border",
            "md_table_header", "syn_keyword", "syn_string", "syn_number",
            "syn_comment", "syn_variable", "syn_function", "syn_builtin",
            "syn_boolean", "syn_added", "syn_removed", "syn_diff_meta",
        ]
        self.styles = {k: curses.A_NORMAL for k in keys}
        if not curses.has_colors():
            self.styles["header"] = curses.A_REVERSE | curses.A_BOLD
            self.styles["header_dim"] = curses.A_REVERSE
            self.styles["header_badge"] = curses.A_REVERSE | curses.A_BOLD
            self.styles["status_ready"] = curses.A_DIM
            self.styles["status_running"] = curses.A_BOLD
            self.styles["status_error"] = curses.A_BOLD
            self.styles["modal_border"] = curses.A_BOLD
            self.styles["modal_selected"] = curses.A_REVERSE | curses.A_BOLD
            self.styles["user"] = curses.A_BOLD
            self.styles["assistant"] = curses.A_NORMAL
            self.styles["error"] = curses.A_BOLD
            self.styles["prompt"] = curses.A_BOLD
            self.styles["input_border"] = curses.A_BOLD
            self.styles["output_border"] = curses.A_DIM
            self.styles["user_box_border"] = curses.A_BOLD
            self.styles["user_box_body"] = curses.A_NORMAL
            self.styles["thinking"] = curses.A_DIM
            self.styles["thinking_box"] = curses.A_NORMAL
            self.styles["ask"] = curses.A_BOLD
            self.styles["ask_answer"] = curses.A_NORMAL
            self.styles["md_h1"] = curses.A_BOLD
            self.styles["md_h2"] = curses.A_BOLD
            self.styles["md_h3"] = curses.A_BOLD
            self.styles["md_bold"] = curses.A_BOLD
            self.styles["md_italic"] = curses.A_UNDERLINE
            self.styles["md_code"] = curses.A_UNDERLINE | curses.A_BOLD
            self.styles["md_code_block"] = curses.A_NORMAL
            self.styles["md_quote"] = curses.A_NORMAL
            self.styles["md_bullet"] = curses.A_BOLD
            self.styles["md_link"] = curses.A_UNDERLINE
            self.styles["md_rule"] = curses.A_NORMAL
            self.styles["md_task_done"] = curses.A_BOLD
            self.styles["md_task_open"] = curses.A_BOLD
            self.styles["md_olist"] = curses.A_BOLD
            self.styles["md_table_border"] = curses.A_NORMAL
            self.styles["md_table_header"] = curses.A_BOLD
            self.styles["syn_keyword"] = curses.A_BOLD
            self.styles["syn_variable"] = curses.A_BOLD
            self.styles["syn_added"] = curses.A_BOLD
            self.styles["syn_removed"] = curses.A_BOLD
            self.styles["syn_diff_meta"] = curses.A_BOLD
            self.styles["diff_meta"] = curses.A_BOLD
            self.styles["diff_add"] = curses.A_NORMAL
            self.styles["diff_del"] = curses.A_NORMAL
            self.styles["diff_ctx"] = curses.A_DIM
            self.styles["diff_gap"] = curses.A_DIM
            self.styles["syn_comment"] = curses.A_DIM
            self.styles["syn_function"] = curses.A_BOLD
            self.styles["syn_builtin"] = curses.A_BOLD
            self.styles["syn_boolean"] = curses.A_NORMAL
            return
        try:
            curses.start_color()
            try:
                curses.use_default_colors()
            except curses.error:
                pass
            bg = -1
            pairs = {
                1: (curses.COLOR_CYAN, bg),
                2: (curses.COLOR_GREEN, bg),
                3: (curses.COLOR_YELLOW, bg),
                4: (curses.COLOR_RED, bg),
                5: (curses.COLOR_MAGENTA, bg),
                6: (curses.COLOR_WHITE, bg),
                7: (curses.COLOR_CYAN, bg),
                8: (curses.COLOR_BLACK, curses.COLOR_CYAN),
                9: (curses.COLOR_CYAN, bg),
                10: (curses.COLOR_BLACK, curses.COLOR_GREEN),
                11: (curses.COLOR_WHITE, bg),
                12: (curses.COLOR_BLACK, curses.COLOR_RED),
                # Blue for opencode-style function names / list items; bold blue
                # reads as bright blue since plain COLOR_BLUE renders dark.
                13: (curses.COLOR_BLUE, bg),
            }
            for pid, (fg, b) in pairs.items():
                try:
                    curses.init_pair(pid, fg, b)
                except curses.error:
                    pass
            self.has_colors = True
            self.styles["header"] = curses.color_pair(6) | curses.A_BOLD
            self.styles["header_dim"] = curses.color_pair(7)
            self.styles["header_badge_plan"] = curses.color_pair(10) | curses.A_BOLD
            self.styles["header_badge_build"] = curses.color_pair(12) | curses.A_BOLD
            self.styles["header_badge"] = self.styles["header_badge_plan"]
            self.styles["status_ready"] = curses.color_pair(7)
            self.styles["status_running"] = curses.color_pair(3) | curses.A_BOLD
            self.styles["status_error"] = curses.color_pair(4) | curses.A_BOLD
            self.styles["user"] = curses.color_pair(6)
            self.styles["assistant"] = curses.color_pair(6)
            self.styles["assistant_stream"] = curses.color_pair(6) | curses.A_DIM
            self.styles["tool"] = curses.color_pair(5) | curses.A_DIM
            self.styles["tool_ok"] = curses.color_pair(2) | curses.A_DIM
            self.styles["tool_error"] = curses.color_pair(4) | curses.A_DIM
            self.styles["error"] = curses.color_pair(4) | curses.A_BOLD
            self.styles["info"] = curses.color_pair(7)
            self.styles["prompt"] = curses.color_pair(2) | curses.A_BOLD
            self.styles["prompt_dim"] = curses.color_pair(7)
            self.styles["modal"] = curses.color_pair(6)
            self.styles["modal_border"] = curses.color_pair(9) | curses.A_DIM
            self.styles["modal_selected"] = curses.color_pair(8) | curses.A_BOLD
            self.styles["separator"] = curses.color_pair(7)
            self.styles["gutter_user"] = curses.color_pair(1) | curses.A_BOLD
            self.styles["gutter_assistant"] = curses.color_pair(2) | curses.A_BOLD
            self.styles["gutter_tool"] = curses.color_pair(5) | curses.A_DIM
            self.styles["gutter_err"] = curses.color_pair(4) | curses.A_BOLD
            self.styles["input_box"] = curses.A_NORMAL
            self.styles["input_border"] = curses.color_pair(2) | curses.A_DIM
            self.styles["output_box"] = curses.A_NORMAL
            self.styles["output_border"] = curses.color_pair(7) | curses.A_DIM
            self.styles["user_box_border"] = curses.color_pair(2) | curses.A_DIM
            self.styles["user_box_body"] = curses.color_pair(6)
            self.styles["thinking"] = curses.color_pair(6) | curses.A_DIM
            self.styles["thinking_box"] = curses.A_NORMAL
            self.styles["ask"] = curses.color_pair(3) | curses.A_BOLD
            self.styles["ask_answer"] = curses.color_pair(2)
            # opencode system theme: headings are fg bold (uncolored), emphasis
            # yellow, inline code green text, blockquote yellow, list items blue.
            self.styles["md_h1"] = curses.A_BOLD
            self.styles["md_h2"] = curses.A_BOLD
            self.styles["md_h3"] = curses.A_BOLD
            self.styles["md_bold"] = curses.A_BOLD
            self.styles["md_italic"] = curses.color_pair(3)
            self.styles["md_code"] = curses.color_pair(2)
            self.styles["md_code_block"] = curses.A_NORMAL
            self.styles["md_quote"] = curses.color_pair(3)
            self.styles["md_bullet"] = curses.color_pair(13)
            self.styles["md_olist"] = curses.color_pair(1)
            self.styles["md_link"] = curses.color_pair(7) | curses.A_UNDERLINE
            self.styles["md_rule"] = curses.color_pair(6)
            self.styles["md_task_done"] = curses.color_pair(2) | curses.A_BOLD
            self.styles["md_task_open"] = curses.color_pair(3)
            self.styles["md_table_border"] = curses.color_pair(7)
            self.styles["md_table_header"] = curses.color_pair(3) | curses.A_BOLD
            # Syntax highlighting for fenced code blocks (ui/highlight.py),
            # following opencode's system theme: magenta keywords, blue
            # functions, green strings, yellow numbers/booleans, gray comments,
            # uncolored variables, red builtins. No italics: terminals rarely
            # render them, so the effective look stays foreground-only.
            self.styles["syn_keyword"] = curses.color_pair(5)
            self.styles["syn_string"] = curses.color_pair(2)
            self.styles["syn_number"] = curses.color_pair(3)
            self.styles["syn_boolean"] = curses.color_pair(3)
            self.styles["syn_comment"] = curses.color_pair(6) | curses.A_DIM
            self.styles["syn_variable"] = curses.A_NORMAL
            self.styles["syn_function"] = curses.color_pair(13) | curses.A_BOLD
            self.styles["syn_builtin"] = curses.color_pair(4)
            self.styles["syn_added"] = curses.color_pair(2)
            self.styles["syn_removed"] = curses.color_pair(4)
            self.styles["syn_diff_meta"] = curses.color_pair(6)
            # Inline edit diffs (file_edit / apply_patch / file_write).
            self.styles["diff_meta"] = curses.color_pair(6) | curses.A_BOLD
            self.styles["diff_add"] = curses.color_pair(2)
            self.styles["diff_del"] = curses.color_pair(4)
            self.styles["diff_ctx"] = curses.color_pair(7) | curses.A_DIM
            self.styles["diff_gap"] = curses.color_pair(7) | curses.A_DIM
        except curses.error:
            self.has_colors = False

    @staticmethod
    def _terminal_size(stdscr: "curses._CursesWindow" | None = None) -> tuple[int, int]:
        """Return the real terminal size as (lines, columns)."""
        for fd in (0, 1, 2):
            try:
                size = os.get_terminal_size(fd)
                return max(1, int(size.lines)), max(1, int(size.columns))
            except (OSError, ValueError):
                continue
        if stdscr is not None:
            try:
                h, w = stdscr.getmaxyx()
                return max(1, int(h)), max(1, int(w))
            except Exception:
                pass
        return 24, 80

    def _configure_curses_input(self, stdscr: "curses._CursesWindow") -> None:
        try:
            curses.curs_set(1)
        except curses.error:
            pass
        stdscr.nodelay(True)
        stdscr.keypad(True)
        setter = getattr(curses, "set_escdelay", None)
        if setter is not None:
            try:
                setter(ESCAPE_DELAY_MS)
            except Exception:
                # Keep running with the default delay if the terminal/curses
                # implementation rejects the value.
                pass
        # Enable bracketed paste so multi-line pastes arrive wrapped in markers
        # (best-effort; terminals that reject it are unaffected).
        try:
            sys.stdout.write(BRACKETED_PASTE_ENABLE)
            sys.stdout.flush()
        except Exception:
            pass

    def _install_sigint_handler(self) -> None:
        """Route Ctrl-C through a flag instead of KeyboardInterrupt.

        ncurses leaves ISIG enabled, so Ctrl-C delivers SIGINT. The default
        handler raises KeyboardInterrupt, which only converts cleanly inside
        the get_wch() try/except — landing anywhere else (drawing, mouse
        handling) it propagates out of the event loop and exits the TUI.
        This handler instead sets a flag that _poll_key() turns into a
        "\x03" key, which the dispatch layer treats as a silent no-op
        (Ctrl-D is the only exit key).
        Restored by run()'s finally; the flag is only consumed in the main
        thread's loop.
        """
        self._sigint_pending = False
        try:
            self._prev_sigint_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._on_sigint)
        except (AttributeError, OSError, ValueError):
            self._prev_sigint_handler = None

    def _on_sigint(self, signum: int, frame: Any) -> None:
        self._sigint_pending = True

    def _restore_sigint_handler(self) -> None:
        prev = getattr(self, "_prev_sigint_handler", None)
        self._prev_sigint_handler = None
        if prev is None:
            return
        try:
            signal.signal(signal.SIGINT, prev)
        except (OSError, ValueError, TypeError):
            pass

    def _poll_key(self, stdscr: "curses._CursesWindow") -> Any:
        """Next input key; a pending Ctrl-C (SIGINT) becomes "\x03".

        The flag is checked before get_wch() so a SIGINT that landed during
        drawing or event handling is still routed through the normal key
        dispatch on the next loop iteration. The KeyboardInterrupt fallback
        covers installs where signal.signal() was unavailable.
        """
        if getattr(self, "_sigint_pending", False):
            self._sigint_pending = False
            return "\x03"
        try:
            return stdscr.get_wch()
        except curses.error:
            return None
        except KeyboardInterrupt:
            return "\x03"

    def _main(self, stdscr: "curses._CursesWindow", handler: Callable[[str, "TuiUI", int, Any], bool]) -> int:
        self._configure_curses_input(stdscr)
        self._stdscr = stdscr
        self._init_colors()
        self._init_mouse()
        self._install_sigint_handler()
        self._last_size = self._terminal_size(stdscr)

        while not self.state.quit:
            self.state.tick += 1
            if self._check_resize(stdscr):
                self._needs_redraw = True
            if self._drain_events():
                self._needs_redraw = True
            now = time.monotonic()
            if self._needs_redraw or (self.state.running and now - self._last_anim_draw >= 0.1):
                self._draw(stdscr)
                self._needs_redraw = False
                self._last_anim_draw = now
            key = self._poll_key(stdscr)

            if key is None:
                curses.napms(25)
                continue

            self._needs_redraw = True

            if key == curses.KEY_RESIZE:
                self._handle_resize(stdscr)
                continue

            # Handle raw mouse/alt escape sequences that curses may not parse.
            if key == "\x1b":
                # For the help modal, ESC closes immediately without reading
                # more bytes. _read_escape_sequence() sets nodelay and does an
                # extra read cycle, which adds a perceptible delay on close.
                if self.state.modal and self.state.modal.get("kind") == "help":
                    self._dispatch_key("\x1b", handler)
                    continue
                seq = self._read_escape_sequence(stdscr)
                if seq == "SCROLL_UP":
                    self._handle_wheel(True)
                    continue
                if seq == "SCROLL_DOWN":
                    self._handle_wheel(False)
                    continue
                if seq == "MOUSE":
                    continue
                if seq == "SHIFT_TAB":
                    self._dispatch_key(curses.KEY_BTAB, handler)
                    continue
                if seq == "ESC2":
                    # Two Esc bytes arrived together: treat both as plain Esc presses.
                    self._dispatch_key("\x1b", handler)
                    self._dispatch_key("\x1b", handler)
                    continue
                if seq == "ESC":
                    self._dispatch_key("\x1b", handler)
                    continue
                if seq == "NEWLINE":
                    modal_kind = self.state.modal.get("kind") if self.state.modal else None
                    if modal_kind == "prompt":
                        pass
                    elif modal_kind == "ask":
                        self._handle_modal_key("NEWLINE")
                    else:
                        self._insert_text("\n")
                    continue
                if seq == "PASTE_START":
                    # Insert the whole paste verbatim; pasted newlines must not
                    # be dispatched as keys (that would submit at the first line).
                    pasted = self._read_paste(stdscr)
                    self._insert_pasted(pasted)
                    continue
                if seq == "PASTE_END":
                    # Stray end marker outside a paste: ignore it.
                    continue
                # Unknown escape sequences are ignored; do not treat them as Esc.
                continue

            self._dispatch_key(key, handler)

        return 0

    def _check_resize(self, stdscr: "curses._CursesWindow" | None) -> bool:
        try:
            cur = self._terminal_size(stdscr)
            if getattr(self, "_last_size", None) == cur:
                return False
            self._last_size = cur
            th, tw = cur
            # Ensure curses internal state reflects the real terminal size.
            if hasattr(curses, "resizeterm"):
                curses.resizeterm(th, tw)
            elif hasattr(curses, "resize_term"):
                curses.resize_term(th, tw)
            try:
                curses.update_lines_cols()
            except Exception:
                pass
            if stdscr is not None:
                try:
                    stdscr.resize(th, tw)
                except curses.error:
                    pass
            # Do not erase/refresh here; the next _draw() renders the new frame.
            return True
        except Exception:
            return False

    def _handle_resize(self, stdscr: "curses._CursesWindow") -> None:
        self._check_resize(stdscr)

    def _init_mouse(self) -> None:
        self.mouse_enabled = False
        try:
            mask = 0
            for name in (
                "ALL_MOUSE_EVENTS",
                "REPORT_MOUSE_POSITION",
                "BUTTON4_PRESSED",
                "BUTTON5_PRESSED",
                "BUTTON4_RELEASED",
                "BUTTON5_RELEASED",
                "BUTTON4_CLICKED",
                "BUTTON5_CLICKED",
            ):
                mask |= int(getattr(curses, name, 0) or 0)
            if mask == 0:
                mask = int(getattr(curses, "ALL_MOUSE_EVENTS", 0) or 0)
            avail, _old = curses.mousemask(mask)
            self.mouse_enabled = bool(avail) or bool(mask)
            try:
                curses.mouseinterval(0)
            except Exception:
                pass
            try:
                sys.stdout.write("\x1b[?1000h\x1b[?1006h")
                sys.stdout.flush()
            except Exception:
                pass
        except Exception:
            self.mouse_enabled = False

    def _drain_events(self) -> bool:
        drained = False
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                return drained
            if ev is None:
                return drained
            self._apply_event(ev)
            drained = True

    def _apply_event(self, ev: UIEvent) -> None:
        t, d = ev.type, ev.data
        run_id = d.get("run_id")
        if isinstance(run_id, int) and run_id > 0 and run_id != self.state.active_run_id:
            # stale event from previous run
            if t in {"done", "cancelled"} and not self.state.running:
                self._maybe_start_next_prompt()
            return
        if t == "modal":
            kind = d["kind"]
            if kind == "confirm":
                self.state.modal = {
                    "kind": "confirm",
                    "prompt": d["prompt"],
                    "options": list(CONFIRM_OPTIONS),
                    "selected": CONFIRM_OPTIONS.index("No"),
                    "response_q": d["response_q"],
                }
            elif kind == "prompt":
                val = str(d.get("value", ""))
                self.state.modal = {"kind": "prompt", "title": "Input", "prompt": str(d.get("prompt", "Input")), "value": val, "cursor": int(d.get("cursor", len(val))), "response_q": d["response_q"]}
            elif kind == "ask":
                raw_choices = [str(c) for c in d.get("choices", [])]
                options = [*raw_choices, SOMETHING_ELSE] if raw_choices else []
                # Echo the question into the transcript so the Q&A stays visible
                # after the ask box closes (the strip box itself is transient).
                self._add_line(f"? {d.get('question', '')}", "ask")
                self.state.modal = {
                    "kind": "ask",
                    "title": str(d.get("title", "Ask user")),
                    "question": str(d.get("question", "")),
                    "choices": raw_choices,
                    "options": options,
                    "selected": 0,
                    "choice_top": 0,
                    "text_mode": bool(d.get("text_mode", not raw_choices)),
                    "value": "",
                    "cursor": 0,
                    "question_top": 0,
                    "question_rows": 0,
                    "response_q": d["response_q"],
                }
            elif kind == "models":
                models = list(d.get("models", []))
                current = d.get("current", "")
                sel = models.index(current) if current in models else 0
                self.state.modal = {"kind": "models", "title": "Models", "prompt": "Select model (Enter select, Esc cancel)", "models": models, "current": current, "selected": sel, "response_q": d["response_q"]}
            elif kind in {"options", "pick"}:
                options = list(d.get("options", []))
                sel = int(d.get("selected", 0))
                sel = max(0, min(sel, max(0, len(options) - 1)))
                title = str(d.get("title", "Options"))
                self.state.modal = {"kind": kind, "title": title, "prompt": str(d.get("prompt", title)), "options": options, "selected": sel, "response_q": d["response_q"]}
            elif kind == "help":
                self.state.modal = {"kind": "help", "title": str(d.get("title", "Help")), "lines": list(d.get("lines", [])), "view_top": int(d.get("view_top", 0)), "response_q": d.get("response_q")}
        elif t == "tool_call":
            # The assistant's commentary before a tool call is a distinct
            # generated text block. Finalize it before the next step streams so
            # later content starts on a new line instead of being concatenated.
            self._finish_assistant_stream()
            name = str(d.get("name", "tool"))
            arg_str = str(d.get("arguments", ""))
            call_id = str(d.get("id", ""))
            detail = arg_str if self.state.verbose_tools else self._tool_detail(name, arg_str)
            self._append_tool_item(ToolStripItem(name=name, status="running", detail=detail, call_id=call_id))
            if self.state.verbose_tools:
                msg = f"[tool] {name}" + (f" {arg_str}" if arg_str else "")
                self._add_line(msg.rstrip(), "tool")
            self.state.status = self._status_with_queue(f"Running {name}...")
            self._enter_operation("tool")
        elif t == "tool_result":
            name = str(d.get("name", "tool"))
            output = str(d.get("output", ""))
            call_id = str(d.get("id", ""))
            cancelled = any(line.strip() == "[cancelled]" for line in output.splitlines())
            ok = not output.startswith("Error:") and not cancelled
            matched = None
            for item in reversed(self.state.tool_strip):
                if item.status != "running":
                    continue
                if call_id and item.call_id == call_id:
                    matched = item
                    break
                if not call_id and item.name == name:
                    matched = item
                    break
            if matched is None and not call_id:
                for item in reversed(self.state.tool_strip):
                    if item.name == name and item.status == "running":
                        matched = item
                        break
            if matched is not None:
                matched.status = "ok" if ok else "error"
                if self.state.verbose_tools and output:
                    matched.detail = (matched.detail + " -> " if matched.detail else "") + output
            else:
                self._append_tool_item(ToolStripItem(name=name, status="ok" if ok else "error", detail=output if self.state.verbose_tools else "", call_id=call_id))
            # Count toward the run total regardless of whether the item is
            # still inside the capped display window.
            if ok:
                self.state.tool_ok_total += 1
            else:
                self.state.tool_err_total += 1
            if self.state.verbose_tools:
                self._add_line(f"[tool result:{name}] {output}", "tool_ok" if ok else "tool_error")
            self.state.status = self._status_with_queue("Ready")
        elif t == "assistant_delta":
            if self.state.cancel_token is not None and self.state.cancel_token.is_cancelled:
                return
            chunk = str(d.get("text", ""))
            if chunk:
                status = self.state.status.lower()
                compacting = status.startswith("compacting")
                if not compacting and (
                    status.startswith("thinking")
                    or status.startswith("processing")
                    or "▰" in status
                    or "▱" in status
                ):
                    self.state.thinking_step = 0
                    self.state.status = self._status_with_queue("Generating")
                if not compacting:
                    self._enter_operation("generating")
                self._append_assistant_delta(chunk)
        elif t == "assistant_stream_reset":
            while self.state.lines and self.state.lines[-1].role == "assistant_stream":
                self.state.lines.pop()
            self.state.thinking_step = 0
            # A reset restarts the rate meter; keep the operation but drop the
            # stale rate until the new stream produces a sample.
            self.state.tok_s = 0.0
        elif t == "reasoning_delta":
            if self.state.cancel_token is not None and self.state.cancel_token.is_cancelled:
                return
            chunk = str(d.get("text", ""))
            if chunk:
                self.state.reasoning = (self.state.reasoning + chunk)[-8000:]
        elif t == "tool_diff":
            diff = d.get("diff")
            if isinstance(diff, dict):
                self._add_diff_lines(diff)
        elif t == "reasoning_reset":
            self.state.reasoning = ""
        elif t == "assistant_message":
            text = str(d.get("text", "")).strip() or "(no text response)"
            self._finalize_assistant_message(text)
            self.state.running = False
            self.state.thinking_step = 0
            self.state.reasoning = ""
            self._enter_operation("idle")
            self.state.status = self._status_with_queue("Ready")
            self._finish_run_boundary()
        elif t == "status":
            msg = str(d.get("message", ""))
            lower = msg.lower()
            if lower.startswith("compacting"):
                self._enter_operation("compacting")
            elif lower.startswith("thinking"):
                self._enter_operation("thinking")
            elif lower.startswith("processing"):
                self._enter_operation("processing")
            elif lower.startswith("running "):
                self._enter_operation("tool")
            else:
                self._enter_operation("idle")
            step = d.get("step")
            if isinstance(step, int) and step > 0:
                # A new model turn clears the previous step's reasoning. Prompt
                # progress updates carry the same step and must not clear it.
                if "prompt_progress" not in d and step != self.state.reasoning_step:
                    self.state.reasoning = ""
                    self.state.reasoning_step = step
                self.state.thinking_step = step
            elif not lower.startswith(("thinking", "compacting", "prompt ")):
                self.state.thinking_step = 0
            self.state.status = self._status_with_queue(msg)
        elif t == "usage":
            used = d.get("context_used") or d.get("total_tokens") or d.get("prompt_tokens")
            if isinstance(used, (int, float)):
                self.state.ctx_used = int(used)
            limit = d.get("context_limit")
            if isinstance(limit, (int, float)) and limit > 0:
                self.state.ctx_limit = int(limit)
            # Only context-bearing usage events may clear the prefill estimate.
            # Rate-only events (e.g. during compaction) must leave ctx intact.
            if any(k in d for k in ("context_used", "total_tokens", "prompt_tokens")):
                self.state.ctx_estimated = bool(d.get("estimated", False))
            tok_s = d.get("tok_s")
            if isinstance(tok_s, (int, float)):
                self.state.tok_s = float(tok_s)
        elif t == "info":
            self._add_line(str(d.get("message", "")), "info")
        elif t == "error":
            self._add_line(f"error: {d.get('message', '')}", "error")
            self._enter_operation("idle")
            self.state.reasoning = ""
            if (not isinstance(run_id, int) or run_id <= 0) and self.state.running:
                self.state.status = self._status_with_queue("Error")
                return
            self.state.running = False
            self.state.thinking_step = 0
            self.state.status = self._status_with_queue("Error")
            self._finish_run_boundary()
        elif t == "cancelled":
            self.state.running = False
            self.state.thinking_step = 0
            self.state.reasoning = ""
            self._enter_operation("idle")
            # Three-part notice (stop / keep / now), Claude-Code-style: the
            # interrupt keeps completed work and, if a message was queued during
            # the run, the redirect proceeds automatically.
            queued = bool(self.state.pending_prompts)
            if queued:
                self._add_line(
                    "Stopped. Completed work is kept — running your queued message next.",
                    "info",
                )
            else:
                self._add_line(
                    "Stopped. Completed work is kept — type a message to continue.",
                    "info",
                )
            self.state.status = self._status_with_queue("Cancelled")
            self._finish_run_boundary()
        elif t == "done":
            self.state.running = False
            self.state.thinking_step = 0
            self.state.reasoning = ""
            self._enter_operation("idle")
            if "Cancelled" not in self.state.status and "Error" not in self.state.status:
                self.state.status = self._status_with_queue("Ready")
            self._finish_run_boundary()

    def _footer_status(self) -> str:
        """Return footer status text with animated dots while a run is active.

        ``Processing``, ``Thinking`` and ``Compacting`` animate dots
        (``prompt_progress`` is not emitted by every llama.cpp server, so
        tick-based dots keep them visibly alive). ``Generating`` is
        intentionally static: tokens are already streaming, so animated dots
        would make it look identical to prefill.
        """
        state_text = self.state.status
        if not self.state.running:
            return state_text
        core = state_text
        suffix = ""
        if " | " in core:
            core, tail = core.split(" | ", 1)
            suffix = " | " + tail
        label = next((name for name in ("Thinking", "Compacting", "Processing") if core.startswith(name)), None)
        if label is not None:
            if self.state.thinking_step > 0:
                dots = "." * (((self.state.thinking_step - 1) % 4) + 1)
            else:
                dots = "." * (((self.state.tick // 3) % 4) + 1)
            dot_slot = f"{dots:<4}"
            if "▰" in core or "▱" in core:
                _head, sep, rest = core.partition(" ")
                if sep:
                    return f"{label}{dot_slot} {rest}" + suffix
                return f"{label}{dot_slot}" + suffix
            return f"{core.rstrip('.')}{dots}" + suffix
        return state_text

    def _status_with_queue(self, status: str) -> str:
        # Re-derive the queue suffix from current state instead of trusting the
        # passed-in string: strip any previously baked-in queue segments so the
        # footer never shows a stale count (e.g. after /queue clear empties it).
        segments = [
            seg for seg in status.split(" | ")
            if not seg.startswith("queued: ") and seg != "clear pending"
        ]
        suffix = []
        n = len(self.state.pending_prompts)
        if n > 0:
            suffix.append(f"queued: {n}")
        if self.state.pending_clear:
            suffix.append("clear pending")
        segments.extend(suffix)
        return " | ".join(segments)

    def _format_context(self, budget: int | None = None) -> list[tuple[str, int]]:
        """Context-usage label as (text, attr-modifier) segments.

        `budget` is the max label width; rungs shrink until the label fits:
        bar 12 + counts + tok/s → bar 8 + counts → bar 4 + pct → pct only.
        """
        used = self.state.ctx_used
        limit = self.state.ctx_limit
        est = "~" if self.state.ctx_estimated else ""
        bold = curses.A_BOLD

        def fmt(n: int) -> str:
            # Binary scaling (÷1024) matches llama.cpp n_ctx naming:
            # 131072 tokens render as "128k", not "131.1k".
            if n >= 1024:
                s = f"{n/1024:.1f}"
                if s.endswith(".0"):
                    s = s[:-2]
                return f"{s}k"
            return str(n)
        rate = f"{self.state.tok_s:.1f} tok/s " if self.state.tok_s > 0 else ""

        def bar_segs(pct: float, cells: int) -> list[tuple[str, int]]:
            bar = _context_bar(pct, cells)
            fill = bar.rstrip(_TRACK_CHAR)
            segs: list[tuple[str, int]] = []
            if fill:
                segs.append((fill, bold))
            if len(fill) < len(bar):
                segs.append((bar[len(fill):], curses.A_DIM))
            return segs

        if used <= 0 and limit <= 0:
            segs = [(rate, bold), ("ctx ?", bold)]
        elif limit > 0:
            pct_f = (used / limit) * 100.0
            pct = int(pct_f) if used > 0 else 0
            counts = f"{est}{fmt(used)}/{fmt(limit)}"
            candidates = [
                [(rate, bold), ("ctx ", bold), *bar_segs(pct_f, 12), (f" {counts}", bold)],
                [("ctx ", bold), *bar_segs(pct_f, 8), (f" {counts}", bold)],
                [("ctx ", bold), *bar_segs(pct_f, 4), (f" {pct}%", bold)],
                [("ctx ", bold), (f"{pct}%", bold)],
            ]
            if budget is None:
                segs = candidates[0]
            else:
                segs = next(
                    (c for c in candidates if sum(len(t) for t, _ in c) <= budget),
                    candidates[-1],
                )
        else:
            segs = [(rate, bold), ("ctx ", bold), (f"{est}{fmt(used)}", bold)]
        return segs

    def _enter_operation(self, op: str) -> None:
        """Clear per-operation tok/s when the active operation changes.

        Throughput belongs to one operation (prompt processing, generation,
        compaction), so switching types resets the meter. Returning to idle
        keeps the last rate visible until the next operation starts.
        """
        if op != "idle" and self.state.operation != op:
            self.state.tok_s = 0.0
        self.state.operation = op

    def _add_line(self, text: str, role: str = "info") -> None:
        for raw in str(text).splitlines() or [""]:
            self.state.lines.append(Line(raw, role))
        if len(self.state.lines) > 2000:
            self.state.lines = self.state.lines[-2000:]

    def _add_markdown_line(self, text: str, role: str = "assistant") -> None:
        body = str(text)
        # Separate consecutive generated-text blocks with one blank row so
        # commentary around tool calls does not run together.
        if (
            body.strip()
            and self.state.lines
            and self.state.lines[-1].role == "assistant"
            and self.state.lines[-1].text.strip()
        ):
            self.state.lines.append(Line("", "assistant"))
        self.state.lines.append(Line(body, role, markdown=True))
        if len(self.state.lines) > 2000:
            self.state.lines = self.state.lines[-2000:]

    def _add_user_message(self, text: str) -> None:
        self.state.lines.append(Line(str(text), "user", box=True))
        if len(self.state.lines) > 2000:
            self.state.lines = self.state.lines[-2000:]

    def _add_diff_lines(self, diff: dict) -> None:
        """Render a tool diff (from an edit tool) as colored transcript lines.

        Layout mirrors current coding-agent conventions: a bold header with
        ``(+N −M)`` counts, then per-hunk gutter-signed lines with line numbers,
        and a dim ``...`` gap marker between distant changes.
        """
        path = str(diff.get("path", ""))
        added = int(diff.get("added", 0) or 0)
        removed = int(diff.get("removed", 0) or 0)
        self.state.lines.append(Line(f" {path} (+{added} −{removed})", "diff_meta"))
        for hunk in diff.get("hunks", []) or []:
            if hunk.get("gap_before"):
                self.state.lines.append(Line(" ...", "diff_gap"))
            for raw in hunk.get("lines", []) or []:
                text = str(raw)
                if text == "...":
                    self.state.lines.append(Line(" ...", "diff_gap"))
                    continue
                # Rendered rows look like "  12 |-old" / "  12 |+new" / "  12 | ctx";
                # the gutter sign sits just after the " | " separator.
                sep = text.find("|")
                sign = text[sep + 1] if sep >= 0 else text[:1]
                if sign == "+":
                    self.state.lines.append(Line(text, "diff_add"))
                elif sign == "-":
                    self.state.lines.append(Line(text, "diff_del"))
                else:
                    self.state.lines.append(Line(text, "diff_ctx"))
        if len(self.state.lines) > 2000:
            self.state.lines = self.state.lines[-2000:]

    def _append_tool_item(self, item: ToolStripItem) -> None:
        """Append a tool-strip line and follow it to the newest entry."""
        self.state.tool_strip.append(item)
        if len(self.state.tool_strip) > 20:
            self.state.tool_strip = self.state.tool_strip[-20:]
        self.state.tool_scroll = 0

    @staticmethod
    def _thinking_visible(operation: str, reasoning: str) -> bool:
        """Return True only once the thinking phase has reasoning text to show.

        The status line already owns the spinner/prefill graph, so the box stays
        hidden during prefill and appears when actual reasoning content lands.
        """
        return operation == "thinking" and bool(reasoning.strip())

    @staticmethod
    def _strip_heights(status_y: int, output_top: int, tool_count: int, thinking: bool, ask_desired: int = 0) -> tuple[int, int, int]:
        """Return (tools_height, thinking_height, ask_height) keeping >=4 rows for output.

        Tools is anchored above the status line; the transient Thinking box
        stacks above it and is dropped first when vertical space runs short.
        An open ask modal takes the Thinking slot and stays visible even when
        space runs short, since the run is blocked until the user answers. It
        never covers the transcript, though: the output box shrinks to at
        least 1 row instead of its usual 4-row guarantee when the ask box is
        open on a short terminal.
        """
        strip_budget = max(0, status_y - output_top - 4)
        tool_h = 0
        if tool_count and strip_budget >= 3:
            tool_h = min(5, max(3, tool_count + 2), strip_budget)
            if tool_h < 3:
                tool_h = 0
        thinking_h = 0
        if thinking:
            room = (status_y - tool_h) - output_top - 4
            if room >= 3:
                thinking_h = min(4, room)  # two reasoning rows + borders
        ask_h = 0
        if ask_desired:
            available = (status_y - tool_h) - output_top
            # Keep >=1 row for the output box so the ask strip can never paint
            # over the transcript. Three rows (borders + question) are the
            # floor; choices and the hint appear as space allows.
            ask_h = max(3, min(ask_desired, available - 1))
        return tool_h, thinking_h, ask_h

    @staticmethod
    def _tool_view(items: list[ToolStripItem], visible_rows: int, scroll: int) -> tuple[list[ToolStripItem], int]:
        """Return the visible tool items and a clamped scroll offset."""
        if visible_rows <= 0 or not items:
            return [], 0
        max_scroll = max(0, len(items) - visible_rows)
        scroll = max(0, min(int(scroll), max_scroll))
        end = len(items) - scroll
        start = max(0, end - visible_rows)
        return items[start:end], scroll

    @staticmethod
    def _reasoning_rows(text: str, width: int, limit: int) -> list[str]:
        """Return the newest wrapped reasoning rows (tail view)."""
        if limit <= 0 or not text.strip():
            return []
        width = max(1, width)
        # Only the tail can be visible; wrapping the whole buffer each frame is
        # wasteful for long reasoning streams.
        sample = text[-2000:]
        rows: list[str] = []
        for raw in sample.splitlines() or [""]:
            wrapped = textwrap.wrap(
                raw,
                width=width,
                replace_whitespace=False,
                drop_whitespace=False,
                break_long_words=True,
            )
            if wrapped:
                rows.extend(row.rstrip() for row in wrapped)
            else:
                rows.append("")
        return rows[-limit:]

    @staticmethod
    def _clip_detail(text: str) -> str:
        """Bound a stored tool-strip detail; visible-width truncation
        (with an ellipsis cue) happens at draw time instead."""
        if len(text) <= MAX_TOOL_DETAIL_CHARS:
            return text
        return text[:MAX_TOOL_DETAIL_CHARS] + "…"

    @staticmethod
    def _tool_detail(name: str, arg_str: str) -> str:
        if not arg_str:
            return ""
        try:
            import json
            args = json.loads(arg_str)
        except Exception:
            return TuiUI._clip_detail(arg_str)
        if not isinstance(args, dict):
            return TuiUI._clip_detail(str(args))
        if name == "subagent":
            # ``task``/``label`` are not in the generic key list below, so give
            # sub-agent calls a readable detail instead of an empty strip entry.
            label = " ".join(str(args.get("label") or "").split())
            task = " ".join(str(args.get("task") or "").split())
            mode = str(args.get("mode") or "").strip()
            body = f"{label} — {task}" if label and task else (label or task)
            if mode in ("plan", "build") and body:
                body += f" ({mode})"
            if not body:
                return ""
            return TuiUI._clip_detail(body)
        if name == "apply_patch":
            edits = args.get("edits")
            if isinstance(edits, list) and edits and isinstance(edits[0], dict):
                path = edits[0].get("path")
                if isinstance(path, str) and path.strip():
                    path = " ".join(path.strip().split())
                    label = f"{len(edits)} edit{'s' if len(edits) != 1 else ''}: {path}"
                    return TuiUI._clip_detail(label)
            return ""
        for key in ("path", "file", "pattern", "glob", "command", "query", "url", "session_id", "name", "question"):
            v = args.get(key)
            if isinstance(v, str) and v.strip():
                v = " ".join(v.strip().split())
                return TuiUI._clip_detail(v)
        return ""

    def _render_line_rows(self, line: Line, inner_w: int) -> list["_OutputRow"]:
        """Render one transcript line into wrapped output rows."""
        rows: list[_OutputRow] = []
        if getattr(line, "box", False) and line.role == "user":
            box_w = max(10, inner_w)
            content_w = max(1, box_w - 4)  # "│ " + " │"
            raw_lines = str(line.text).splitlines() or [""]
            chunks: list[str] = []
            for raw in raw_lines:
                chunks.extend(
                    textwrap.wrap(raw, width=content_w, replace_whitespace=False, drop_whitespace=False, break_long_words=True)
                    or [""]
                )
            title = " you "
            top_border = "╭" + title + "─" * max(0, box_w - len(title) - 2) + "╮"
            bot_border = "╰" + "─" * max(0, box_w - 2) + "╯"
            rows.append(_OutputRow(top_border[:box_w], "user_box_border"))
            for c in chunks:
                rows.append(_OutputRow(f"│ {c.ljust(content_w)} │"[:box_w], "user_box_body"))
            rows.append(_OutputRow(bot_border[:box_w], "user_box_border"))
            return rows

        prefix, body = self._format_line(line)
        body_w = max(1, inner_w - len(prefix))
        if getattr(line, "markdown", False):
            rendered = render_markdown(body, body_w)
            for i, rline in enumerate(rendered):
                rows.append(_OutputRow(
                    rline.text,
                    line.role,
                    prefix if i == 0 else " " * len(prefix),
                    rline.spans,
                    rline.prefix,
                    rline.prefix_style,
                ))
            return rows
        chunks = textwrap.wrap(body, width=body_w, replace_whitespace=False, drop_whitespace=False) or [""]
        for i, c in enumerate(chunks):
            rows.append(_OutputRow(c, line.role, prefix if i == 0 else " " * len(prefix)))
        return rows

    def _format_line(self, line: Line) -> tuple[str, str]:
        text = line.text
        role = line.role
        if role == "user":
            if text.startswith("you: "):
                text = text[5:]
            return "│ ", text
        if role in ("assistant", "assistant_stream"):
            if text.startswith("assistant: "):
                text = text[len("assistant: "):]
            return "", text
        if role in ("tool", "tool_ok", "tool_error"):
            return "· ", text
        if role == "error":
            return "! ", text
        if role == "status":
            return "~ ", text
        return "  ", text

    def _prefix_style(self, role: str) -> int:
        if role == "user":
            return self.styles.get("gutter_user", curses.A_BOLD)
        if role in ("assistant", "assistant_stream"):
            return self.styles.get("gutter_assistant", curses.A_BOLD)
        if role in ("tool", "tool_ok", "tool_error"):
            return self.styles.get("gutter_tool", curses.A_DIM)
        if role == "error":
            return self.styles.get("gutter_err", curses.A_BOLD)
        return self.styles.get("info", curses.A_DIM)

    def _append_assistant_delta(self, chunk: str) -> None:
        if not chunk:
            return
        # Ensure a stream line exists
        if not (self.state.lines and self.state.lines[-1].role == "assistant_stream"):
            self.state.lines.append(Line("", "assistant_stream"))
        parts = chunk.split("\n")
        for i, part in enumerate(parts):
            if i > 0:
                self.state.lines.append(Line("", "assistant_stream"))
            if part:
                self.state.lines[-1].text += part
                self.state.lines[-1].rev += 1
        if len(self.state.lines) > 2000:
            self.state.lines = self.state.lines[-2000:]

    def _finish_assistant_stream(self) -> None:
        """Turn the current streamed block into a finished assistant line."""
        if not (self.state.lines and self.state.lines[-1].role == "assistant_stream"):
            return
        parts: list[str] = []
        while self.state.lines and self.state.lines[-1].role == "assistant_stream":
            parts.append(self.state.lines.pop().text)
        text = "\n".join(reversed(parts)).strip()
        if text:
            self._add_markdown_line(text, "assistant")

    def _finalize_assistant_message(self, text: str) -> None:
        # Remove streamed lines for this assistant message and render final text cleanly.
        while self.state.lines and self.state.lines[-1].role == "assistant_stream":
            self.state.lines.pop()
        final = str(text).strip() or "(no text response)"
        self._add_markdown_line(final, "assistant")

    def _style_attr(self, style_spec: str, base: int = 0) -> int:
        # Curses color pairs cannot be OR-ed together: doing so produces a
        # different pair number, often an uninitialized black-on-black pair.
        # Strip the base pair first, then let the last styled span win.
        color_mask = getattr(curses, "A_COLOR", 0)
        attr = base & ~color_mask
        for key in str(style_spec).split(STYLE_SEP):
            if not key:
                continue
            style = self.styles.get(key, curses.A_NORMAL)
            if style & color_mask:
                attr &= ~color_mask
            attr |= style
        return attr

    def _draw_styled_text(
        self,
        stdscr: "curses._CursesWindow",
        row: int,
        x: int,
        text: str,
        spans: tuple[StyledSpan, ...],
        base_attr: int,
        limit: int,
    ) -> None:
        if limit <= 0:
            return
        end = min(len(text), limit)
        pos = 0
        for span in spans:
            if span.start >= end:
                break
            start = max(pos, span.start)
            stop = min(end, span.end)
            if stop <= start:
                continue
            if start > pos:
                stdscr.addnstr(row, x + pos, text[pos:start], start - pos, base_attr)
            stdscr.addnstr(row, x + start, text[start:stop], stop - start, self._style_attr(span.style, base_attr))
            pos = stop
        if pos < end:
            stdscr.addnstr(row, x + pos, text[pos:end], end - pos, base_attr)

    def _status_style(self) -> int:
        if self.state.status == "Error" or "Error" in self.state.status:
            return self.styles["status_error"]
        if (
            self.state.running
            or self.state.status.startswith("Running")
            or self.state.status.startswith("Thinking")
            or self.state.status.startswith("Processing")
        ):
            return self.styles["status_running"]
        return self.styles["status_ready"]

    def _draw(self, stdscr: "curses._CursesWindow") -> None:
        h, w = self._terminal_size(stdscr)
        stdscr.erase()
        if h < 10 or w < 30:
            self._tool_box_rect = None
            self._ask_box_rect = None
            self._output_box_rect = None
            self._tool_visible_rows = 0
            try:
                stdscr.addnstr(0, 0, "Terminal too small", max(0, w - 1))
            except curses.error:
                pass
            stdscr.refresh()
            return

        mode = self.state.mode.upper()
        model = self.state.model or "?"
        cwd = self.state.cwd
        project = os.path.basename(cwd.rstrip(os.sep)) or cwd_short if (cwd_short := (cwd if len(cwd) <= 28 else "…" + cwd[-27:])) else cwd

        # Header: left "cody vX.Y.Z MODE", center model, right project folder
        try:
            stdscr.addnstr(0, 0, " " * max(0, w - 1), max(0, w - 1), self.styles["header"])
            left_x = 1
            brand = f"cody v{__version__}"
            stdscr.addnstr(0, left_x, brand, max(0, w - 1 - left_x), self.styles["header"])
            badge = f" {mode} "
            badge_x = left_x + len(brand) + 1
            badge_style = self.styles.get("header_badge_build" if self.state.mode == "build" else "header_badge_plan", self.styles.get("header_badge", curses.A_REVERSE | curses.A_BOLD))
            stdscr.addnstr(0, badge_x, badge, max(0, w - 1 - badge_x), badge_style)
            left_end = badge_x + len(badge)

            right_text = f" {project} "
            rx = max(1, w - 1 - len(right_text))
            if rx > left_end + 1:
                stdscr.addnstr(0, rx, right_text, max(0, w - 1 - rx), self.styles["header_dim"])
            else:
                rx = w

            model_text = f" {model}{modality_icons(self.state.modalities)} "
            mx = max(left_end + 1, (w - len(model_text)) // 2)
            # Avoid overlap: prioritize left/right, truncate center
            max_model_w = max(0, rx - left_end - 2)
            if max_model_w >= 4:
                if len(model_text) > max_model_w:
                    model_text = " " + model_text.strip()[: max(1, max_model_w - 2)] + "… "
                    model_text = model_text[:max_model_w]
                mx = max(left_end + 1, min((w - len(model_text)) // 2, rx - len(model_text) - 1))
                if mx + len(model_text) < rx and mx >= left_end + 1:
                    stdscr.addnstr(0, mx, model_text, max(0, w - 1 - mx), self.styles["header_dim"])
        except curses.error:
            pass

        output_top = 1
        # Start with desired input size, then clamp to fit.
        desired_input_inner = self._input_box_inner_height(w)
        max_input_inner = max(1, min(8, h - 8))
        input_inner_h = max(1, min(desired_input_inner, max_input_inner))
        input_box_h = input_inner_h + 2
        status_y = h - input_box_h - 1
        if status_y <= output_top + 2:
            input_inner_h = 1
            input_box_h = 3
            status_y = h - input_box_h - 1

        # Layout: output box on top, optional thinking/tools strips, status line,
        # input box at bottom. Strips are anchored bottom-up so the Tools box
        # does not jump when the transient Thinking box appears or disappears.
        tool_items = self.state.tool_strip
        ask_modal = (
            self.state.modal
            if self.state.modal is not None and self.state.modal.get("kind") == "ask"
            else None
        )
        # An open ask modal takes the Thinking slot: the transcript must stay
        # readable above the box and the run is blocked until the user answers.
        ask_visible = ask_modal is not None
        thinking_visible = self._thinking_visible(self.state.operation, self.state.reasoning) and not ask_visible
        ask_inner_w = max(10, max(10, w - 2) - 4)
        ask_desired = self._ask_desired_height(ask_modal, ask_inner_w) if ask_visible else 0
        tool_box_h, thinking_box_h, ask_box_h = self._strip_heights(status_y, output_top, len(tool_items), thinking_visible, ask_desired)
        tool_top = status_y - tool_box_h
        ask_top = tool_top - ask_box_h if ask_box_h else tool_top
        thinking_top = tool_top - thinking_box_h
        if tool_box_h >= 3:
            self._tool_box_rect = (1, tool_top, max(10, w - 2), tool_box_h)
        else:
            self._tool_box_rect = None
            self._tool_visible_rows = 0

        strip_top = ask_top if ask_box_h else thinking_top
        output_h = max(1, strip_top - output_top)
        output_x = 1
        output_w = max(10, w - 2)
        self._output_box_rect = (output_x, output_top, output_w, output_h)
        output_border = self.styles.get("output_border", self.styles.get("separator", curses.A_DIM))
        output_bg = self.styles.get("output_box", curses.A_NORMAL)

        try:
            for yy in range(output_top, output_top + output_h):
                stdscr.addnstr(yy, output_x, " " * output_w, output_w, output_bg)
            self._draw_box(stdscr, output_top, output_x, output_h, output_w, output_border, label=" Output ")
        except curses.error:
            pass

        # Transcript inside output box
        inner_top = output_top + 1
        inner_h = max(1, output_h - 2)
        inner_x = output_x + 2
        inner_w = max(10, output_w - 4)
        wrapped: list[_OutputRow] = []
        cache: dict[int, tuple[int, int, list[_OutputRow]]] = {}
        for line in self.state.lines:
            entry = self._line_render_cache.get(line.uid)
            if entry is not None and entry[0] == line.rev and entry[1] == inner_w:
                rows = entry[2]
            else:
                rows = self._render_line_rows(line, inner_w)
            cache[line.uid] = (line.rev, inner_w, rows)
            wrapped.extend(rows)
        self._line_render_cache = cache
        max_scroll = max(0, len(wrapped) - inner_h)
        self.state.scroll = min(max(0, self.state.scroll), max_scroll)
        end = len(wrapped) - self.state.scroll
        start = max(0, end - inner_h)
        view = wrapped[start:end]
        for i, row in enumerate(view):
            try:
                screen_row = inner_top + i
                role = row.role
                p_attr = self._prefix_style(role) | output_bg
                t_attr = self.styles.get(role, curses.A_NORMAL) | output_bg
                if role == "user_box_body" and len(row.text) >= 2 and row.text.startswith("│") and row.text.endswith("│"):
                    border_attr = self.styles.get("user_box_border", curses.A_DIM) | output_bg
                    stdscr.addnstr(screen_row, inner_x, "│", 1, border_attr)
                    middle = row.text[1:-1]
                    stdscr.addnstr(screen_row, inner_x + 1, middle, max(0, inner_w - 2), t_attr)
                    if inner_w - 1 >= 0:
                        stdscr.addnstr(screen_row, inner_x + inner_w - 1, "│", 1, border_attr)
                    continue
                x = inner_x
                if row.prefix:
                    stdscr.addnstr(screen_row, x, row.prefix, max(0, inner_w), p_attr)
                    x += len(row.prefix)
                if row.md_prefix:
                    md_attr = self._style_attr(row.md_prefix_style, p_attr) if row.md_prefix_style else p_attr
                    stdscr.addnstr(screen_row, x, row.md_prefix, max(0, inner_w - (x - inner_x)), md_attr)
                    x += len(row.md_prefix)
                self._draw_styled_text(
                    stdscr,
                    screen_row,
                    x,
                    row.text,
                    row.spans,
                    t_attr,
                    max(0, inner_w - (x - inner_x)),
                )
            except curses.error:
                pass

        # Thinking strip: transient, shown only once reasoning text has streamed.
        if thinking_visible and thinking_box_h >= 3:
            think_x = output_x
            think_w = output_w
            think_border = self.styles.get("output_border", self.styles.get("separator", curses.A_DIM))
            think_bg = self.styles.get("thinking_box", self.styles.get("output_box", curses.A_NORMAL))
            step = self.state.reasoning_step or self.state.thinking_step
            think_right = f" step {step} " if step > 0 else " "
            try:
                for yy in range(thinking_top, thinking_top + thinking_box_h):
                    stdscr.addnstr(yy, think_x, " " * think_w, think_w, think_bg)
                self._draw_box(stdscr, thinking_top, think_x, thinking_box_h, think_w, think_border, label=" Thinking ", label_right=think_right)
                inner_y = thinking_top + 1
                inner_h = max(1, thinking_box_h - 2)
                inner_x = think_x + 2
                inner_w = max(10, think_w - 4)
                think_attr = self.styles.get("thinking", curses.A_DIM) | think_bg
                rows = self._reasoning_rows(self.state.reasoning, inner_w, inner_h)
                for i, row in enumerate(rows):
                    stdscr.addnstr(inner_y + i, inner_x, row[:inner_w].ljust(inner_w), inner_w, think_attr)
            except curses.error:
                pass

        # Tools strip (Option A)
        if tool_items and tool_box_h >= 3:
            tool_x = output_x
            tool_w = output_w
            tool_border = self.styles.get("output_border", self.styles.get("separator", curses.A_DIM))
            tool_bg = self.styles.get("output_box", curses.A_NORMAL)
            ok_n = self.state.tool_ok_total
            err_n = self.state.tool_err_total
            run_n = sum(1 for i in self.state.tool_strip if i.status == "running")
            right = f" {ok_n} ok"
            if err_n:
                right += f" {err_n} err"
            if run_n:
                right += f" {run_n} run"
            right += " "
            try:
                for yy in range(tool_top, tool_top + tool_box_h):
                    stdscr.addnstr(yy, tool_x, " " * tool_w, tool_w, tool_bg)
                self._draw_box(stdscr, tool_top, tool_x, tool_box_h, tool_w, tool_border, label=" Tools ", label_right=right)
                inner_ty = tool_top + 1
                inner_th = max(1, tool_box_h - 2)
                inner_tx = tool_x + 2
                inner_tw = max(10, tool_w - 4)
                visible_items, self.state.tool_scroll = self._tool_view(tool_items, inner_th, self.state.tool_scroll)
                self._tool_visible_rows = inner_th
                self._tool_box_rect = (tool_x, tool_top, tool_w, tool_box_h)
                for i, item in enumerate(visible_items):
                    mark = SPINNER[self.state.tick % len(SPINNER)] if item.status == "running" else ("✓" if item.status == "ok" else "✗")
                    detail = f"  {item.detail}" if item.detail else ""
                    line = f"{mark} {item.name}{detail}"
                    # Truncate to the *current* inner width with an ellipsis
                    # cue; the stored detail is untouched, so a resize
                    # reveals more on the next frame.
                    if len(line) > inner_tw:
                        line = line[: inner_tw - 1] + "…"
                    attr = self.styles.get("tool_error" if item.status == "error" else ("tool_ok" if item.status == "ok" else "tool"), curses.A_DIM) | tool_bg
                    stdscr.addnstr(inner_ty + i, inner_tx, line.ljust(inner_tw), inner_tw, attr)
            except curses.error:
                pass

        # Status/footer
        spinner = SPINNER[self.state.tick % len(SPINNER)] if self.state.running else ""
        state_text = self._footer_status()
        if spinner:
            state_text = f"{spinner} {state_text}"
        hints = "esc esc cancel" if self.state.running else ""
        status_left = f" {state_text} "
        status_right = f" {hints} " if hints else ""
        pad_s = max(0, w - len(status_left) - len(status_right))
        status_line = (status_left + (" " * pad_s) + status_right)[: max(0, w - 1)]
        try:
            stdscr.addnstr(status_y, 0, status_line.ljust(max(0, w - 1)), max(0, w - 1), self._status_style())
        except curses.error:
            pass

        # Input box
        input_top = status_y + 1
        input_x = 1
        input_w = max(10, w - 2)
        in_border = self.styles.get("input_border", self.styles.get("modal_border", curses.A_DIM))
        in_bg = self.styles.get("input_box", curses.A_NORMAL)
        try:
            for yy in range(input_top, min(h, input_top + input_box_h)):
                stdscr.addnstr(yy, input_x, " " * input_w, input_w, in_bg)
            ctx_segs: list[tuple[str, int]] = [
                (" ", 0), *self._format_context(max(0, input_w - 6)), (" ", 0),
            ]
            self._draw_box(stdscr, input_top, input_x, input_box_h, input_w, in_border, label=" Input ", label_right=ctx_segs)
        except curses.error:
            pass

        self._draw_input_box(stdscr, input_top, input_x, input_box_h, input_w, in_bg)

        # Ask strip: drawn after the input box so its text-mode cursor placement
        # wins (the ask box is never centered over the transcript).
        if ask_visible and ask_box_h >= 3:
            self._ask_box_rect = (output_x, ask_top, output_w, ask_box_h)
            self._draw_ask_box(stdscr, ask_modal, ask_top, output_x, output_w, ask_box_h)
        else:
            self._ask_box_rect = None

        if self.state.modal:
            self._draw_modal(stdscr)

        stdscr.refresh()


    @staticmethod
    def _wrap_input_line(line: str, width: int) -> list[_WrappedRow]:
        """Greedy word-wrap one logical line; separator whitespace is consumed."""
        width = max(1, width)
        if not line:
            return [_WrappedRow("", 0, 0)]
        rows: list[_WrappedRow] = []
        pos = 0
        size = len(line)
        while pos < size:
            end = min(pos + width, size)
            if end < size:
                # Look one character past the width so a separator at the
                # boundary breaks before the overflow instead of after it.
                scan_end = min(end + 1, size)
                cut = -1
                for i in range(scan_end - 1, pos - 1, -1):
                    if line[i].isspace():
                        cut = i
                        break
                if cut > pos:
                    next_pos = cut + 1
                    while next_pos < size and line[next_pos].isspace():
                        next_pos += 1
                    rows.append(_WrappedRow(line[pos:cut], pos, next_pos))
                    pos = next_pos
                    continue
            rows.append(_WrappedRow(line[pos:end], pos, end))
            pos = end
        return rows

    @classmethod
    def _wrap_text_rows(cls, text: str, width: int) -> list[_WrappedRow]:
        """Wrap multiline text into rows that keep absolute source offsets."""
        width = max(1, width)
        logical_lines = text.split("\n") or [""]
        rows: list[_WrappedRow] = []
        abs_pos = 0
        for li, logical in enumerate(logical_lines):
            for row in cls._wrap_input_line(logical, width):
                rows.append(_WrappedRow(row.text, abs_pos + row.start, abs_pos + row.end))
            abs_pos += len(logical)
            if li < len(logical_lines) - 1:
                abs_pos += 1
        return rows

    @staticmethod
    def _cursor_vertical(text: str, cursor: int, direction: int) -> int:
        cursor = max(0, min(cursor, len(text)))
        lines = text.split("\n")
        pos = 0
        cur_line = 0
        cur_col = 0
        for i, ln in enumerate(lines):
            end = pos + len(ln)
            if cursor <= end:
                cur_line = i
                cur_col = cursor - pos
                break
            pos = end + 1
        else:
            cur_line = len(lines) - 1
            cur_col = len(lines[-1]) if lines else 0
        target = cur_line + direction
        if target < 0 or target >= len(lines):
            return cursor
        new_pos = sum(len(ln) + 1 for ln in lines[:target])
        return new_pos + min(cur_col, len(lines[target]))

    @staticmethod
    def _cursor_line_start(text: str, cursor: int) -> int:
        idx = text.rfind("\n", 0, max(0, min(cursor, len(text))))
        return 0 if idx < 0 else idx + 1

    @staticmethod
    def _cursor_line_end(text: str, cursor: int) -> int:
        cursor = max(0, min(cursor, len(text)))
        idx = text.find("\n", cursor)
        return len(text) if idx < 0 else idx

    def _input_box_inner_height(self, w: int) -> int:
        # Multiline input: grow with wrapped rows up to 5 lines.
        avail = max(1, w - 8)  # box padding + two-column prompt gutter
        lines = self.state.input_buf.split("\n") or [""]
        wrapped = sum(len(self._wrap_input_line(line, avail)) for line in lines)
        return max(1, min(5, wrapped))

    def _draw_input_box(self, stdscr: "curses._CursesWindow", box_y: int, box_x: int, box_h: int, box_w: int, bg: int) -> None:
        prompt = "❯ " if not self.state.running else "… "
        inner_w = max(1, box_w - 4)
        inner_h = max(1, box_h - 2)
        prefix_len = 2
        avail = max(1, inner_w - prefix_len)
        text = self.state.input_buf

        logical_lines = text.split("\n")
        rows: list[_WrappedRow] = []
        abs_pos = 0
        for li, logical in enumerate(logical_lines):
            for row in self._wrap_input_line(logical, avail):
                rows.append(_WrappedRow(row.text, abs_pos + row.start, abs_pos + row.end))
            abs_pos += len(logical)
            if li < len(logical_lines) - 1:
                abs_pos += 1

        cur_row = 0
        cur_col = prefix_len
        cursor_placed = False
        for ri, row in enumerate(rows):
            if row.start <= self.state.cursor < row.end:
                cur_row = ri
                cur_col = prefix_len + min(self.state.cursor - row.start, len(row.text))
                cursor_placed = True
                break
            if self.state.cursor == row.end and (
                ri == len(rows) - 1 or rows[ri + 1].start != row.end
            ):
                cur_row = ri
                cur_col = prefix_len + len(row.text)
                cursor_placed = True
                break
        if not cursor_placed and rows:
            cur_row = len(rows) - 1
            cur_col = prefix_len + len(rows[-1].text)

        top = 0
        if cur_row >= inner_h:
            top = cur_row - inner_h + 1
        top = max(0, min(top, max(0, len(rows) - inner_h)))

        for i in range(inner_h):
            di = top + i
            row_y = box_y + 1 + i
            pfx = prompt if di == 0 else "  "
            line_text = rows[di].text if di < len(rows) else ""
            text_avail = max(0, inner_w - len(pfx))
            try:
                stdscr.addnstr(row_y, box_x + 2, pfx, min(len(pfx), inner_w), self.styles["prompt"] | bg)
                stdscr.addnstr(row_y, box_x + 2 + len(pfx), line_text.ljust(text_avail), text_avail, bg)
            except curses.error:
                pass

        if not text and not self.state.running:
            hint = "Ask anything... (Enter send, Alt+Enter newline)"
            hint_offset = 2
            avail_hint = max(0, inner_w - len(prompt) - hint_offset)
            if len(hint) <= avail_hint:
                try:
                    stdscr.addnstr(box_y + 1, box_x + 2 + len(prompt) + hint_offset, hint, avail_hint, self.styles["prompt_dim"] | bg)
                except curses.error:
                    pass

        try:
            cy = box_y + 1 + (cur_row - top)
            cx = box_x + 2 + cur_col
            if box_y + 1 <= cy < box_y + 1 + inner_h:
                stdscr.move(cy, min(box_x + box_w - 2, max(box_x + 2, cx)))
        except curses.error:
            pass

    def _insert_text(self, s: str) -> None:
        self.state.input_buf = self.state.input_buf[: self.state.cursor] + s + self.state.input_buf[self.state.cursor :]
        self.state.cursor += len(s)
        self.state.history_index = None

    def _read_paste(self, stdscr: "curses._CursesWindow") -> str:
        """Read bracketed paste content up to and consuming the end marker.

        The paste-start marker (ESC[200~) has already been consumed by
        _read_escape_sequence. Reads characters until the paste-end marker
        (ESC[201~) is found and returns the pasted text verbatim (newlines
        included). If the end marker never arrives, returns what was read.
        """
        content: list[str] = []
        pending_esc = False
        marker = ""
        misses = 0
        found_end = False
        while True:
            try:
                ch = stdscr.get_wch()
            except curses.error:
                ch = None
            if ch is None:
                misses += 1
                if misses > 3:
                    break
                curses.napms(5)
                continue
            misses = 0
            ch = ch if isinstance(ch, str) else ""
            if pending_esc:
                marker += ch
                if PASTE_END_SUFFIX.startswith(marker):
                    if marker == PASTE_END_SUFFIX:
                        found_end = True
                        break
                    continue
                content.append("\x1b" + marker)
                pending_esc = False
                marker = ""
                continue
            if ch == "\x1b":
                pending_esc = True
                marker = ""
                continue
            content.append(ch)
        # Only flush a partial ESC sequence if we gave up without finding the
        # end marker; a successfully consumed end marker must not be appended.
        if not found_end and pending_esc and marker:
            content.append("\x1b" + marker)
        return "".join(content)

    def _insert_pasted(self, text: str) -> None:
        """Insert pasted text verbatim at the cursor.

        Pasted newlines become real newlines in the buffer (the renderer
        already wraps them) and do not submit the input. Text-editing modals
        (prompt, ask in text mode) accept the paste; selection modals ignore it.
        """
        if not text:
            return
        modal = self.state.modal
        if modal is None:
            self._insert_text(text)
            return
        kind = modal.get("kind")
        if kind == "prompt" or (kind == "ask" and modal.get("text_mode")):
            val = str(modal.get("value", ""))
            cur = max(0, min(int(modal.get("cursor", len(val))), len(val)))
            modal["value"] = val[:cur] + text + val[cur:]
            modal["cursor"] = cur + len(text)

    def _move_cursor_vertical(self, direction: int) -> None:
        self.state.cursor = self._cursor_vertical(self.state.input_buf, self.state.cursor, direction)

    def _submit_input(self, handler: Callable[[str, "TuiUI", int, Any], bool]) -> None:
        text = self.state.input_buf.strip()
        self.state.input_buf = ""
        self.state.cursor = 0
        self.state.scroll = 0
        self.state.history_index = None
        self.state.history_saved_input = ""
        if not text:
            return

        kind = classify_command(text)
        cmd = text.strip().lower()
        if cmd == "/clear" and self.state.running:
            self.state.pending_clear = True
            self.state.pending_prompts.clear()
            self._add_line("Clear scheduled after current run.", "info")
            self.state.status = self._status_with_queue(self.state.status)
            return

        if kind == "immediate":
            if self.state.running and busy_blocked(cmd):
                self._add_line(
                    f"{cmd} is unavailable while an agent run is active. Use /cancel or wait for completion.",
                    "error",
                )
                self.state.status = self._status_with_queue(self.state.status)
                return
            if cmd == "/compact":
                self._start_compact(text, handler)
                return
            try:
                keep = handler(text, self, 0, None)
                if not keep:
                    self.state.quit = True
            except Exception as e:
                self.emit(UIEvent("error", {"message": str(e)}))
            return

        if self.state.running:
            if busy_blocked(cmd):
                self._add_line(f"{cmd} is unavailable while an agent run is active. Use /cancel or wait for completion.", "error")
                self.state.status = self._status_with_queue(self.state.status)
                return
            if kind == "background":
                self._submit(lambda t=text: self._run_background_command(t, handler))
                self.state.status = self._status_with_queue(self.state.status)
                return
            self.state.pending_prompts.append(text)
            self._add_line(f"queued: {text}", "info")
            self.state.status = self._status_with_queue(self.state.status)
            return

        if kind == "background":
            self._submit(lambda t=text: self._run_background_command(t, handler))
            return
        self._add_user_message(text)
        self._start_agent_prompt(text, handler)

    def _draw_box(self, stdscr: "curses._CursesWindow", y: int, x: int, h: int, w: int, attr: int, label: str = "", label_right: "str | list[tuple[str, int]]" = "") -> None:
        if h < 2 or w < 2:
            return
        try:
            tl = curses.ACS_ULCORNER
            tr = curses.ACS_URCORNER
            bl = curses.ACS_LLCORNER
            br = curses.ACS_LRCORNER
            hz = curses.ACS_HLINE
            vt = curses.ACS_VLINE
        except Exception:
            tl = tr = bl = br = ord("+")
            hz = ord("-")
            vt = ord("|")
        try:
            stdscr.addch(y, x, tl, attr)
            stdscr.addch(y, x + w - 1, tr, attr)
            stdscr.addch(y + h - 1, x, bl, attr)
            stdscr.addch(y + h - 1, x + w - 1, br, attr)
            for xx in range(x + 1, x + w - 1):
                stdscr.addch(y, xx, hz, attr)
                stdscr.addch(y + h - 1, xx, hz, attr)
            for yy in range(y + 1, y + h - 1):
                stdscr.addch(yy, x, vt, attr)
                stdscr.addch(yy, x + w - 1, vt, attr)
            if label:
                stdscr.addnstr(y, x + 2, label, max(0, w - 4), attr | curses.A_BOLD)
            if label_right and h >= 2:
                if isinstance(label_right, str):
                    segs = [(str(label_right), curses.A_BOLD)]
                else:
                    segs = [(str(t), int(a)) for t, a in label_right]
                max_r = max(0, w - 4)
                total = sum(len(t) for t, _ in segs)
                if total > max_r:
                    kept = []
                    left = max_r
                    for t, a in segs:
                        if left <= 0:
                            break
                        kept.append((t[:left], a))
                        left -= len(t)
                    segs = kept
                    total = max_r
                rx = x + w - 1 - total - 1
                if rx > x + 1:
                    cx = rx
                    for t, a in segs:
                        if t:
                            stdscr.addnstr(y + h - 1, cx, t, len(t), attr | a)
                            cx += len(t)
        except curses.error:
            pass

    def _ask_wrap(self, modal: dict[str, Any], inner_w: int) -> tuple[list[_WrappedRow], list[tuple[int, str, bool]], bool, str]:
        """Wrap the ask question and choices for a given inner width."""
        question_rows = self._wrap_text_rows(str(modal.get("question", "")), inner_w)
        options = list(modal.get("options") or [])
        text_mode = bool(modal.get("text_mode")) or not options
        choice_lines: list[tuple[int, str, bool]] = []
        if text_mode:
            hint = "Enter submit, Alt+Enter/Shift+Enter newline, Esc skip, PgUp/PgDn scroll"
        else:
            # Wrap each choice so long options stay readable; continuation
            # rows align under the choice text (both markers are 2 chars).
            for idx, opt in enumerate(options):
                prefix = f"{idx + 1}. "
                avail = max(1, inner_w - 2 - len(prefix))
                for ri, row in enumerate(self._wrap_input_line(opt, avail)):
                    choice_lines.append((idx, row.text, ri == 0))
            hint = (
                f"Enter select, 1-{len(options)} pick, Up/Down move, "
                "Esc skip, PgUp/PgDn scroll"
            )
        return question_rows, choice_lines, text_mode, hint

    def _ask_desired_height(self, modal: dict[str, Any], inner_w: int) -> int:
        """Total strip height (borders included) the ask box wants at this width."""
        question_rows, choice_lines, text_mode, _hint = self._ask_wrap(modal, inner_w)
        if text_mode:
            return len(question_rows) + 6  # three answer rows + hint + borders
        return len(question_rows) + len(choice_lines) + 3  # choices + hint + borders

    def _draw_ask_box(self, stdscr: "curses._CursesWindow", modal: dict[str, Any], y0: int, x0: int, box_w: int, box_h: int) -> None:
        """Draw the ask prompt as a layout strip box (never a centered overlay)."""
        inner_w = max(1, box_w - 4)
        question_rows, choice_lines, text_mode, hint = self._ask_wrap(modal, inner_w)
        modal["question_rows"] = len(question_rows)
        # Text-mode cursor cell, applied after every write: addnstr advances
        # the window cursor, so moving inside the answer loop would be
        # overridden by the hint line and park the hardware cursor at the
        # box's bottom-right corner (same deferred-move pattern as
        # _draw_input_box).
        ask_cursor: tuple[int, int] | None = None

        border_attr = self.styles.get("output_border", self.styles.get("separator", curses.A_DIM))
        body_bg = self.styles.get("thinking_box", self.styles.get("output_box", curses.A_NORMAL))
        body_attr = self.styles.get("user_box_body", curses.A_NORMAL) | body_bg

        # Content rows sit between the borders; the last one is the hint line.
        content_h = max(1, box_h - 2)
        usable = max(0, content_h - 1)
        if choice_lines and not text_mode:
            option_h = min(len(choice_lines), usable)
            answer_h = 0
        else:
            option_h = 0
            # Reserve a row for the hint line.
            answer_h = max(0, min(4, usable - 1))
        question_h = max(1, usable - option_h - answer_h)

        try:
            for yy in range(y0, y0 + box_h):
                stdscr.addnstr(yy, x0, " " * box_w, box_w, body_bg)
            self._draw_box(stdscr, y0, x0, box_h, box_w, border_attr, label=" Ask user ")

            top = max(0, min(int(modal.get("question_top", 0)), max(0, len(question_rows) - question_h)))
            modal["question_top"] = top
            for i in range(question_h):
                row = question_rows[top + i] if top + i < len(question_rows) else None
                line = row.text if row else ""
                stdscr.addnstr(y0 + 1 + i, x0 + 2, line[:inner_w].ljust(inner_w), inner_w, body_attr)

            if option_h:
                options = list(modal.get("options") or [])
                selected = max(0, min(int(modal.get("selected", 0)), len(options) - 1))
                # Line-based scrolling: find the first wrapped row of the choice.
                sel_start = next(
                    (i for i, (idx, _text, _first) in enumerate(choice_lines) if idx == selected),
                    0,
                )
                view_top = int(modal.get("choice_top", 0))
                if sel_start < view_top:
                    view_top = sel_start
                elif sel_start >= view_top + option_h:
                    view_top = sel_start - option_h + 1
                view_top = max(0, min(view_top, max(0, len(choice_lines) - option_h)))
                modal["selected"] = selected
                modal["choice_top"] = view_top
                for i in range(option_h):
                    pos = view_top + i
                    if pos >= len(choice_lines):
                        break
                    idx, text, is_first = choice_lines[pos]
                    if is_first:
                        marker = "> " if idx == selected else "  "
                        line = marker + f"{idx + 1}. " + text
                    else:
                        # Align continuation rows under the choice text.
                        line = "  " + " " * (len(str(idx + 1)) + 2) + text
                    attr = self.styles.get("modal_selected", curses.A_REVERSE | curses.A_BOLD) if idx == selected else body_attr
                    stdscr.addnstr(
                        y0 + 1 + question_h + i,
                        x0 + 2,
                        line[:inner_w].ljust(inner_w),
                        inner_w,
                        attr,
                    )
            elif text_mode:
                val = str(modal.get("value", ""))
                cursor = max(0, min(int(modal.get("cursor", len(val))), len(val)))
                answer_rows = self._wrap_text_rows(val, max(1, inner_w - 2))
                cur_row = max(0, len(answer_rows) - 1)
                for ri, row in enumerate(answer_rows):
                    if row.start <= cursor < row.end:
                        cur_row = ri
                        break
                    if cursor == row.end and (ri == len(answer_rows) - 1 or answer_rows[ri + 1].start != row.end):
                        cur_row = ri
                        break
                answer_top = max(0, min(cur_row - answer_h + 1, max(0, len(answer_rows) - answer_h)))
                for i in range(answer_h):
                    idx = answer_top + i
                    row = answer_rows[idx] if idx < len(answer_rows) else None
                    prefix = "> " if idx == 0 else "  "
                    avail = max(1, inner_w - len(prefix))
                    text = row.text if row else ""
                    stdscr.addnstr(y0 + 1 + question_h + i, x0 + 2, prefix, len(prefix), body_attr)
                    stdscr.addnstr(
                        y0 + 1 + question_h + i,
                        x0 + 2 + len(prefix),
                        text[:avail].ljust(avail),
                        avail,
                        body_attr,
                    )
                    if idx == cur_row:
                        col = len(prefix) + (max(0, cursor - row.start) if row else 0)
                        cx = x0 + 2 + min(col, inner_w - 1)
                        ask_cursor = (y0 + 1 + question_h + i, min(x0 + box_w - 2, max(x0 + 2, cx)))

            hint_y = y0 + 1 + question_h + option_h + answer_h
            if hint_y < y0 + box_h - 1:
                hint_attr = self.styles.get("prompt_dim", body_attr)
                stdscr.addnstr(hint_y, x0 + 2, hint[:inner_w].ljust(inner_w), inner_w, hint_attr)
            if ask_cursor is not None:
                # Last draw op of the box, so the cursor lands on the answer
                # text instead of the hint line's right edge.
                stdscr.move(ask_cursor[0], ask_cursor[1])
        except curses.error:
            pass

    @staticmethod
    def _modal_body(modal: dict[str, Any]) -> tuple[str, list[str], list[str]]:
        """Build modal title, selectable items, and visible body lines."""
        kind = modal["kind"]
        title = modal.get("title") or (
            "Confirm" if kind == "confirm" else "Models" if kind == "models" else "Options"
        )
        if kind == "confirm":
            list_items = list(modal.get("options", CONFIRM_OPTIONS))
            body = [str(modal.get("prompt", "Confirm")), ""]
            selected = int(modal.get("selected", CONFIRM_OPTIONS.index("No")))
            for i, opt in enumerate(list_items):
                body.append(("> " if i == selected else "  ") + str(opt))
        elif kind == "prompt":
            list_items = []
            body = [
                str(modal.get("prompt", "Input")),
                "",
                "> " + str(modal.get("value", "")),
                "",
                "Enter submit, Esc cancel, Left/Right/Home/End move",
            ]
        elif kind == "help":
            list_items = list(modal.get("lines", []))
            body = list(list_items)
        elif kind == "models":
            list_items = list(modal.get("models", []))
            icons = modal.get("icons", {})
            body = [str(modal.get("prompt", "Select model")), ""]
            selected = int(modal.get("selected", 0))
            for i, m in enumerate(list_items):
                prefix = "> " if i == selected else "  "
                cur = " (current)" if m == modal.get("current") else ""
                body.append(f"{prefix}{m}{icons.get(m, '')}{cur}")
        else:
            list_items = list(modal.get("options", []))
            body = [str(modal.get("prompt", "Select option")), ""]
            selected = int(modal.get("selected", 0))
            for i, opt in enumerate(list_items):
                body.append(("> " if i == selected else "  ") + str(opt))
        return title, list_items, body

    def _draw_modal(self, stdscr: "curses._CursesWindow") -> None:
        h, w = stdscr.getmaxyx()
        modal = self.state.modal
        if not modal:
            return
        kind = modal["kind"]
        if kind == "ask":
            # The ask modal renders as a strip box in the main layout (_draw),
            # never as a centered overlay over the transcript.
            return
        title, list_items, body = self._modal_body(modal)

        max_content = max([len(title) + 4, *(len(l) for l in body)], default=30)
        box_w = min(w - 4, max(24, max_content + 4))
        max_box_h = max(6, h - 4)
        box_h = min(max_box_h, max(6, len(body) + 4))
        y0 = max(1, (h - box_h) // 2)
        x0 = max(1, (w - box_w) // 2)

        inner_w = box_w - 4
        inner_h = box_h - 3
        border_attr = self.styles["modal_border"]
        body_attr = self.styles["modal"]

        for y in range(y0, y0 + box_h):
            try:
                stdscr.addnstr(y, x0, " " * box_w, box_w, body_attr)
            except curses.error:
                pass
        self._draw_box(stdscr, y0, x0, box_h, box_w, border_attr, label=f" {title} ")

        visible_body = body
        selected_visible_idx = None
        if list_items and kind in {"confirm", "models", "options", "pick"}:
            fixed_top = body[:2]
            available_list_rows = max(1, inner_h - len(fixed_top))
            view_top = max(0, min(int(modal.get("view_top", 0)), max(0, len(list_items) - available_list_rows)))
            sel = max(0, min(int(modal.get("selected", 0)), max(0, len(list_items) - 1)))
            if sel < view_top:
                view_top = sel
            elif sel >= view_top + available_list_rows:
                view_top = sel - available_list_rows + 1
            modal["view_top"] = view_top
            list_slice = body[2:2 + len(list_items)][view_top:view_top + available_list_rows]
            visible_body = fixed_top + list_slice
            selected_visible_idx = 2 + (sel - view_top) if view_top <= sel < view_top + available_list_rows else None
        elif kind == "help":
            # Scrollable text modal.
            content_lines = list_items[:]
            available = max(1, inner_h)
            view_top = max(0, min(int(modal.get("view_top", 0)), max(0, len(content_lines) - available)))
            modal["view_top"] = view_top
            visible_content = content_lines[view_top:view_top + available]
            visible_body = visible_content + [""] * max(0, available - len(visible_content))

        for i, line in enumerate(visible_body[:inner_h]):
            attr = body_attr
            if selected_visible_idx is not None and i == selected_visible_idx:
                attr = self.styles["modal_selected"]
            draw_line = line
            if kind == "prompt" and i == 2:
                val = str(modal.get("value", ""))
                cur = max(0, min(int(modal.get("cursor", len(val))), len(val)))
                prefix = "> "
                avail = max(1, inner_w - len(prefix))
                left = max(0, cur - avail + 1)
                draw_line = prefix + val[left:left + avail]
            try:
                stdscr.addnstr(y0 + 1 + i, x0 + 2, draw_line[:inner_w].ljust(inner_w), inner_w, attr)
            except curses.error:
                pass
        if kind == "prompt":
            val = str(modal.get("value", ""))
            cur = max(0, min(int(modal.get("cursor", len(val))), len(val)))
            prefix = "> "
            avail = max(1, inner_w - len(prefix))
            left = max(0, cur - avail + 1)
            cy = y0 + 1 + 2
            cx = x0 + 2 + len(prefix) + (cur - left)
            try:
                stdscr.move(cy, min(x0 + 2 + inner_w - 1, max(x0 + 2, cx)))
            except curses.error:
                pass

    def _dispatch_key(self, key: Any, handler: Callable[[str, "TuiUI", int, Any], bool]) -> None:
        """Route a key through the active modal before normal key handling."""
        if key == curses.KEY_MOUSE:
            # Mouse events are modal-aware: _handle_mouse -> _handle_wheel
            # routes to the Tools strip, the ask question text, or the
            # transcript. ncurses delivers wheel events as KEY_MOUSE (it
            # consumes the raw SGR sequence), so this must not fall into
            # _handle_modal_key, which would silently drop them.
            self._handle_mouse()
            return
        if self.state.modal:
            self._handle_modal_key(key)
        else:
            self._handle_key(key, handler)

    def _close_ask(self, modal: dict[str, Any], value: str | None) -> None:
        """Resolve an ask modal, echoing the answer (or skip) into the transcript."""
        modal["response_q"].put(value)
        self.state.modal = None
        self._add_line(f"\u2192 {value if value is not None else '(skipped)'}", "ask_answer")

    def _handle_modal_key(self, key: Any) -> None:
        modal = self.state.modal
        if not modal:
            return
        if key == curses.KEY_RESIZE:
            return
        if key == "\x03":  # Ctrl-C is a silent no-op, even while a modal is open.
            return
        if key == "\x04":  # Ctrl-D exits, even while a modal is open.
            self._release_pending_modals()
            self.state.quit = True
            return
        kind = modal["kind"]
        if kind == "ask":
            options = list(modal.get("options") or [])
            if options and not modal.get("text_mode"):
                count = len(options)
                selected = max(0, min(int(modal.get("selected", 0)), count - 1))
                if key in ("\n", "\r", curses.KEY_ENTER):
                    if selected == count - 1:
                        modal["text_mode"] = True
                        modal["value"] = ""
                        modal["cursor"] = 0
                    else:
                        self._close_ask(modal, options[selected])
                    return
                if isinstance(key, str) and len(key) == 1 and key in "123456789":
                    num = int(key)
                    if 1 <= num <= count:
                        if num == count:
                            modal["text_mode"] = True
                            modal["value"] = ""
                            modal["cursor"] = 0
                        else:
                            self._close_ask(modal, options[num - 1])
                        return
                if key == "\x1b":
                    self._close_ask(modal, None)
                    if self.state.running and self.state.cancel_token is not None:
                        # A second Esc cancels the run immediately.
                        self.state.esc_armed_at = time.monotonic()
                        self._add_line("Press Esc again to cancel run.", "info")
                    return
                if key in (curses.KEY_UP, "k"):
                    selected = max(0, selected - 1)
                elif key in (curses.KEY_DOWN, "j"):
                    selected = min(count - 1, selected + 1)
                elif key == curses.KEY_HOME:
                    selected = 0
                elif key == curses.KEY_END:
                    selected = count - 1
                elif key == curses.KEY_PPAGE:
                    modal["question_top"] = max(0, int(modal.get("question_top", 0)) - 10)
                elif key == curses.KEY_NPAGE:
                    row_count = int(modal.get("question_rows", 0))
                    modal["question_top"] = min(max(0, row_count - 1), int(modal.get("question_top", 0)) + 10)
                modal["selected"] = selected
                return

            val = str(modal.get("value", ""))
            cur = max(0, min(int(modal.get("cursor", len(val))), len(val)))
            if key in ("\n", "\r", curses.KEY_ENTER):
                self._close_ask(modal, val)
                return
            if key == "\x1b":
                self._close_ask(modal, None)
                if self.state.running and self.state.cancel_token is not None:
                    # A second Esc cancels the run immediately.
                    self.state.esc_armed_at = time.monotonic()
                    self._add_line("Press Esc again to cancel run.", "info")
                return
            if key == "NEWLINE":
                val = val[:cur] + "\n" + val[cur:]
                cur += 1
            elif key in (curses.KEY_BACKSPACE, "\b", "\x7f", 127):
                if cur > 0:
                    val = val[:cur-1] + val[cur:]
                    cur -= 1
            elif key == curses.KEY_DC:
                if cur < len(val):
                    val = val[:cur] + val[cur+1:]
            elif key == curses.KEY_LEFT:
                cur = max(0, cur - 1)
            elif key == curses.KEY_RIGHT:
                cur = min(len(val), cur + 1)
            elif key == curses.KEY_UP:
                cur = self._cursor_vertical(val, cur, -1)
            elif key == curses.KEY_DOWN:
                cur = self._cursor_vertical(val, cur, 1)
            elif key == curses.KEY_PPAGE:
                modal["question_top"] = max(0, int(modal.get("question_top", 0)) - 10)
            elif key == curses.KEY_NPAGE:
                row_count = int(modal.get("question_rows", 0))
                modal["question_top"] = min(max(0, row_count - 1), int(modal.get("question_top", 0)) + 10)
            elif key in (curses.KEY_HOME, "\x01"):
                cur = self._cursor_line_start(val, cur)
            elif key in (curses.KEY_END, "\x05"):
                cur = self._cursor_line_end(val, cur)
            elif isinstance(key, str) and key.isprintable() and len(key) == 1:
                val = val[:cur] + key + val[cur:]
                cur += 1
            modal["value"] = val
            modal["cursor"] = cur
            return
        if kind == "prompt":
            val = str(modal.get("value", ""))
            cur = max(0, min(int(modal.get("cursor", len(val))), len(val)))
            if key in ("\n", "\r", curses.KEY_ENTER):
                modal["response_q"].put(val)
                self.state.modal = None
                return
            if key == "\x1b":
                modal["response_q"].put(None)
                self.state.modal = None
                return
            if key in (curses.KEY_BACKSPACE, "\b", "\x7f", 127):
                if cur > 0:
                    val = val[:cur-1] + val[cur:]
                    cur -= 1
            elif key == curses.KEY_DC:
                if cur < len(val):
                    val = val[:cur] + val[cur+1:]
            elif key == curses.KEY_LEFT:
                cur = max(0, cur-1)
            elif key == curses.KEY_RIGHT:
                cur = min(len(val), cur+1)
            elif key in (curses.KEY_HOME, "\x01"):
                cur = 0
            elif key in (curses.KEY_END, "\x05"):
                cur = len(val)
            elif isinstance(key, str) and key.isprintable() and len(key) == 1:
                val = val[:cur] + key + val[cur:]
                cur += 1
            modal["value"] = val
            modal["cursor"] = cur
            return
        if kind == "help":
            lines = list(modal.get("lines", []))
            view_top = int(modal.get("view_top", 0))
            # Approximate visible rows; draw clamps anyway.
            if key in (curses.KEY_UP, "k"):
                modal["view_top"] = max(0, view_top - 1)
            elif key in (curses.KEY_DOWN, "j"):
                modal["view_top"] = min(max(0, len(lines) - 1), view_top + 1)
            elif key == curses.KEY_PPAGE:
                modal["view_top"] = max(0, view_top - 10)
            elif key == curses.KEY_NPAGE:
                modal["view_top"] = min(max(0, len(lines) - 1), view_top + 10)
            elif key in (curses.KEY_HOME,):
                modal["view_top"] = 0
            elif key in (curses.KEY_END,):
                modal["view_top"] = max(0, len(lines) - 1)
            elif key in ("\n", "\r", curses.KEY_ENTER, "\x1b", "q", "Q"):
                rq = modal.get("response_q")
                if rq is not None:
                    rq.put(True)
                self.state.modal = None
            return
        options = (
            list(CONFIRM_OPTIONS) if kind == "confirm"
            else modal.get("models", []) if kind == "models"
            else modal.get("options", [])
        )
        if key in (curses.KEY_UP, "k"):
            modal["selected"] = max(0, int(modal.get("selected", 0)) - 1)
        elif key in (curses.KEY_DOWN, "j"):
            modal["selected"] = min(max(0, len(options) - 1), int(modal.get("selected", 0)) + 1)
        elif key == curses.KEY_PPAGE:
            modal["selected"] = max(0, int(modal.get("selected", 0)) - 5)
        elif key == curses.KEY_NPAGE:
            modal["selected"] = min(max(0, len(options) - 1), int(modal.get("selected", 0)) + 5)
        elif key in (curses.KEY_HOME,):
            modal["selected"] = 0
        elif key in (curses.KEY_END,):
            modal["selected"] = max(0, len(options) - 1)
        elif key in ("\n", "\r", curses.KEY_ENTER):
            if not options:
                val = None
            elif kind == "confirm":
                val = str(options[modal["selected"]]) == "Yes"
            elif kind == "models":
                val = options[modal["selected"]]
            else:
                val = modal["selected"]
            modal["response_q"].put(val)
            self.state.modal = None
        elif key == "\x1b":
            modal["response_q"].put(False if kind == "confirm" else None)
            self.state.modal = None

    @staticmethod
    def _in_rect(rect: tuple[int, int, int, int], pos: tuple[int, int]) -> bool:
        """Simple AABB check: is pos inside rect=(x, y, w, h)?"""
        x, y, w, h = rect
        px, py = pos
        return x <= px < x + w and y <= py < y + h

    def _handle_wheel(self, up: bool) -> None:
        """Route the wheel to the box under the pointer: Tools strip, ask
        question, or the Output box. The transcript (Output box) scrolls only
        when the pointer is inside its bounds — header, status line, and the
        input box never scroll it. A terminal that never reports a pointer
        position falls back to the transcript so the wheel keeps working."""
        pos = self._last_mouse_xy
        rect = self._tool_box_rect
        if rect is not None and pos is not None and self._in_rect(rect, pos):
            if up:
                self.state.tool_scroll += 1
            else:
                self.state.tool_scroll = max(0, self.state.tool_scroll - 1)
            max_scroll = max(0, len(self.state.tool_strip) - max(1, self._tool_visible_rows))
            self.state.tool_scroll = min(self.state.tool_scroll, max_scroll)
            return
        modal = self.state.modal
        kind = modal.get("kind") if modal is not None else None
        if kind is not None and kind != "ask":
            # Selection/help modals own the wheel: their content scrolls.
            self._scroll_output(3 if up else -3)
            return
        if kind == "ask":
            # Ask box open: the question text scrolls when the pointer is
            # inside the ask box; the transcript scrolls only when the
            # pointer is inside the Output box — nothing else scrolls.
            ask_rect = self._ask_box_rect
            if ask_rect is not None and pos is not None and self._in_rect(ask_rect, pos):
                self._scroll_output(3 if up else -3)
                return
            if pos is None:
                self._scroll_transcript(3 if up else -3)
                return
            out_rect = self._output_box_rect
            if out_rect is not None and self._in_rect(out_rect, pos):
                self._scroll_transcript(3 if up else -3)
            return
        # Normal mode: the transcript scrolls only when the pointer is
        # inside the Output box (or the position is unknown).
        out_rect = self._output_box_rect
        if pos is None or (out_rect is not None and self._in_rect(out_rect, pos)):
            self._scroll_transcript(3 if up else -3)

    def _scroll_transcript(self, delta: int) -> None:
        if delta > 0:
            self.state.scroll += delta
        else:
            self.state.scroll = max(0, self.state.scroll + delta)

    def _scroll_output(self, delta: int) -> None:
        modal = self.state.modal
        if modal and modal.get("kind") in {"confirm", "models", "options", "pick", "help", "ask"}:
            if modal.get("kind") == "help":
                lines = list(modal.get("lines", []))
                view_top = int(modal.get("view_top", 0))
                modal["view_top"] = max(0, view_top - delta)
                return
            if modal.get("kind") == "ask":
                row_count = int(modal.get("question_rows", 0))
                top = int(modal.get("question_top", 0))
                modal["question_top"] = max(0, min(top - delta, max(0, row_count - 1)))
                return
            options = modal.get("models", []) if modal.get("kind") == "models" else modal.get("options", [])
            if not options:
                return
            if delta > 0:
                modal["selected"] = max(0, int(modal.get("selected", 0)) - 1)
            else:
                modal["selected"] = min(len(options) - 1, int(modal.get("selected", 0)) + 1)
            return
        self._scroll_transcript(delta)

    def _read_escape_sequence(self, stdscr: "curses._CursesWindow") -> str:
        """Parse common escape sequences. Returns SCROLL_UP/DOWN/MOUSE/NEWLINE/SHIFT_TAB/ESC/ESC2/UNKNOWN."""
        self._last_mouse_xy = None
        try:
            stdscr.nodelay(True)
            try:
                first = stdscr.get_wch()
            except curses.error:
                # No byte followed the Esc: it was a plain Esc press.
                return "ESC"
            if first is None or first == -1:
                return "ESC"
            # A rapid second Esc must count as a second plain Esc (Esc Esc cancel).
            if first == "\x1b":
                return "ESC2"
            # Alt+Enter often arrives as ESC + \r or ESC + \n
            if first in ("\r", "\n"):
                return "NEWLINE"
            # SGR mouse: ESC [ < Cb ; Cx ; Cy M/m
            if first == "[":
                second = stdscr.get_wch()
                if second == "<":
                    buf = []
                    while True:
                        ch = stdscr.get_wch()
                        if ch is None:
                            return "UNKNOWN"
                        buf.append(ch if isinstance(ch, str) else "")
                        if ch in ("M", "m"):
                            break
                        if len(buf) > 32:
                            return "UNKNOWN"
                    params = "".join(buf[:-1])
                    parts = params.split(";")
                    if parts and parts[0].isdigit():
                        cb = int(parts[0])
                        if cb & 64:  # wheel
                            if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                                self._last_mouse_xy = (int(parts[1]) - 1, int(parts[2]) - 1)
                            return "SCROLL_UP" if (cb & 3) == 0 else "SCROLL_DOWN"
                    return "MOUSE"
                # X10 mouse: ESC [ M Cb Cx Cy
                if second == "M":
                    chars = []
                    for _ in range(3):
                        ch = stdscr.get_wch()
                        if ch is None:
                            return "UNKNOWN"
                        chars.append(ch)
                    cb = ord(chars[0]) - 32 if isinstance(chars[0], str) and chars[0] else 0
                    if cb & 64:
                        if (
                            len(chars) >= 3
                            and isinstance(chars[1], str) and chars[1]
                            and isinstance(chars[2], str) and chars[2]
                        ):
                            self._last_mouse_xy = (ord(chars[1]) - 33, ord(chars[2]) - 33)
                        return "SCROLL_UP" if (cb & 3) == 0 else "SCROLL_DOWN"
                    return "MOUSE"
                if second == "Z":
                    return "SHIFT_TAB"
                # Modified Enter: Shift+Enter (CSI-u / xterm modifyOtherKeys).
                buf = [str(second)]
                while True:
                    ch = stdscr.get_wch()
                    if ch is None:
                        return "UNKNOWN"
                    buf.append(str(ch))
                    if ch in ("u", "~"):
                        break
                    if len(buf) > 32:
                        return "UNKNOWN"
                sequence = "".join(buf)
                if sequence == "200~":
                    return "PASTE_START"
                if sequence == "201~":
                    return "PASTE_END"
                parts = sequence[:-1].split(";")
                if sequence.endswith("u") and len(parts) >= 2 and parts[0] == "13" and parts[1] == "2":
                    return "NEWLINE"
                if sequence.endswith("~") and (
                    parts[:2] == ["13", "2"]
                    or (parts[:2] == ["27", "2"] and len(parts) >= 3 and parts[2] == "13")
                ):
                    return "NEWLINE"
                return "UNKNOWN"
            return "UNKNOWN"
        except curses.error:
            return "UNKNOWN"
        finally:
            try:
                stdscr.nodelay(True)
            except Exception:
                pass

    def _handle_mouse(self) -> None:
        try:
            _id, x, y, _z, bstate = curses.getmouse()
        except curses.error:
            return

        up_flags = [
            getattr(curses, "BUTTON4_PRESSED", 0),
            getattr(curses, "BUTTON4_CLICKED", 0),
            getattr(curses, "BUTTON4_RELEASED", 0),
            getattr(curses, "BUTTON4_DOUBLE_CLICKED", 0),
            getattr(curses, "BUTTON4_TRIPLE_CLICKED", 0),
        ]
        down_flags = [
            getattr(curses, "BUTTON5_PRESSED", 0),
            getattr(curses, "BUTTON5_CLICKED", 0),
            getattr(curses, "BUTTON5_RELEASED", 0),
            getattr(curses, "BUTTON5_DOUBLE_CLICKED", 0),
            getattr(curses, "BUTTON5_TRIPLE_CLICKED", 0),
        ]
        up = any(bstate & f for f in up_flags if f)
        down = any(bstate & f for f in down_flags if f)
        if not up and not down:
            if bstate & 0x80000:
                up = True
            elif bstate & 0x8000000:
                down = True
        if not up and not down:
            return

        self._last_mouse_xy = (x, y)
        self._handle_wheel(up)

    def _submit(self, fn: Callable[[], None]) -> concurrent.futures.Future[Any]:
        return self.executor.submit(fn)

    def _wait_for_active_worker(self, timeout: float = 1.0) -> None:
        future = self.agent_future
        if future is None or future.done():
            return
        try:
            future.result(timeout=timeout)
        except Exception:
            pass

    def _start_agent_prompt(self, text: str, handler: Callable[[str, "TuiUI", int, Any], bool]) -> None:
        self.state.running = True
        self.state.run_counter += 1
        run_id = self.state.run_counter
        self.state.active_run_id = run_id
        self.state.cancel_token = CancelToken()
        self.state.esc_armed_at = None
        self.state.tool_strip.clear()
        self.state.tool_scroll = 0
        self.state.tool_ok_total = 0
        self.state.tool_err_total = 0
        self.state.reasoning = ""
        self.state.reasoning_step = 0
        self.state.status = self._status_with_queue("Processing...")
        self._enter_operation("processing")

        def work() -> None:
            try:
                keep = handler(text, self, run_id, self.state.cancel_token)
                if not keep:
                    self.state.quit = True
            except Exception as e:
                self.emit(UIEvent("error", {"message": str(e), "run_id": run_id}))
            finally:
                self.emit(UIEvent("done", {"run_id": run_id}))

        self.agent_future = self._submit(work)

    def _start_compact(self, text: str, handler: Callable[[str, "TuiUI", int, Any], bool]) -> None:
        self.state.running = True
        self.state.run_counter += 1
        run_id = self.state.run_counter
        self.state.active_run_id = run_id
        self.state.cancel_token = CancelToken()
        self.state.esc_armed_at = None
        self.state.thinking_step = 1
        self.state.status = self._status_with_queue("Compacting context...")
        self._enter_operation("compacting")

        def work() -> None:
            try:
                keep = handler(text, self, run_id, self.state.cancel_token)
                if not keep:
                    self.state.quit = True
            except AgentCancelled:
                self.emit(UIEvent("cancelled", {"run_id": run_id}))
            except Exception as e:
                self.emit(UIEvent("error", {"message": str(e), "run_id": run_id}))
            finally:
                self.emit(UIEvent("done", {"run_id": run_id}))

        self.agent_future = self._submit(work)

    def _finish_run_boundary(self) -> None:
        if self.state.pending_clear:
            self.state.pending_clear = False
            self.state.pending_prompts.clear()
            if self._clear_handler:
                self._clear_handler()
            else:
                self._add_line("Conversation cleared.", "info")
        self._maybe_start_next_prompt()

    def _maybe_start_next_prompt(self) -> None:
        # Called on UI thread via event drain; safe to start next queued prompt.
        if self.state.running or self.state.quit or not self.state.pending_prompts:
            return
        text = self.state.pending_prompts.popleft()
        self.state.status = self._status_with_queue(self.state.status)
        handler = self._handler
        if handler is None:
            return
        self._add_user_message(text)
        self._start_agent_prompt(text, handler)

    def _handle_key(self, key: Any, handler: Callable[[str, "TuiUI", int, Any], bool]) -> None:
        self._handler = handler
        if key == curses.KEY_RESIZE:
            self._check_resize(getattr(self, "_stdscr", None))
            return
        if key == curses.KEY_MOUSE:
            self._handle_mouse()
            return
        if key == "\x03":  # Ctrl-C is a silent no-op (Ctrl-D exits).
            return
        if key == "\x04":  # Ctrl-D => /exit
            self.state.quit = True
            return
        if key == "\x1b":  # Esc
            if self.state.running and self.state.cancel_token is not None:
                now = time.monotonic()
                if self.state.esc_armed_at and (now - self.state.esc_armed_at) <= 1.5:
                    self.state.cancel_token.cancel()
                    self._release_pending_modals()
                    self.state.esc_armed_at = None
                    self.state.status = self._status_with_queue("Cancelling...")
                    self._add_line("Cancel requested (Esc Esc).", "info")
                else:
                    self.state.esc_armed_at = now
                    self._add_line("Press Esc again to cancel run.", "info")
            else:
                self.state.esc_armed_at = None
            return
        if key == "\x0c":
            self.state.lines.clear()
            self.state.scroll = 0
            self._add_line("Screen cleared. Use /clear to clear conversation/session.", "info")
            return
        if key == curses.KEY_PPAGE:
            self.state.scroll += 10
            return
        if key == curses.KEY_NPAGE:
            self.state.scroll = max(0, self.state.scroll - 10)
            return
        if key in (getattr(curses, "KEY_SR", -1),):
            self.state.scroll += 3
            return
        if key in (getattr(curses, "KEY_SF", -1),):
            self.state.scroll = max(0, self.state.scroll - 3)
            return
        if key == curses.KEY_F2:
            self.state.verbose_tools = not self.state.verbose_tools
            self.state.status = self._status_with_queue(f"Verbose tools {'on' if self.state.verbose_tools else 'off'}")
            return
        is_shift_tab = key == curses.KEY_BTAB or key == "\x1b[Z"
        if is_shift_tab:
            next_mode = "plan" if self.state.mode == "build" else "build"
            if self.state.running:
                self._add_line(f"Command unavailable while running: /{next_mode}", "error")
                self.state.status = self._status_with_queue("Busy")
                return
            try:
                keep = handler(f"/{next_mode}", self, 0, None)
                if not keep:
                    self.state.quit = True
            except Exception as e:
                self.emit(UIEvent("error", {"message": str(e)}))
            return
        if key in ("\t",):
            if self.state.input_buf.strip() == "":
                next_mode = "plan" if self.state.mode == "build" else "build"
                if self.state.running:
                    self._add_line(f"Command unavailable while running: /{next_mode}", "error")
                    self.state.status = self._status_with_queue("Busy")
                    return
                try:
                    keep = handler(f"/{next_mode}", self, 0, None)
                    if not keep:
                        self.state.quit = True
                except Exception as e:
                    self.emit(UIEvent("error", {"message": str(e)}))
            else:
                self._autocomplete_command()
            return
        # Enter submits. Shift+Enter and Alt+Enter (ESC+Enter) insert a newline.
        if key in ("\n", "\r", curses.KEY_ENTER):
            self._submit_input(handler)
            return

        if key in (curses.KEY_BACKSPACE, "\b", "\x7f", 127):
            if self.state.cursor > 0:
                self.state.input_buf = self.state.input_buf[: self.state.cursor - 1] + self.state.input_buf[self.state.cursor :]
                self.state.cursor -= 1
            return
        if key == curses.KEY_DC:
            if self.state.cursor < len(self.state.input_buf):
                self.state.input_buf = self.state.input_buf[: self.state.cursor] + self.state.input_buf[self.state.cursor + 1 :]
            return
        if key == curses.KEY_UP:
            if "\n" in self.state.input_buf:
                # move cursor up within multiline input
                self._move_cursor_vertical(-1)
            else:
                self._history_prev()
            return
        if key == curses.KEY_DOWN:
            if "\n" in self.state.input_buf:
                self._move_cursor_vertical(1)
            else:
                self._history_next()
            return
        if key == curses.KEY_LEFT:
            self.state.cursor = max(0, self.state.cursor - 1)
            return
        if key == curses.KEY_RIGHT:
            self.state.cursor = min(len(self.state.input_buf), self.state.cursor + 1)
            return
        if key in (curses.KEY_HOME, "\x01"):
            # start of current line
            buf = self.state.input_buf
            i = buf.rfind("\n", 0, self.state.cursor)
            self.state.cursor = 0 if i < 0 else i + 1
            return
        if key in (curses.KEY_END, "\x05"):
            buf = self.state.input_buf
            i = buf.find("\n", self.state.cursor)
            self.state.cursor = len(buf) if i < 0 else i
            return
        if isinstance(key, str) and key.isprintable() and len(key) == 1:
            if key == "\x1b":
                return
            self._insert_text(key)

    def _history_prev(self) -> None:
        hist = self.state.input_history
        if not hist:
            return
        if self.state.history_index is None:
            self.state.history_saved_input = self.state.input_buf
            self.state.history_index = len(hist) - 1
        else:
            self.state.history_index = max(0, self.state.history_index - 1)
        self.state.input_buf = hist[self.state.history_index]
        self.state.cursor = len(self.state.input_buf)

    def _history_next(self) -> None:
        if self.state.history_index is None:
            return
        hist = self.state.input_history
        if self.state.history_index >= len(hist) - 1:
            self.state.history_index = None
            self.state.input_buf = self.state.history_saved_input
            self.state.cursor = len(self.state.input_buf)
            return
        self.state.history_index += 1
        self.state.input_buf = hist[self.state.history_index]
        self.state.cursor = len(self.state.input_buf)

    def _autocomplete_command(self) -> None:
        buf = self.state.input_buf
        if not buf.startswith("/") or " " in buf:
            return
        matches = [c for c in completion_names() if c.startswith(buf)]
        if len(matches) == 1:
            self.state.input_buf = matches[0] + " "
            self.state.cursor = len(self.state.input_buf)
            self.state.history_index = None
        elif len(matches) > 1:
            self._add_line("Commands: " + " ".join(matches), "info")
        # No matches: silently leave the input untouched.

    def _run_background_command(self, text: str, handler: Callable[[str, "TuiUI", int, Any], bool]) -> None:
        try:
            keep = handler(text, self, 0, None)
            if not keep:
                self.state.quit = True
        except Exception as e:
            self.emit(UIEvent("error", {"message": str(e)}))
