import curses

import pytest

pytest.importorskip("curses", reason="curses/_curses not available in this environment")

import os
import queue

from cody.ui.base import UIEvent
from cody.ui.tui import TuiUI, classify_command


def _ctx_text(ui, budget=None) -> str:
    return "".join(t for t, _ in ui._format_context(budget))


def test_classify_command():
    assert classify_command('/help') == 'immediate'
    assert classify_command('/exit') == 'immediate'
    assert classify_command('/models') == 'background'
    assert classify_command('/models') == 'background'
    assert classify_command('/config') == 'background'
    assert classify_command('/clear') == 'immediate'
    assert classify_command('/queue') == 'immediate'
    assert classify_command('/cancel') == 'immediate'
    assert classify_command('hello there') == 'agent'


def test_tool_detail_includes_ask_question():
    from cody.ui.tui import TuiUI

    assert TuiUI._tool_detail('ask_user', '{"question":"Which option?"}') == 'Which option?'
    assert TuiUI._tool_detail('ask_user', '{bad json') == '{bad json'


def test_tool_detail_summarizes_apply_patch():
    from cody.ui.tui import TuiUI

    args = '{"edits":[{"path":"src/a.py","old_string":"a","new_string":"b"}]}'
    assert TuiUI._tool_detail('apply_patch', args) == '1 edit: src/a.py'
    assert TuiUI._tool_detail('apply_patch', '{"edits":[]}') == ''


def test_tool_detail_summarizes_subagent():
    from cody.ui.tui import TuiUI

    detail = TuiUI._tool_detail('subagent', '{"task":"Read the files src/ and summarize","label":"scout","mode":"plan"}')
    assert detail.startswith('scout — Read the files src/')
    assert detail.endswith('(plan)')
    # No label: task snippet alone.
    assert TuiUI._tool_detail('subagent', '{"task":"Research X"}') == 'Research X'
    # Moderate tasks are stored in full; only pathological ones are clipped
    # (visible-width truncation happens at draw time).
    from cody.ui.tui import MAX_TOOL_DETAIL_CHARS

    assert TuiUI._tool_detail('subagent', '{"task":"' + 'y' * 200 + '"}') == 'y' * 200
    clipped = TuiUI._tool_detail('subagent', '{"task":"' + 'y' * (MAX_TOOL_DETAIL_CHARS + 50) + '"}')
    assert clipped.endswith('…') and len(clipped) == MAX_TOOL_DETAIL_CHARS + 1
    # Neither label nor task: empty detail.
    assert TuiUI._tool_detail('subagent', '{}') == ''


def test_tool_strip_tracks_calls_and_results():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.active_run_id = 1
    ui._apply_event(UIEvent('tool_call', {'name':'file_read','arguments':'{"path":"a.txt"}','run_id':1}))
    assert ui.state.tool_strip[-1].name == 'file_read'
    assert ui.state.tool_strip[-1].status == 'running'
    ui._apply_event(UIEvent('tool_result', {'name':'file_read','output':'ok','run_id':1}))
    assert ui.state.tool_strip[-1].status == 'ok'


def test_tool_counter_counts_past_the_display_window_cap():
    """The Tools strip header counter must keep counting past the 20-item cap.

    The strip is capped at the newest 20 items (display window), but the
    header counter reads run totals — otherwise it saturates at 20 on long
    runs (the bug this guards against).
    """
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.active_run_id = 1

    # 25 tool calls: 20 ok, 5 whose output starts with "Error:" (the
    # tool_result handler derives ok from the output text, tui.py:780).
    for i in range(25):
        ui._apply_event(UIEvent('tool_call', {'name': f'tool_{i}', 'arguments': '{}', 'run_id': 1}))
        ok = i < 20
        ui._apply_event(UIEvent('tool_result', {
            'name': f'tool_{i}', 'output': 'ok' if ok else 'Error: boom', 'run_id': 1,
        }))

    # The display window stays capped at 20 items…
    assert len(ui.state.tool_strip) == 20
    # …but the run totals count every completed call.
    assert ui.state.tool_ok_total == 20
    assert ui.state.tool_err_total == 5
    # The totals reset alongside the strip when a new run clears it.
    ui.state.tool_strip.clear()
    ui.state.tool_scroll = 0
    ui.state.tool_ok_total = 0
    ui.state.tool_err_total = 0
    assert ui.state.tool_ok_total == 0 and ui.state.tool_err_total == 0


def test_cancelled_tool_result_is_not_marked_success():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.active_run_id = 1
    ui._apply_event(UIEvent('tool_call', {'name':'run_shell','arguments':'{"command":"cat"}','run_id':1}))
    ui._apply_event(UIEvent('tool_result', {'name':'run_shell','output':'partial\n[cancelled]','run_id':1}))

    assert ui.state.tool_strip[-1].status == 'error'


def test_runless_error_does_not_end_active_run():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.active_run_id = 7
    ui.state.thinking_step = 2
    ui._apply_event(UIEvent('error', {'message':'Unknown command'}))
    assert ui.state.running is True
    assert ui.state.thinking_step == 2
    assert any('Unknown command' in l.text for l in ui.state.lines)


def test_help_modal_event_applied():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._apply_event(UIEvent('modal', {'kind':'help','title':'Help','lines':['Commands','  /help'], 'view_top':0, 'response_q':None}))
    assert ui.state.modal is not None
    assert ui.state.modal['kind'] == 'help'

def test_help_modal_scroll_clamps():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._apply_event(UIEvent('modal', {'kind':'help','title':'Help','lines':[str(i) for i in range(50)], 'view_top':0, 'response_q':None}))
    ui._scroll_output(-3)
    assert ui.state.modal['view_top'] == 3
    ui._scroll_output(10)
    assert ui.state.modal['view_top'] == 0


def test_help_modal_esc_closes_immediately():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._apply_event(UIEvent('modal', {'kind':'help','title':'Help','lines':['Commands','  /help'], 'view_top':0, 'response_q':None}))
    assert ui.state.modal is not None

    # ESC should close the help modal directly without invoking
    # _read_escape_sequence (which would add a delay).
    ui._handle_modal_key('\x1b')
    assert ui.state.modal is None


def test_curses_input_configures_short_escape_delay(monkeypatch):
    import cody.ui.tui as tui

    calls = []

    class Screen:
        def nodelay(self, value):
            calls.append(("nodelay", value))

        def keypad(self, value):
            calls.append(("keypad", value))

    monkeypatch.setattr(
        tui.curses, "set_escdelay", lambda ms: calls.append(("escdelay", ms)), raising=False
    )
    ui = tui.TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)

    ui._configure_curses_input(Screen())

    assert ("nodelay", True) in calls
    assert ("keypad", True) in calls
    assert ("escdelay", tui.ESCAPE_DELAY_MS) in calls


def test_ctrl_c_is_silent_noop_and_ctrl_d_exits():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)

    class FakeToken:
        def __init__(self):
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

    # Ctrl-C never quits, even while a run is active (Esc Esc still owns
    # cancellation) and even while a modal is open.
    ui.state.running = True
    ui.state.cancel_token = FakeToken()
    ui._handle_key("\x03", lambda *a: False)
    assert not ui.state.quit
    assert not ui.state.cancel_token.cancelled

    ui.state.running = False
    ui.state.cancel_token = None
    ui._handle_key("\x03", lambda *a: False)
    assert not ui.state.quit

    ui.state.modal = {
        "kind": "confirm", "title": "T", "prompt": "?",
        "options": ["Yes", "No"], "selected": 0, "response_q": None,
    }
    ui._handle_modal_key("\x03")
    assert not ui.state.quit
    assert ui.state.modal is not None

    # Ctrl-D is the only exit key.
    ui._handle_key("\x04", lambda *a: False)
    assert ui.state.quit
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_poll_key_turns_pending_sigint_into_ctrl_c():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)

    class CharStdscr:
        def __init__(self, ch="x"):
            self.ch = ch

        def get_wch(self):
            return self.ch

    # The pending SIGINT flag wins over get_wch(): a Ctrl-C landing during
    # drawing or event handling is still routed through the normal key
    # dispatch (a silent no-op) instead of interrupting the loop and
    # exiting the TUI via KeyboardInterrupt.
    ui._sigint_pending = True
    assert ui._poll_key(CharStdscr()) == "\x03"
    assert not ui._sigint_pending
    # Otherwise the character passes through untouched.
    assert ui._poll_key(CharStdscr("q")) == "q"

    # The installed handler sets the flag; the restore puts the old one back.
    ui._install_sigint_handler()
    try:
        ui._on_sigint(None, None)
        assert ui._sigint_pending
        assert ui._poll_key(CharStdscr()) == "\x03"
        assert not ui._sigint_pending
    finally:
        ui._restore_sigint_handler()
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_run_falls_back_to_escdelay_env(monkeypatch):
    import cody.ui.tui as tui

    monkeypatch.delattr(tui.curses, "set_escdelay", raising=False)
    monkeypatch.delenv("ESCDELAY", raising=False)
    seen = {}

    def fake_wrapper(_main):
        seen["delay"] = os.environ.get("ESCDELAY")
        return 0

    monkeypatch.setattr(tui.curses, "wrapper", fake_wrapper)
    ui = tui.TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)

    try:
        assert ui.run(lambda *_args: False) == 0
        assert seen["delay"] == str(tui.ESCAPE_DELAY_MS)
    finally:
        os.environ.pop("ESCDELAY", None)


def test_ask_modal_accepts_multiline_answer():
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask', 'title': 'Ask user', 'question': 'Which one?', 'response_q': response_q,
    }))

    for ch in 'line one':
        ui._handle_modal_key(ch)
    ui._handle_modal_key('NEWLINE')
    for ch in 'line two':
        ui._handle_modal_key(ch)

    assert ui.state.modal['value'] == 'line one\nline two'
    ui._handle_modal_key('\n')
    assert response_q.get_nowait() == 'line one\nline two'
    assert ui.state.modal is None


def test_ask_modal_forward_delete():
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask', 'title': 'Ask user', 'question': 'Which one?', 'response_q': response_q,
    }))

    for ch in 'ab':
        ui._handle_modal_key(ch)
    # Cursor sits at end (index 2). Move left twice to index 0, then
    # forward-delete should remove 'a' and leave the cursor in place.
    ui._handle_modal_key(curses.KEY_LEFT)
    ui._handle_modal_key(curses.KEY_LEFT)
    ui._handle_modal_key(curses.KEY_DC)
    assert ui.state.modal['value'] == 'b'
    assert ui.state.modal['cursor'] == 0

    # Move cursor to end (index 1); forward-delete there is a no-op.
    ui._handle_modal_key(curses.KEY_RIGHT)
    assert ui.state.modal['cursor'] == 1
    ui._handle_modal_key(curses.KEY_DC)
    assert ui.state.modal['value'] == 'b'

    # Backspace still works for comparison.
    ui._handle_modal_key(curses.KEY_BACKSPACE)
    assert ui.state.modal['value'] == ''
    ui._handle_modal_key('\n')
    assert response_q.get_nowait() == ''
    assert ui.state.modal is None


def test_prompt_modal_forward_delete():
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'prompt', 'title': 'Prompt', 'message': 'Name?', 'response_q': response_q,
        'default': None,
    }))

    for ch in 'abc':
        ui._handle_modal_key(ch)
    ui._handle_modal_key(curses.KEY_HOME)
    ui._handle_modal_key(curses.KEY_DC)
    assert ui.state.modal['value'] == 'bc'
    assert ui.state.modal['cursor'] == 0


def test_ask_modal_escape_skips_and_arms_cancel():
    import queue
    from cody.runtime.cancel import CancelToken
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.cancel_token = CancelToken()
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask', 'title': 'Ask user', 'question': 'Which one?', 'response_q': response_q,
    }))
    handler = lambda *_args, **_kwargs: True

    ui._dispatch_key('\x1b', handler)

    assert response_q.get_nowait() is None
    assert ui.state.modal is None
    assert ui.state.esc_armed_at is not None
    assert not ui.state.cancel_token.is_cancelled

    ui._dispatch_key('\x1b', handler)

    assert ui.state.cancel_token.is_cancelled


def test_modal_escape_dispatch_does_not_arm_cancel_for_other_modals():
    import queue
    from cody.runtime.cancel import CancelToken
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.cancel_token = CancelToken()
    response_q: queue.Queue[bool] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'confirm', 'prompt': 'Allow?', 'response_q': response_q,
    }))
    handler = lambda *_args, **_kwargs: True

    ui._dispatch_key('\x1b', handler)

    assert response_q.get_nowait() is False
    assert ui.state.modal is None
    assert ui.state.esc_armed_at is None
    assert not ui.state.cancel_token.is_cancelled


def test_ask_modal_scroll_clamps():
    import curses
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask', 'title': 'Ask user', 'question': 'Which one?', 'response_q': response_q,
    }))
    ui.state.modal['question_rows'] = 50

    ui._handle_modal_key(curses.KEY_NPAGE)
    assert ui.state.modal['question_top'] == 10
    ui._scroll_output(-3)
    assert ui.state.modal['question_top'] == 13
    ui._handle_modal_key(curses.KEY_NPAGE)
    assert ui.state.modal['question_top'] == 23
    ui._handle_modal_key(curses.KEY_PPAGE)
    assert ui.state.modal['question_top'] == 13
    ui._scroll_output(100)
    assert ui.state.modal['question_top'] == 0


def test_release_pending_modals_unblocks_confirm():
    import threading
    import time
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    result = {}

    def worker():
        result['ok'] = ui.confirm('Allow?')

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    deadline = time.monotonic() + 1.0
    while not ui._pending_modal_queues and time.monotonic() < deadline:
        time.sleep(0.005)
    assert ui._pending_modal_queues
    ui._release_pending_modals()
    t.join(timeout=1.0)
    assert result.get('ok') is False


def _ask_choices_modal(choices: list[str]):
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask',
        'title': 'Ask user',
        'question': 'Pick one?',
        'choices': choices,
        'response_q': response_q,
    }))
    return ui, response_q


def test_ask_modal_builds_numbered_choice_options():
    ui, _ = _ask_choices_modal(['Alpha', 'Beta'])

    assert ui.state.modal['options'] == ['Alpha', 'Beta', 'Something else...']
    assert ui.state.modal['selected'] == 0
    assert ui.state.modal['text_mode'] is False


def test_ask_modal_number_key_submits_choice():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key('2')

    assert response_q.get_nowait() == 'Beta'
    assert ui.state.modal is None


def test_ask_modal_arrow_and_enter_submit_choice():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key(curses.KEY_DOWN)
    ui._handle_modal_key('\n')

    assert response_q.get_nowait() == 'Beta'
    assert ui.state.modal is None


def test_ask_modal_something_else_switches_to_text_entry():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key('3')
    assert ui.state.modal['text_mode'] is True
    for ch in 'custom answer':
        ui._handle_modal_key(ch)
    ui._handle_modal_key('\n')

    assert response_q.get_nowait() == 'custom answer'
    assert ui.state.modal is None


def test_ask_modal_choice_escape_skips():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key('\x1b')

    assert response_q.get_nowait() is None
    assert ui.state.modal is None
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_ask_modal_echoes_question_on_open():
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q: queue.Queue = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask', 'title': 'Ask user', 'question': 'Which one?', 'response_q': response_q,
    }))

    assert ui.state.lines[-1].role == 'ask'
    assert ui.state.lines[-1].text == '? Which one?'
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_ask_modal_echoes_choice_answer():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key('1')

    assert response_q.get_nowait() == 'Alpha'
    assert ui.state.lines[-1].role == 'ask_answer'
    assert ui.state.lines[-1].text == '→ Alpha'
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_ask_modal_echoes_free_text_answer():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key('3')  # Something else...
    for ch in 'custom answer':
        ui._handle_modal_key(ch)
    ui._handle_modal_key('\n')

    assert response_q.get_nowait() == 'custom answer'
    assert ui.state.lines[-1].role == 'ask_answer'
    assert ui.state.lines[-1].text == '→ custom answer'
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_ask_modal_echoes_skip():
    ui, response_q = _ask_choices_modal(['Alpha', 'Beta'])

    ui._handle_modal_key('\x1b')

    assert response_q.get_nowait() is None
    assert ui.state.lines[-1].role == 'ask_answer'
    assert ui.state.lines[-1].text == '→ (skipped)'
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_draw_modal_does_not_overlay_ask_kind():
    # Ask modals render as a strip box in the main layout, not a centered overlay.
    ui, _ = _ask_choices_modal(['Alpha'])
    stdscr = AskModalStdscr()
    ui._draw_modal(stdscr)
    assert stdscr.writes == {}
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_escape_sequence_parser_keeps_double_esc():
    from cody.ui.tui import TuiUI

    class Stdscr:
        def nodelay(self, _flag):
            pass

        def get_wch(self):
            return "\x1b"

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    assert ui._read_escape_sequence(Stdscr()) == 'ESC2'


def test_escape_sequence_parser_treats_no_trailing_byte_as_esc():
    import curses
    from cody.ui.tui import TuiUI

    class Stdscr:
        def nodelay(self, _flag):
            pass

        def get_wch(self):
            raise curses.error('no input')

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    assert ui._read_escape_sequence(Stdscr()) == 'ESC'

    class EmptyStdscr(Stdscr):
        def get_wch(self):
            return None

    assert ui._read_escape_sequence(EmptyStdscr()) == 'ESC'


def test_wait_for_active_worker_is_bounded():
    import time
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.agent_future = ui.executor.submit(lambda: time.sleep(0.02))
    ui._wait_for_active_worker(timeout=1.0)
    assert ui.agent_future.done()
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_confirm_modal_uses_selectable_yes_no():
    import curses
    import queue
    from cody.ui.base import UIEvent
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q = queue.Queue()
    ui._apply_event(UIEvent('modal', {'kind': 'confirm', 'prompt': 'Allow?', 'response_q': response_q}))

    assert ui.state.modal['selected'] == 1
    title, items, body = ui._modal_body(ui.state.modal)
    assert items == ['Yes', 'No']
    assert '> No' in body
    assert 'y = yes' not in '\n'.join(body)

    ui._handle_modal_key('y')
    ui._handle_modal_key('n')
    assert ui.state.modal is not None
    assert response_q.empty()

    ui._handle_modal_key(curses.KEY_UP)
    ui._handle_modal_key('\n')
    assert response_q.get_nowait() is True
    assert ui.state.modal is None


def test_confirm_modal_defaults_to_no_and_escape_cancels():
    import queue
    from cody.ui.base import UIEvent
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    response_q = queue.Queue()
    ui._apply_event(UIEvent('modal', {'kind': 'confirm', 'prompt': 'Allow?', 'response_q': response_q}))
    ui._handle_modal_key('\n')
    assert response_q.get_nowait() is False

    ui._apply_event(UIEvent('modal', {'kind': 'confirm', 'prompt': 'Allow?', 'response_q': response_q}))
    ui._handle_modal_key('\x1b')
    assert response_q.get_nowait() is False


def test_modal_bodies_have_no_navigation_hints():
    from cody.ui.tui import TuiUI

    modals = [
        {'kind': 'confirm', 'prompt': 'Allow?', 'options': ['Yes', 'No'], 'selected': 1},
        {'kind': 'models', 'prompt': 'Select model', 'models': ['a', 'b'], 'selected': 0, 'current': 'a'},
        {'kind': 'options', 'title': 'Options', 'prompt': 'Options', 'options': ['Close'], 'selected': 0},
        {'kind': 'pick', 'title': 'New Cody project', 'prompt': 'New Cody project', 'options': ['Initialize'], 'selected': 0},
        {'kind': 'help', 'title': 'Help', 'lines': ['1', '2'], 'view_top': 0},
    ]
    for modal in modals:
        _title, _items, body = TuiUI._modal_body(modal)
        assert 'Up/Down j/k PgUp/PgDn' not in '\n'.join(body)


def test_tab_completion_no_match_is_silent():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.input_buf = '/definitely-not-a-command'
    before = list(ui.state.lines)

    ui._autocomplete_command()

    assert ui.state.input_buf == '/definitely-not-a-command'
    assert ui.state.lines == before
    assert not any('No command matches' in line.text for line in ui.state.lines)


def test_shift_enter_sequences_are_newlines_and_alt_enter_still_works():
    from cody.ui.tui import TuiUI

    class SeqStdscr:
        def __init__(self, chars):
            self.chars = iter(chars)

        def nodelay(self, _flag):
            pass

        def get_wch(self):
            try:
                return next(self.chars)
            except StopIteration:
                return None

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    for chars in (
        ['[', '1', '3', ';', '2', 'u'],
        ['[', '1', '3', ';', '2', '~'],
        ['[', '2', '7', ';', '2', ';', '1', '3', '~'],
        ['\r'],
        ['\n'],
    ):
        assert ui._read_escape_sequence(SeqStdscr(chars)) == 'NEWLINE'


def test_input_wrap_breaks_at_words_and_consumes_separator():
    from cody.ui.tui import TuiUI

    rows = TuiUI._wrap_input_line('alpha beta gamma', 10)
    assert [row.text for row in rows] == ['alpha beta', 'gamma']
    assert rows[0].start == 0
    assert rows[0].end == 11
    assert rows[1].start == 11

    rows = TuiUI._wrap_input_line('alpha   beta', 8)
    assert [row.text.rstrip() for row in rows] == ['alpha', 'beta']
    assert all(not row.text.startswith(' ') for row in rows)

    rows = TuiUI._wrap_input_line('abcdefghijklmnop', 5)
    assert [row.text for row in rows] == ['abcde', 'fghij', 'klmno', 'p']

    assert [row.text for row in TuiUI._wrap_input_line('', 5)] == ['']


def test_input_box_height_uses_wrapped_rows_and_caps_at_five():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.input_buf = 'alpha beta gamma'
    assert ui._input_box_inner_height(20) == 2

    ui.state.input_buf = ' '.join(f'w{i}' for i in range(60))
    assert ui._input_box_inner_height(40) == 5

    ui.state.input_buf = 'one\ntwo'
    assert ui._input_box_inner_height(40) == 2


class CaptureStdscr:
    def __init__(self):
        self.writes = {}
        self.attrs = {}
        self.cursor = None

    def addnstr(self, y, x, text, limit, attr=None):
        self.writes[(y, x)] = text[:limit]
        self.attrs[(y, x)] = attr

    def move(self, y, x):
        self.cursor = (y, x)


def test_input_box_draw_does_not_indent_wrapped_text_with_space():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.styles = {'prompt': 0, 'prompt_dim': 0}
    ui.state.input_buf = 'alpha beta gamma\ndelta epsilon'
    stdscr = CaptureStdscr()

    ui._draw_input_box(stdscr, box_y=0, box_x=0, box_h=5, box_w=20, bg=0)

    text_lines = [
        value.rstrip() for (row_y, col_x), value in stdscr.writes.items()
        if col_x == 4
    ]
    assert 'alpha beta' in text_lines
    assert 'gamma' in text_lines
    assert 'delta epsilon' in text_lines
    assert all(not line.startswith(' ') for line in text_lines)


def test_input_box_cursor_maps_across_wrap_boundary():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.styles = {'prompt': 0, 'prompt_dim': 0}
    ui.state.input_buf = 'abcdefghij klmnop'
    stdscr = CaptureStdscr()

    ui.state.cursor = 10  # separator space before the wrapped word
    ui._draw_input_box(stdscr, box_y=0, box_x=0, box_h=5, box_w=16, bg=0)
    assert stdscr.cursor == (1, 14)

    stdscr = CaptureStdscr()
    ui.state.cursor = 11  # first character of the wrapped word
    ui._draw_input_box(stdscr, box_y=0, box_x=0, box_h=5, box_w=16, bg=0)
    assert stdscr.cursor == (2, 4)


def test_vertical_cursor_moves_still_follow_explicit_newlines():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.input_buf = 'abc\ndef'
    ui.state.cursor = 0

    ui._move_cursor_vertical(1)
    assert ui.state.cursor == 4
    ui._move_cursor_vertical(-1)
    assert ui.state.cursor == 0


def test_style_attr_combines_markdown_styles():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.styles = {'md_bold': 2, 'md_italic': 4}
    assert ui._style_attr('md_bold|md_italic', base=1) == 7


def test_style_attr_replaces_base_color_pair(monkeypatch):
    import curses
    from cody.ui.tui import TuiUI

    monkeypatch.setattr(curses, 'A_COLOR', 0xFF00)
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.styles = {'md_code': 0x0100}

    assert ui._style_attr('md_code', base=0x0600 | curses.A_BOLD) == 0x0100 | curses.A_BOLD


def test_draw_styled_text_applies_markdown_spans():
    from cody.ui.markdown import StyledSpan
    from cody.ui.tui import TuiUI

    class Recorder:
        def __init__(self):
            self.writes = []

        def addnstr(self, _y, x, text, _limit, attr=None):
            self.writes.append((x, text, attr))

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.styles = {'md_bold': 16}
    recorder = Recorder()

    ui._draw_styled_text(
        recorder,
        row=0,
        x=2,
        text='abcd',
        spans=(StyledSpan(1, 3, 'md_bold'),),
        base_attr=1,
        limit=10,
    )

    assert recorder.writes == [(2, 'a', 1), (3, 'bc', 17), (5, 'd', 1)]


def test_finalized_assistant_message_is_markdown():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._append_assistant_delta('# Draft')
    ui._finalize_assistant_message('# Draft **now**')

    assert len(ui.state.lines) == 1
    assert ui.state.lines[0].text == '# Draft **now**'
    assert ui.state.lines[0].role == 'assistant'
    assert ui.state.lines[0].markdown is True


def test_inline_code_uses_visible_foreground(monkeypatch):
    import curses
    from cody.ui.tui import TuiUI

    captured = {}
    monkeypatch.setattr(curses, 'has_colors', lambda: True)
    monkeypatch.setattr(curses, 'start_color', lambda: None)
    monkeypatch.setattr(curses, 'use_default_colors', lambda: None)
    monkeypatch.setattr(curses, 'init_pair', lambda pid, fg, bg: captured.__setitem__(pid, (fg, bg)))
    monkeypatch.setattr(curses, 'color_pair', lambda pid: 0x1000 + pid)

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._init_colors()

    assert captured[1] == (curses.COLOR_CYAN, -1)
    assert captured[10] == (curses.COLOR_BLACK, curses.COLOR_GREEN)
    assert captured[13] == (curses.COLOR_BLUE, -1)
    # opencode system theme: inline code is green text; code blocks use the
    # default foreground.
    assert ui.styles['md_code'] == 0x1000 + 2
    assert ui.styles['md_code_block'] == curses.A_NORMAL
    assert ui.styles['header_badge_plan'] == (0x1000 + 10) | curses.A_BOLD
    assert ui.styles['md_table_border'] == 0x1000 + 7
    assert ui.styles['md_table_header'] == (0x1000 + 3) | curses.A_BOLD

    monkeypatch.setattr(curses, 'has_colors', lambda: False)
    plain = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    plain._init_colors()
    assert plain.styles['md_code'] == curses.A_UNDERLINE | curses.A_BOLD
    for styles in (ui.styles, plain.styles):
        for name, attr in styles.items():
            if not name.startswith('md_'):
                continue
            assert not attr & curses.A_DIM
            assert not attr & curses.A_REVERSE
            if hasattr(curses, 'A_ITALIC'):
                assert not attr & curses.A_ITALIC


def test_user_box_border_matches_input_border(monkeypatch):
    import curses
    from cody.ui.tui import TuiUI

    monkeypatch.setattr(curses, 'has_colors', lambda: True)
    monkeypatch.setattr(curses, 'start_color', lambda: None)
    monkeypatch.setattr(curses, 'use_default_colors', lambda: None)
    monkeypatch.setattr(curses, 'init_pair', lambda pid, fg, bg: None)
    monkeypatch.setattr(curses, 'color_pair', lambda pid: 0x1000 + pid)

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._init_colors()

    assert ui.styles['user_box_border'] == ui.styles['input_border']
    assert ui.styles['user_box_border'] == (0x1000 + 2) | curses.A_DIM


def test_assistant_stream_reset_removes_partial_stream_lines():
    from cody.ui.base import UIEvent
    from cody.ui.tui import Line, TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.lines.append(Line("already finished", "assistant"))
    ui._append_assistant_delta("partial")
    ui.state.thinking_step = 2

    ui._apply_event(UIEvent("assistant_stream_reset", {}))

    assert [(line.text, line.role) for line in ui.state.lines] == [("already finished", "assistant")]
    assert ui.state.thinking_step == 0


def test_terminal_size_ignores_stale_env_size(monkeypatch):
    import os
    from cody.ui import tui as tui_module
    from cody.ui.tui import TuiUI

    class FakeStdscr:
        def getmaxyx(self):
            return (99, 199)

    queried = []

    def fake_get_terminal_size(fd):
        queried.append(fd)
        return os.terminal_size((60, 20))  # columns, lines

    monkeypatch.setattr(tui_module.os, "get_terminal_size", fake_get_terminal_size)
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)

    assert ui._terminal_size(FakeStdscr()) == (20, 60)
    assert queried == [0]


def test_footer_status_is_static_during_generation():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Generating'
    ui.state.thinking_step = 0

    rendered = set()
    for tick in range(12):
        ui.state.tick = tick
        rendered.add(ui._footer_status())
    assert rendered == {'Generating'}


def test_footer_status_animates_thinking_without_progress_events():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Thinking...'
    ui.state.thinking_step = 0

    rendered = set()
    for tick in range(12):
        ui.state.tick = tick
        rendered.add(ui._footer_status())
    assert len(rendered) == 4
    assert all(text.startswith('Thinking') for text in rendered)


def test_footer_status_animates_compacting_without_progress_events():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Compacting...'
    ui.state.thinking_step = 0

    rendered = set()
    for tick in range(12):
        ui.state.tick = tick
        rendered.add(ui._footer_status())
    assert len(rendered) == 4
    assert all(text.startswith('Compacting') for text in rendered)


def test_footer_status_keeps_server_progress_step():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Thinking ▰▰▱▱ 50%'
    ui.state.thinking_step = 2
    ui.state.tick = 7

    assert ui._footer_status() == 'Thinking..   ▰▰▱▱ 50%'


def test_footer_status_keeps_compacting_progress_step():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Compacting ▰▰▱▱ 50%'
    ui.state.thinking_step = 2
    ui.state.tick = 7

    assert ui._footer_status() == 'Compacting..   ▰▰▱▱ 50%'


def test_processing_status_maps_to_processing_operation():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True

    ui._apply_event(UIEvent('status', {'message': 'Processing...', 'step': 1}))
    assert ui.state.operation == 'processing'

    # The first reasoning chunk switches prefill to the thinking phase.
    ui._apply_event(UIEvent('status', {'message': 'Thinking...', 'step': 1}))
    assert ui.state.operation == 'thinking'
    # Reasoning text keeps showing under the thinking operation.
    ui._apply_event(UIEvent('reasoning_delta', {'text': 'pondering'}))
    assert ui.state.reasoning == 'pondering'
    assert TuiUI._thinking_visible(ui.state.operation, ui.state.reasoning)


def test_footer_status_animates_processing_without_progress_events():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Processing...'
    ui.state.thinking_step = 0

    rendered = set()
    for tick in range(12):
        ui.state.tick = tick
        rendered.add(ui._footer_status())
    assert len(rendered) == 4
    assert all(text.startswith('Processing') for text in rendered)


def test_footer_status_keeps_processing_progress_step():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Processing ▰▰▱▱ 50%'
    ui.state.thinking_step = 2
    ui.state.tick = 7

    assert ui._footer_status() == 'Processing..   ▰▰▱▱ 50%'


def test_assistant_delta_switches_processing_to_generating():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.active_run_id = 3
    ui.state.status = 'Processing...'

    ui._apply_event(UIEvent('assistant_delta', {'text': 'hi', 'run_id': 3}))

    assert ui.state.status == 'Generating'
    assert ui.state.operation == 'generating'


def test_status_style_marks_processing_as_running():
    import curses
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    # Styles are normally populated at curses startup; seed the keys the
    # status style needs so the unit test can run headless.
    ui.styles = {
        "status_ready": curses.A_DIM,
        "status_running": curses.A_BOLD,
        "status_error": curses.A_BOLD,
    }
    ui.state.running = False
    ui.state.status = 'Processing...'

    assert ui._status_style() == ui.styles["status_running"]
    assert ui._status_style() != ui.styles["status_ready"]


def test_assistant_delta_keeps_compacting_status():
    from cody.ui.base import UIEvent
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.active_run_id = 3
    ui.state.status = 'Compacting context...'

    ui._apply_event(UIEvent('assistant_delta', {'text': 'summary', 'run_id': 3}))

    assert ui.state.status.startswith('Compacting')
    assert 'Generating' not in ui.state.status


def test_footer_status_is_static_when_idle():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = False
    ui.state.status = 'Generating'
    ui.state.tick = 3

    assert ui._footer_status() == 'Generating'


def test_status_with_queue_rederives_from_state():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    # Stale baked-in suffix: queue holds 2 prompts but status says "queued: 1".
    ui.state.pending_prompts.append('a')
    ui.state.pending_prompts.append('b')
    status = ui._status_with_queue('Processing... | queued: 1')
    assert status == 'Processing... | queued: 2'
    # Queue emptied: stale suffix must disappear entirely.
    ui.state.pending_prompts.clear()
    assert ui._status_with_queue(status) == 'Processing...'
    # pending_clear adds its own segment and coexists with a live count.
    ui.state.pending_prompts.append('c')
    ui.state.pending_clear = True
    status = ui._status_with_queue('Processing...')
    assert status == 'Processing... | queued: 1 | clear pending'
    ui.state.pending_prompts.clear()
    ui.state.pending_clear = False
    assert ui._status_with_queue(status) == 'Processing...'


def test_queue_clear_command_refreshes_footer_status(tmp_path, monkeypatch):
    from cody.cli import Session
    from cody.config import Config
    from cody.llm import LLMClient
    from cody.ui.tui import TuiUI

    monkeypatch.setattr(LLMClient, 'list_models_raw', lambda self: [])
    ui = TuiUI(model='m', base_url='http://x/v1', cwd=str(tmp_path), verbose=False)
    session = Session(config=Config(), llm=LLMClient('http://x/v1'), cwd=tmp_path, ui=ui)
    ui.state.running = True
    ui.state.status = 'Processing... | queued: 1'
    ui.state.pending_prompts.append('next prompt')

    session.handle_input('/queue clear', ui)

    assert not ui.state.pending_prompts
    assert 'queued' not in ui.state.status
    assert ui.state.status == 'Processing...'


def test_queue_drop_last_item_refreshes_footer_status(tmp_path, monkeypatch):
    from cody.cli import Session
    from cody.config import Config
    from cody.llm import LLMClient
    from cody.ui.tui import TuiUI

    monkeypatch.setattr(LLMClient, 'list_models_raw', lambda self: [])
    monkeypatch.setattr(LLMClient, 'get_props', lambda self: {})
    ui = TuiUI(model='m', base_url='http://x/v1', cwd=str(tmp_path), verbose=False)
    session = Session(config=Config(), llm=LLMClient('http://x/v1'), cwd=tmp_path, ui=ui)
    ui.state.running = True
    ui.state.status = 'Processing... | queued: 2'
    ui.state.pending_prompts.append('first')
    ui.state.pending_prompts.append('last')

    session.handle_input('/queue drop 2', ui)

    assert len(ui.state.pending_prompts) == 1
    assert ui.state.status == 'Processing... | queued: 1'

    session.handle_input('/queue drop 1', ui)

    assert not ui.state.pending_prompts
    assert 'queued' not in ui.state.status


def test_clear_while_running_shows_clear_pending_not_stale_queue():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Processing... | queued: 1'
    ui.state.pending_prompts.append('doomed prompt')
    ui.state.input_buf = '/clear'

    ui._submit_input(lambda *args: True)

    assert ui.state.pending_clear is True
    assert not ui.state.pending_prompts
    assert 'clear pending' in ui.state.status
    assert 'queued' not in ui.state.status


def test_maybe_start_next_prompt_refreshes_footer_status():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.status = 'Ready | queued: 2'
    ui.state.pending_prompts.append('next')
    ui.state.pending_prompts.append('later')
    ui._handler = None  # pop happens before handler dispatch

    ui._maybe_start_next_prompt()

    assert ui.state.status == 'Ready | queued: 1'


def test_usage_handler_updates_footer_during_thinking():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Thinking...'

    # Prefill usage event from prompt_progress arrives while thinking.
    ui._apply_event(UIEvent('usage', {
        'context_used': 100,
        'context_limit': 8000,
        'estimated': True,
        'tok_s': 0.0,
    }))
    assert ui.state.ctx_used == 100
    assert ui.state.ctx_limit == 8000
    assert ui.state.ctx_estimated is True
    assert ui.state.tok_s == 0.0
    assert _ctx_text(ui) == 'ctx ⠁' + '·' * 11 + ' ~100/7.8k'


def test_usage_handler_prefill_value_replaced_by_real_usage():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True
    ui.state.status = 'Thinking...'

    # Estimated prefill value first.
    ui._apply_event(UIEvent('usage', {
        'context_used': 100,
        'context_limit': 8000,
        'estimated': True,
    }))
    assert _ctx_text(ui) == 'ctx ⠁' + '·' * 11 + ' ~100/7.8k'

    # Real streaming/final usage replaces the estimated prefill value.
    ui._apply_event(UIEvent('usage', {
        'context_used': 5400,
        'context_limit': 8000,
        'tok_s': 42.0,
    }))
    assert ui.state.ctx_used == 5400
    assert ui.state.ctx_limit == 8000
    assert ui.state.ctx_estimated is False
    assert ui.state.tok_s == 42.0
    assert _ctx_text(ui) == '42.0 tok/s ctx ' + '⣿' * 8 + '⠁··· 5.3k/7.8k'


def test_format_context_uses_binary_k_scaling():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.ctx_estimated = False
    ui.state.ctx_used = 131072
    ui.state.ctx_limit = 131072
    # Binary scaling renders llama.cpp context sizes naturally.
    assert _ctx_text(ui) == 'ctx ' + '⣿' * 12 + ' 128k/128k'
    ui.state.ctx_used = 65536
    assert _ctx_text(ui) == 'ctx ' + '⣿' * 6 + '······ 64k/128k'
    # Non-exact values keep one decimal.
    ui.state.ctx_used = 8000
    assert _ctx_text(ui).startswith('ctx ⠿' + '·' * 11 + ' 7.8k')
    # Below 1024 tokens stays a raw count.
    ui.state.ctx_used = 512
    assert _ctx_text(ui) == 'ctx ' + '·' * 12 + ' 512/128k'


def test_context_bar_glyphs():
    from cody.ui.tui import _context_bar

    assert _context_bar(0, 12) == '·' * 12
    assert _context_bar(100, 12) == '⣿' * 12
    assert _context_bar(50, 12) == '⣿' * 6 + '·' * 6
    assert _context_bar(5, 12) == '⠟' + '·' * 11  # round(4.8) = 5 sub-levels
    assert _context_bar(-10, 4) == '·' * 4  # clamped low
    assert _context_bar(150, 4) == '⣿' * 4  # clamped high
    assert len(_context_bar(37.5, 8)) == 8  # width tracks cells
    assert _context_bar(37.5, 8) == '⣿⣿⣿·····'


def test_context_bar_is_monotonic():
    from cody.ui.tui import _BRAILLE_RAMP, _context_bar

    # Each ramp step adds exactly one dot and dot positions never regress
    # (vertical-slice column fill: left column bottom-to-top, then right)
    # — pins the clean-fill property.
    prev_dots: set[int] = set()
    for i, ch in enumerate(_BRAILLE_RAMP):
        dots = {b for b in range(8) if ord(ch) & (1 << b)}
        assert len(dots) == i, (i, ch)
        assert prev_dots <= dots, (i, ch)
        prev_dots = dots

    prev = -1
    for pct in range(101):
        bar = _context_bar(pct, 12)
        dots = sum(bin(ord(ch) - 0x2800).count('1') for ch in bar if ord(ch) >= 0x2800)
        assert dots >= prev, (pct, bar)
        prev = dots


def test_format_context_track_is_dim_fill_bold():
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.ctx_estimated = False
    ui.state.ctx_used = 4000
    ui.state.ctx_limit = 8000
    segs = ui._format_context()
    assert ''.join(t for t, _ in segs) == 'ctx ' + '⣿' * 6 + '······ 3.9k/7.8k'
    track = [a for t, a in segs if t.startswith('·')]
    fill = [a for t, a in segs if t.startswith('⣿')]
    assert track and track[0] & curses.A_DIM
    assert fill and fill[0] & curses.A_BOLD


def test_format_context_budget_ladder():
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.ctx_estimated = False
    ui.state.ctx_used = 4000
    ui.state.ctx_limit = 8000
    ui.state.tok_s = 42.0
    # Rung 1 (unbudgeted): full bar + counts + rate.
    assert _ctx_text(ui) == '42.0 tok/s ctx ' + '⣿' * 6 + '······ 3.9k/7.8k'
    # Rung 2: bar 8, no tok/s.
    assert _ctx_text(ui, 30) == 'ctx ' + '⣿' * 4 + '···· 3.9k/7.8k'
    # Rung 3: bar 4 + pct.
    assert _ctx_text(ui, 12) == 'ctx ⣿⣿·· 50%'
    # Rung 4: pct only.
    assert _ctx_text(ui, 10) == 'ctx 50%'
    assert _ctx_text(ui, 0) == 'ctx 50%'


def test_format_context_no_limit_and_unknown():
    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    assert _ctx_text(ui) == 'ctx ?'
    ui.state.ctx_estimated = False
    ui.state.ctx_used = 100  # no limit known: no bar, raw count
    assert _ctx_text(ui) == 'ctx 100'
    ui.state.tok_s = 5.0
    assert _ctx_text(ui) == '5.0 tok/s ctx 100'


def test_operation_switch_clears_tok_s():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True

    ui._apply_event(UIEvent('status', {'message': 'Thinking...', 'step': 1}))
    ui._apply_event(UIEvent('usage', {
        'tok_s': 120.0, 'context_used': 100, 'context_limit': 8000, 'estimated': True,
    }))
    assert ui.state.operation == 'thinking'
    assert ui.state.tok_s == 120.0

    # First content delta switches to generating and resets the rate meter.
    ui._apply_event(UIEvent('assistant_delta', {'text': 'hi'}))
    assert ui.state.operation == 'generating'
    assert ui.state.tok_s == 0.0

    ui._apply_event(UIEvent('usage', {
        'tok_s': 30.0, 'context_used': 110, 'context_limit': 8000, 'estimated': True,
    }))
    assert ui.state.tok_s == 30.0

    # Compaction switches operation again and clears the generation rate.
    ui._apply_event(UIEvent('status', {'message': 'Compacting ▱▱▱▱▱▱▱▱▱▱', 'step': 1}))
    assert ui.state.operation == 'compacting'
    assert ui.state.tok_s == 0.0


def test_rate_only_usage_leaves_context_untouched():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True

    ui._apply_event(UIEvent('usage', {
        'context_used': 5000, 'context_limit': 8000, 'estimated': False,
    }))
    assert ui.state.ctx_used == 5000
    assert ui.state.ctx_estimated is False

    # Compaction's rate-only usage must not overwrite context numbers.
    ui._apply_event(UIEvent('usage', {'tok_s': 88.0, 'estimated': True, 'streaming': False}))
    assert ui.state.tok_s == 88.0
    assert ui.state.ctx_used == 5000
    assert ui.state.ctx_limit == 8000
    assert ui.state.ctx_estimated is False


def test_ready_keeps_last_rate_visible():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.running = True

    ui._apply_event(UIEvent('status', {'message': 'Thinking...', 'step': 1}))
    ui._apply_event(UIEvent('usage', {'tok_s': 55.0}))
    assert ui.state.tok_s == 55.0

    ui._apply_event(UIEvent('status', {'message': 'Ready'}))
    assert ui.state.operation == 'idle'
    assert ui.state.tok_s == 55.0


def test_key_resize_does_not_repeatedly_resizeterm(monkeypatch):
    import curses
    from cody.ui.tui import TuiUI

    class FakeStdscr:
        def __init__(self):
            self.resize_calls = []
            self.erase_calls = 0
            self.refresh_calls = 0

        def resize(self, h, w):
            self.resize_calls.append((h, w))

        def erase(self):
            self.erase_calls += 1

        def refresh(self):
            self.refresh_calls += 1

    resizes = []
    monkeypatch.setattr(curses, 'resizeterm', lambda h, w: resizes.append((h, w)))
    monkeypatch.setattr(curses, 'update_lines_cols', lambda: None, raising=False)

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._last_size = (24, 80)
    monkeypatch.setattr(ui, '_terminal_size', lambda _stdscr=None: (20, 60))
    stdscr = FakeStdscr()

    assert ui._check_resize(stdscr) is True
    assert resizes == [(20, 60)]
    assert stdscr.resize_calls == [(20, 60)]
    assert (stdscr.erase_calls, stdscr.refresh_calls) == (0, 0)

    # The synthetic KEY_RESIZE emitted by resizeterm must be a no-op.
    assert ui._check_resize(stdscr) is False
    ui._handle_resize(stdscr)
    ui._handle_key(curses.KEY_RESIZE, lambda *_args: True)
    assert resizes == [(20, 60)]
    assert stdscr.resize_calls == [(20, 60)]



def test_busy_run_blocks_immediate_state_changing_commands():
    from cody.ui.tui import TuiUI

    for cmd in ("/new", "/compact", "/plan", "/build"):
        ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
        ui.state.running = True
        ui.state.input_buf = cmd
        called = []

        def handler(text, ui, run_id=0, token=None):
            called.append(text)
            return True

        ui._submit_input(handler)

        assert called == [], cmd
        assert any("unavailable while an agent run is active" in line.text for line in ui.state.lines), cmd


def test_busy_run_still_allows_busy_allowed_immediate_commands():
    from cody.ui.tui import TuiUI

    for cmd in ("/help", "/context"):
        ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
        ui.state.running = True
        ui.state.input_buf = cmd
        called = []

        def handler(text, ui, run_id=0, token=None):
            called.append(text)
            return True

        ui._submit_input(handler)

        assert called == [cmd]


def test_prompt_modal_accepts_key_enter():
    import curses
    import queue
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    response_q = queue.Queue()
    ui.state.modal = {
        "kind": "prompt",
        "prompt": "Name",
        "value": "abc",
        "cursor": 3,
        "response_q": response_q,
    }

    ui._handle_modal_key(curses.KEY_ENTER)

    assert response_q.get_nowait() == "abc"
    assert ui.state.modal is None


def test_confirm_and_pick_modals_accept_key_enter():
    import curses
    import queue
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)

    confirm_q = queue.Queue()
    ui.state.modal = {
        "kind": "confirm",
        "prompt": "Allow?",
        "options": ["Yes", "No"],
        "selected": 1,
        "response_q": confirm_q,
    }
    ui._handle_modal_key(curses.KEY_ENTER)
    assert confirm_q.get_nowait() is False
    assert ui.state.modal is None

    pick_q = queue.Queue()
    ui.state.modal = {
        "kind": "pick",
        "title": "Pick",
        "options": ["a", "b"],
        "selected": 1,
        "response_q": pick_q,
    }
    ui._handle_modal_key(curses.KEY_ENTER)
    assert pick_q.get_nowait() == 1
    assert ui.state.modal is None


def test_tool_scroll_resets_only_when_a_new_item_arrives():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    for i in range(5):
        ui._apply_event(UIEvent("tool_call", {"name": f"t{i}", "arguments": "{}", "id": f"c{i}"}))
    ui.state.tool_scroll = 2

    # Updating an existing row is not a new line.
    ui._apply_event(UIEvent("tool_result", {"name": "t4", "output": "ok", "id": "c4"}))
    assert ui.state.tool_scroll == 2

    ui._apply_event(UIEvent("tool_call", {"name": "new", "arguments": "{}", "id": "c9"}))
    assert ui.state.tool_scroll == 0


def test_tool_result_detail_keeps_full_output_when_verbose():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=True)
    ui.state.active_run_id = 1

    output = "x" * 200
    ui._apply_event(UIEvent("tool_call", {"name": "file_read", "arguments": "{}", "id": "c1", "run_id": 1}))
    ui._apply_event(UIEvent("tool_result", {"name": "file_read", "output": output, "id": "c1", "run_id": 1}))

    item = ui.state.tool_strip[-1]
    assert item.status == "ok"
    # Full output preserved (not truncated to 80 chars); verbose prefix kept.
    assert item.detail.endswith(output)
    assert len(item.detail) > 80


def test_tool_result_new_item_keeps_full_output_when_verbose():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=True)

    output = "y" * 150
    ui._apply_event(UIEvent("tool_result", {"name": "grep", "output": output}))

    item = ui.state.tool_strip[-1]
    assert item.status == "ok"
    assert item.detail == output
    assert len(item.detail) == 150


def test_tool_result_detail_empty_when_not_verbose():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.state.active_run_id = 1
    ui._apply_event(UIEvent("tool_call", {"name": "file_read", "arguments": "{}", "id": "c1", "run_id": 1}))
    ui._apply_event(UIEvent("tool_result", {"name": "file_read", "output": "x" * 200, "id": "c1", "run_id": 1}))

    assert ui.state.tool_strip[-1].detail == ""


def test_tool_strip_truncates_to_current_width_and_expands_on_resize():
    from collections import defaultdict

    from cody.ui.tui import ToolStripItem, TuiUI

    class StripScreen:
        def __init__(self, h, w):
            self.h, self.w = h, w
            self.rows = [[" "] * w for _ in range(h)]

        def erase(self):
            self.rows = [[" "] * self.w for _ in range(self.h)]

        def addnstr(self, y, x, text, limit, attr=None):
            if 0 <= y < self.h:
                for i, ch in enumerate(str(text)[:limit]):
                    if 0 <= x + i < self.w:
                        self.rows[y][x + i] = ch

        def addch(self, y, x, ch, attr=None):
            pass

        def move(self, y, x):
            pass

        def refresh(self):
            pass

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, 80)
    # 300-char tail: far wider than any strip, so only draw-time width matters.
    cmd = "PYTHONPATH=src python -m pytest " + "x" * 300
    ui._append_tool_item(ToolStripItem(name="run_shell", status="ok", detail=cmd))

    def strip_line(width):
        ui._terminal_size = lambda stdscr=None: (24, width)
        screen = StripScreen(24, width)
        ui._draw(screen)
        return next("".join(row) for row in screen.rows if "run_shell" in "".join(row))

    # Narrow frame (w=80): inner width is w-6=74 starting at x=3; the line
    # is clipped to exactly that width with an ellipsis cue.
    line80 = strip_line(80)
    seg = line80[3:3 + 74]
    assert len(seg) == 74
    assert seg.rstrip().endswith("…")
    # ~61 command chars fit: the marker/name prefix eats 12, the ellipsis 1.
    assert "x" * 25 in seg
    assert "x" * 40 not in seg

    # Same stored state, wider frame (w=120): more of the command shows —
    # resize re-truncates from the untouched stored detail.
    line120 = strip_line(120)
    seg2 = line120[3:3 + 114]
    assert len(seg2) == 114
    assert seg2.rstrip().endswith("…")
    assert "x" * 60 in seg2
    assert "x" * 90 not in seg2
    # The stored detail itself was never modified by drawing.
    assert ui.state.tool_strip[-1].detail == cmd


def test_tool_view_shows_older_items_and_clamps():
    from cody.ui.tui import ToolStripItem, TuiUI

    items = [ToolStripItem(name=str(i)) for i in range(10)]

    view, scroll = TuiUI._tool_view(items, 3, 0)
    assert [i.name for i in view] == ["7", "8", "9"]
    assert scroll == 0

    view, scroll = TuiUI._tool_view(items, 3, 2)
    assert [i.name for i in view] == ["5", "6", "7"]
    assert scroll == 2

    view, scroll = TuiUI._tool_view(items, 3, 99)
    assert [i.name for i in view] == ["0", "1", "2"]
    assert scroll == 7

    view, scroll = TuiUI._tool_view(items, 3, -5)
    assert [i.name for i in view] == ["7", "8", "9"]
    assert scroll == 0

    assert TuiUI._tool_view([], 3, 0) == ([], 0)


def test_wheel_over_tools_scrolls_tools_not_transcript():
    from cody.ui.tui import ToolStripItem, TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.state.tool_strip = [ToolStripItem(name=str(i)) for i in range(6)]
    ui.state.tool_scroll = 0
    ui.state.scroll = 0
    ui._tool_box_rect = (1, 5, 20, 5)
    ui._tool_visible_rows = 3

    ui._last_mouse_xy = (2, 6)
    for _ in range(10):
        ui._handle_wheel(True)
    assert ui.state.tool_scroll == 3  # clamped to oldest
    assert ui.state.scroll == 0

    ui._handle_wheel(False)
    assert ui.state.tool_scroll == 2
    assert ui.state.scroll == 0

    # Outside the Tools strip: the transcript scrolls only when the pointer
    # is inside the Output box (here it sits above the strip).
    ui._output_box_rect = (1, 1, 78, 3)
    ui._last_mouse_xy = (50, 6)
    ui._handle_wheel(True)
    assert ui.state.tool_scroll == 2
    assert ui.state.scroll == 0

    ui._last_mouse_xy = (50, 2)
    ui._handle_wheel(True)
    assert ui.state.tool_scroll == 2
    assert ui.state.scroll == 3


def test_wheel_scrolls_transcript_while_ask_box_is_open():
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    response_q: queue.Queue[str | None] = queue.Queue()
    ui._apply_event(UIEvent("modal", {
        "kind": "ask", "title": "Ask user", "question": "Which one?",
        "response_q": response_q,
    }))
    ui.state.modal["question_rows"] = 50
    ui._ask_box_rect = (1, 10, 20, 4)
    ui._output_box_rect = (1, 1, 20, 8)
    ui.state.scroll = 0

    # Pointer outside the ask box: the transcript scrolls, the question does not.
    ui._last_mouse_xy = (5, 2)
    ui._handle_wheel(True)
    ui._handle_wheel(True)
    assert ui.state.scroll == 6
    assert ui.state.modal.get("question_top", 0) == 0

    # Pointer over the ask box: the question scrolls, the transcript does not.
    ui._last_mouse_xy = (5, 11)
    ui._handle_wheel(False)
    assert ui.state.modal["question_top"] == 3
    assert ui.state.scroll == 6

    # No pointer position known: still scroll the transcript (Output box),
    # not the question — the ask box auto-fits the question, so a question
    # scroll would clamp at 0 and look dead.
    ui._last_mouse_xy = None
    ui._handle_wheel(False)
    assert ui.state.scroll == 3
    assert ui.state.modal["question_top"] == 3  # question did not move

    # Pointer outside every box (header row, status/input area): nothing
    # scrolls while the ask box is open.
    ui._last_mouse_xy = (5, 0)
    ui._handle_wheel(True)
    ui._last_mouse_xy = (5, 20)
    ui._handle_wheel(False)
    assert ui.state.scroll == 3
    assert ui.state.modal["question_top"] == 3

    # Rects not recorded (pre-first-draw): the pointer can't be verified
    # inside the Output box, so nothing scrolls.
    ui._ask_box_rect = None
    ui._output_box_rect = None
    ui._last_mouse_xy = (5, 2)
    ui._handle_wheel(True)
    assert ui.state.scroll == 3
    assert ui.state.modal["question_top"] == 3


def test_mouse_wheel_dispatched_while_ask_modal_is_open():
    """ncurses delivers wheel events as curses.KEY_MOUSE (it consumes the raw
    SGR sequence). _dispatch_key must route them to the modal-aware wheel
    handler even while a modal is open — not drop them in _handle_modal_key."""
    response_q: queue.Queue[str | None] = queue.Queue()
    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui._apply_event(UIEvent("modal", {
        "kind": "ask", "title": "Ask user", "question": "Which one?",
        "response_q": response_q,
    }))
    ui.state.modal["question_rows"] = 50
    ui._ask_box_rect = (1, 10, 20, 4)
    ui._output_box_rect = (1, 1, 20, 8)
    ui.state.scroll = 0
    handler = lambda *_args, **_kwargs: True

    wheel_up = getattr(curses, "BUTTON4_PRESSED", 0) or 0x80000
    wheel_down = getattr(curses, "BUTTON5_PRESSED", 0) or 0x8000000
    orig_getmouse = curses.getmouse
    try:
        # Pointer over the Output box: the transcript scrolls.
        curses.getmouse = lambda: (0, 5, 2, 0, wheel_up)
        ui._dispatch_key(curses.KEY_MOUSE, handler)
        assert ui.state.scroll == 3
        assert ui.state.modal.get("question_top", 0) == 0

        # Pointer over the ask box: the question scrolls instead.
        curses.getmouse = lambda: (0, 5, 11, 0, wheel_down)
        ui._dispatch_key(curses.KEY_MOUSE, handler)
        assert ui.state.modal["question_top"] == 3
        assert ui.state.scroll == 3

        # Pointer outside every box: nothing scrolls.
        curses.getmouse = lambda: (0, 5, 20, 0, wheel_up)
        ui._dispatch_key(curses.KEY_MOUSE, handler)
        assert ui.state.scroll == 3
        assert ui.state.modal["question_top"] == 3
    finally:
        curses.getmouse = orig_getmouse


class _DrawScreen:
    """Minimal stdscr fake for full _draw tests: captures drawn characters."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.rows = [[" "] * w for _ in range(h)]

    def erase(self):
        self.rows = [[" "] * self.w for _ in range(self.h)]

    def addnstr(self, y, x, text, limit, attr=0):
        if 0 <= y < self.h:
            for i, ch in enumerate(str(text)[:limit]):
                if 0 <= x + i < self.w:
                    self.rows[y][x + i] = ch

    def addch(self, y, x, ch, attr=None):
        if isinstance(ch, int):
            try:
                ch = chr(ch)
            except ValueError:
                ch = "+"
        if 0 <= y < self.h and 0 <= x < self.w:
            self.rows[y][x] = ch

    def move(self, y, x):
        pass

    def getmaxyx(self):
        return (self.h, self.w)

    def refresh(self):
        pass


def test_draw_records_output_rect_and_routes_wheel_by_real_geometry():
    # End-to-end: _draw records _output_box_rect from the real layout and
    # _handle_wheel routes by it — with the ask box open, only the Output
    # box scrolls the transcript; the header, status line, and input box
    # do not.
    from collections import defaultdict

    ui, _ = _ask_modal_ui(["Alpha"])
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, 80)
    screen = _DrawScreen(24, 80)
    ui._draw(screen)

    # The recorded rect matches the actually drawn Output box: label row
    # down to the row above the Ask box.
    rows = ["".join(row) for row in screen.rows]
    out_row = next(i for i, row in enumerate(rows) if " Output " in row)
    ask_row = next(i for i, row in enumerate(rows) if " Ask user " in row)
    assert ui._output_box_rect == (1, out_row, 78, ask_row - out_row)

    # Exhaustive: across every terminal row, the transcript scrolls only
    # for rows inside the recorded Output rect.
    ox, oy, ow, oh = ui._output_box_rect
    for y in range(24):
        ui.state.scroll = 0
        ui._last_mouse_xy = (40, y)
        ui._handle_wheel(True)
        inside = ox <= 40 < ox + ow and oy <= y < oy + oh
        assert ui.state.scroll == (3 if inside else 0), f"row {y}"


def test_normal_mode_wheel_scrolls_transcript_only_inside_output_rect():
    # No modal open: the transcript scrolls only when the pointer is inside
    # the recorded Output box rect; the header, status line, and input box
    # do not. An unknown pointer position keeps the transcript fallback.
    from collections import defaultdict
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, 80)
    screen = _DrawScreen(24, 80)
    ui._draw(screen)

    rows = ["".join(row) for row in screen.rows]
    out_row = next(i for i, row in enumerate(rows) if " Output " in row)
    assert " Input " in "".join(rows), "input box should be drawn"
    assert ui._output_box_rect is not None
    ox, oy, ow, oh = ui._output_box_rect
    assert oy == out_row

    # Exhaustive: across every terminal row, the transcript scrolls only
    # for rows inside the recorded Output rect.
    for y in range(24):
        ui.state.scroll = 0
        ui._last_mouse_xy = (40, y)
        ui._handle_wheel(True)
        inside = ox <= 40 < ox + ow and oy <= y < oy + oh
        assert ui.state.scroll == (3 if inside else 0), f"row {y}"

    # Unknown pointer position: the fallback keeps the wheel functional.
    ui.state.scroll = 0
    ui._last_mouse_xy = None
    ui._handle_wheel(True)
    assert ui.state.scroll == 3


def test_sgr_and_x10_wheel_sequences_record_coordinates():
    from cody.ui.tui import TuiUI

    class SeqStdscr:
        def __init__(self, chars):
            self.chars = iter(chars)

        def nodelay(self, _flag):
            pass

        def get_wch(self):
            try:
                return next(self.chars)
            except StopIteration:
                return None

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)

    # ESC [ < 64 ; 10 ; 5 M  -> wheel up at 1-based (10, 5)
    seq = ["[", "<", "6", "4", ";", "1", "0", ";", "5", "M"]
    assert ui._read_escape_sequence(SeqStdscr(seq)) == "SCROLL_UP"
    assert ui._last_mouse_xy == (9, 4)
    ui.executor.shutdown(wait=False, cancel_futures=True)

    # ESC [ M ` * %  -> X10 wheel up at 1-based (10, 5)
    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    seq = ["[", "M", "`", "*", "%"]
    assert ui._read_escape_sequence(SeqStdscr(seq)) == "SCROLL_UP"
    assert ui._last_mouse_xy == (9, 4)
    ui.executor.shutdown(wait=False, cancel_futures=True)


def test_reasoning_events_follow_new_steps_and_reset():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui._apply_event(UIEvent("status", {"message": "Thinking...", "step": 1}))
    assert ui.state.operation == "thinking"

    ui._apply_event(UIEvent("reasoning_delta", {"text": "old "}))
    ui._apply_event(UIEvent("reasoning_delta", {"text": "thought"}))
    assert ui.state.reasoning == "old thought"

    # Same-step prompt progress must not clear the buffer.
    ui._apply_event(UIEvent("status", {"message": "Thinking ▰▱▱", "step": 1, "prompt_progress": {}}))
    assert ui.state.reasoning == "old thought"

    # A new model turn clears it.
    ui._apply_event(UIEvent("status", {"message": "Thinking...", "step": 2}))
    assert ui.state.reasoning == ""

    ui._apply_event(UIEvent("reasoning_delta", {"text": "next"}))
    assert ui.state.reasoning == "next"
    ui._apply_event(UIEvent("reasoning_reset", {}))
    assert ui.state.reasoning == ""

    ui._apply_event(UIEvent("reasoning_delta", {"text": "x"}))
    ui._apply_event(UIEvent("done", {}))
    assert ui.state.reasoning == ""


def test_reasoning_rows_show_newest_wrapped_lines():
    from cody.ui.tui import TuiUI

    rows = TuiUI._reasoning_rows("one two three four five", 9, 2)
    assert rows == ["three", "four five"]
    assert TuiUI._reasoning_rows("", 9, 2) == []
    assert TuiUI._reasoning_rows("text", 9, 0) == []


def test_thinking_box_waits_for_reasoning_text():
    from collections import defaultdict

    from cody.ui.tui import TuiUI

    assert TuiUI._thinking_visible("thinking", "") is False
    assert TuiUI._thinking_visible("thinking", "   \n") is False
    assert TuiUI._thinking_visible("thinking", "pondering") is True
    assert TuiUI._thinking_visible("generating", "pondering") is False

    class Screen:
        def __init__(self, h, w):
            self.h, self.w = h, w
            self.rows = [[" "] * w for _ in range(h)]

        def erase(self):
            self.rows = [[" "] * self.w for _ in range(self.h)]

        def addnstr(self, y, x, text, limit, attr=0):
            if 0 <= y < self.h:
                for i, ch in enumerate(str(text)[:limit]):
                    if 0 <= x + i < self.w:
                        self.rows[y][x + i] = ch

        def addch(self, y, x, ch, attr=0):
            if isinstance(ch, int):
                try:
                    ch = chr(ch)
                except ValueError:
                    ch = "+"
            if 0 <= y < self.h and 0 <= x < self.w:
                self.rows[y][x] = ch

        def move(self, y, x):
            pass

        def refresh(self):
            pass

    def rendered(ui):
        screen = Screen(24, 80)
        ui._draw(screen)
        return "\n".join("".join(row) for row in screen.rows)

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, 80)
    ui.state.running = True
    ui.state.status = "Working..."
    ui.state.operation = "thinking"

    # Prefill: the status line owns the spinner, so no duplicate box.
    ui.state.reasoning = ""
    assert "Thinking" not in rendered(ui)

    # Actual reasoning text opens the box.
    ui.state.reasoning = "pondering the request"
    text = rendered(ui)
    assert "Thinking" in text
    assert "pondering the request" in text


class AskModalStdscr:
    """Minimal curses window stand-in for ask-modal draw tests."""

    def __init__(self, h=24, w=80):
        self.h, self.w = h, w
        self.writes = {}
        # Ordered log of draw ops so tests can assert what happened last
        # (e.g. the text-mode cursor move must come after the hint write).
        self.ops = []

    def getmaxyx(self):
        return (self.h, self.w)

    def addnstr(self, y, x, text, limit, attr=None):
        self.writes[(y, x)] = text[:limit]
        self.ops.append(("addnstr", y, x))

    def addch(self, y, x, ch, attr=None):
        self.ops.append(("addch", y, x))

    def move(self, y, x):
        self.ops.append(("move", y, x))


def _ask_modal_ui(choices: list[str], question: str = 'Pick one?'):
    import queue
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    # _init_colors only runs inside the curses loop; provide the styles the
    # ask box reads.
    ui.styles = {"modal": 0, "modal_border": 0, "modal_selected": 0, "prompt_dim": 0, "user_box_body": 0}
    response_q: queue.Queue = queue.Queue()
    ui._apply_event(UIEvent('modal', {
        'kind': 'ask', 'title': 'Ask user', 'question': question,
        'choices': choices, 'response_q': response_q,
    }))
    return ui, response_q


def _draw_ask_strip(ui, stdscr, y0=2, x0=2):
    """Draw the ask modal the way _draw does: a strip box, never an overlay."""
    box_w = max(10, stdscr.w - 2)
    inner_w = max(10, box_w - 4)
    desired = ui._ask_desired_height(ui.state.modal, inner_w)
    available = stdscr.h - y0 - 4  # leave rows for status/input below
    box_h = max(5, min(desired, available))
    ui._draw_ask_box(stdscr, ui.state.modal, y0, x0, box_w, box_h)


def test_ask_modal_wraps_long_choices():
    long_choice = (
        "This is a very long choice that should wrap across multiple lines "
        "inside the ask modal box instead of being cut off"
    )
    ui, _ = _ask_modal_ui(['Short', long_choice, 'Other'])
    stdscr = AskModalStdscr(h=24, w=80)
    _draw_ask_strip(ui, stdscr)

    # Content rows are drawn at x0 + 2 (x0 = 2 in the test helper).
    rows = [text.rstrip() for (y, x), text in stdscr.writes.items() if x == 4]
    joined = "\n".join(rows)
    # Every word of the long choice is rendered; nothing is hard-truncated.
    for word in long_choice.split():
        assert word in joined
    # The choice spans multiple wrapped rows (first row has the opening
    # words, the continuation has the closing ones).
    long_rows = [
        row for row in rows
        if any(word in row for word in ("This", "very", "long", "inside", "modal", "cut off"))
    ]
    assert len(long_rows) >= 2


def test_ask_modal_wrapped_choice_continuation_aligns_under_text():
    long_choice = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
    ui, _ = _ask_modal_ui(['Short', long_choice, 'Other'])
    stdscr = AskModalStdscr(h=24, w=80)
    _draw_ask_strip(ui, stdscr)

    rows = {y: text for (y, x), text in stdscr.writes.items() if x == 4}
    first_y = next(y for y, text in sorted(rows.items()) if "2. " in text)
    first = rows[first_y]
    text_col = 2 + len("2. ")  # marker (2 chars) + number prefix (3 chars)
    # The first row's choice text starts at that column...
    assert first[text_col:].strip()
    # ...and the continuation row below is indented to the same column.
    cont = rows.get(first_y + 1)
    assert cont is not None
    assert cont[:text_col] == " " * text_col
    assert cont[text_col:].strip()


def test_ask_text_mode_cursor_move_is_last_draw_op():
    ui, _ = _ask_modal_ui(["Short", "Other"])
    modal = ui.state.modal
    modal["text_mode"] = True
    modal["value"] = "hello world"
    modal["cursor"] = 5
    stdscr = AskModalStdscr(h=24, w=80)
    _draw_ask_strip(ui, stdscr)

    # Regression: the hint line's addnstr used to run after the cursor move,
    # so every refresh parked the hardware cursor at the box's bottom-right.
    assert stdscr.ops[-1][0] == "move"
    _, cy, cx = stdscr.ops[-1]
    question_h = int(modal.get("question_rows", 1))
    assert question_h == 1
    # _draw_ask_strip uses y0=2, x0=2; answer row 0, "> " prefix, cursor 5.
    assert (cy, cx) == (2 + 1 + question_h, 2 + 2 + 2 + 5)
    # The hint line really was drawn (so the move is genuinely last).
    hint_y = 2 + 1 + question_h + 3
    assert ("addnstr", hint_y, 4) in stdscr.ops


def test_ask_text_mode_cursor_stays_in_box_for_wrapped_value():
    ui, _ = _ask_modal_ui(["Short", "Other"])
    modal = ui.state.modal
    modal["text_mode"] = True
    modal["value"] = "word " * 30
    modal["cursor"] = len(modal["value"])
    stdscr = AskModalStdscr(h=24, w=40)
    _draw_ask_strip(ui, stdscr)

    assert stdscr.ops[-1][0] == "move"
    _, cy, cx = stdscr.ops[-1]
    question_h = int(modal.get("question_rows", 1))
    # Cursor row is inside the answer window (answer_h = 3 at this size).
    assert 2 + 1 + question_h <= cy < 2 + 1 + question_h + 3
    # Cursor column stays inside the box (box_w = w - 2).
    assert 2 + 2 <= cx <= 2 + 38 - 2


def test_header_shows_version_next_to_brand():
    from collections import defaultdict

    from cody import __version__
    from cody.ui.tui import TuiUI

    class HeaderScreen:
        def __init__(self, h=24, w=80):
            self.h, self.w = h, w
            self.rows = [[" "] * w for _ in range(h)]

        def getmaxyx(self):
            return (self.h, self.w)

        def erase(self):
            self.rows = [[" "] * self.w for _ in range(self.h)]

        def addnstr(self, y, x, text, limit, attr=None):
            if 0 <= y < self.h:
                for i, ch in enumerate(str(text)[:limit]):
                    if 0 <= x + i < self.w:
                        self.rows[y][x + i] = ch

        def addch(self, y, x, ch, attr=None):
            if isinstance(ch, int):
                try:
                    ch = chr(ch)
                except ValueError:
                    ch = "+"
            if 0 <= y < self.h and 0 <= x < self.w:
                self.rows[y][x] = ch

        def move(self, y, x):
            pass

        def refresh(self):
            pass

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, 80)
    screen = HeaderScreen()
    ui._draw(screen)

    line0 = "".join(screen.rows[0])
    brand = f"cody v{__version__}"
    assert brand in line0
    # The mode badge follows the brand with a single-space separator.
    idx = line0.index(brand)
    tail = line0[idx + len(brand):].lstrip(" ")
    assert tail.startswith(ui.state.mode.upper())


def test_modality_icons_glyphs():
    from cody.ui.tui import modality_icons

    assert modality_icons({"text", "image"}) == " 📝 📷"
    assert modality_icons({"text"}) == " 📝"
    assert modality_icons({"audio", "video"}) == " 🎤 🎬"
    assert modality_icons(set()) == ""
    assert modality_icons(None) == ""
    # Stable order regardless of set iteration order.
    assert modality_icons({"image", "text"}) == " 📝 📷"


def test_header_shows_modality_icons_next_to_model():
    from collections import defaultdict

    from cody.ui.tui import TuiUI

    class HeaderScreen:
        def __init__(self, h=24, w=100):
            self.h, self.w = h, w
            self.rows = [[" "] * w for _ in range(h)]

        def getmaxyx(self):
            return (self.h, self.w)

        def erase(self):
            self.rows = [[" "] * self.w for _ in range(self.h)]

        def addnstr(self, y, x, text, limit, attr=None):
            if 0 <= y < self.h:
                for i, ch in enumerate(str(text)[:limit]):
                    if 0 <= x + i < self.w:
                        self.rows[y][x + i] = ch

        def addch(self, y, x, ch, attr=None):
            if isinstance(ch, int):
                try:
                    ch = chr(ch)
                except ValueError:
                    ch = "+"
            if 0 <= y < self.h and 0 <= x < self.w:
                self.rows[y][x] = ch

        def move(self, y, x):
            pass

        def refresh(self):
            pass

    ui = TuiUI(model="Qwen4-35B-A3B", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (24, 100)
    ui.state.modalities = {"text", "image"}
    screen = HeaderScreen()
    ui._draw(screen)

    line0 = "".join(screen.rows[0])
    # Icons render immediately right of the model name.
    assert "Qwen4-35B-A3B 📝 📷" in line0

    # No modalities -> no glyphs, model name renders as before.
    ui.state.modalities = set()
    screen = HeaderScreen()
    ui._draw(screen)
    line0 = "".join(screen.rows[0])
    assert "Qwen4-35B-A3B 📝" not in line0
    assert "Qwen4-35B-A3B" in line0


def test_models_modal_body_shows_icons_for_current_model():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    modal = {
        "kind": "models",
        "prompt": "Select model",
        "models": ["a", "b"],
        "selected": 0,
        "current": "a",
        "icons": {"a": " 📝 📷", "b": ""},
    }
    _title, _items, body = TuiUI._modal_body(modal)
    joined = "\n".join(body)
    assert "a 📝 📷 (current)" in joined
    assert "b" in joined


def test_ask_modal_wrapped_choices_submit_still_works():
    import curses

    long_choice = "a long choice " * 10
    ui, response_q = _ask_modal_ui(['Short', long_choice, 'Other'])
    _draw_ask_strip(ui, AskModalStdscr())

    ui._handle_modal_key('2')
    assert response_q.get_nowait() == long_choice

    ui2, response_q2 = _ask_modal_ui(['Short', long_choice, 'Other'])
    ui2._handle_modal_key(curses.KEY_DOWN)
    ui2._handle_modal_key('\n')
    assert response_q2.get_nowait() == long_choice


def test_ask_modal_wrapped_choice_selection_stays_visible():
    import curses

    choices = [
        f"Choice number {i} with a fairly long description that wraps onto extra rows"
        for i in range(1, 9)
    ]
    ui, _ = _ask_modal_ui(choices)
    # Short terminal: only a few wrapped choice rows fit at once.
    stdscr = AskModalStdscr(h=14, w=60)

    ui._handle_modal_key(curses.KEY_DOWN)
    ui._handle_modal_key(curses.KEY_DOWN)
    _draw_ask_strip(ui, stdscr)

    rows = [text for (y, x), text in stdscr.writes.items() if x == 4]
    joined = "\n".join(rows)
    # The selected choice (3) is scrolled into view.
    assert "Choice number 3" in joined


def test_ask_modal_question_wraps():
    long_question = (
        "This is a long question that should wrap across multiple lines "
        "in the ask modal box"
    )
    ui, _ = _ask_modal_ui(['Short', 'Other'], question=long_question)
    stdscr = AskModalStdscr(h=24, w=40)
    _draw_ask_strip(ui, stdscr)

    rows = [text.rstrip() for (y, x), text in stdscr.writes.items() if x == 4]
    joined = "\n".join(rows)
    for word in long_question.split():
        assert word in joined


def test_strip_heights_stack_thinking_above_tools():
    from cody.ui.tui import TuiUI

    # Plenty of room: Tools maxes at 5 rows, Thinking at 4.
    assert TuiUI._strip_heights(20, 1, 10, True) == (5, 4, 0)
    assert TuiUI._strip_heights(20, 1, 10, False) == (5, 0, 0)
    assert TuiUI._strip_heights(20, 1, 0, True) == (0, 4, 0)

    # Tight: keep tools, drop thinking first.
    assert TuiUI._strip_heights(10, 1, 10, True) == (5, 0, 0)

    # Very tight: no strips, output keeps at least 4 rows.
    assert TuiUI._strip_heights(6, 1, 10, True) == (0, 0, 0)


def test_strip_heights_ask_box_takes_thinking_slot():
    from cody.ui.tui import TuiUI

    # The ask box stacks above Tools like the Thinking box, at its desired height.
    assert TuiUI._strip_heights(20, 1, 2, False, 10) == (4, 0, 10)

    # Tight terminals still show the ask box: the run is blocked until answered.
    assert TuiUI._strip_heights(10, 1, 0, False, 10) == (0, 0, 8)

    # Very tight: the box shrinks toward the 3-row floor but keeps >=1 row
    # for the output box so it can never cover the transcript.
    assert TuiUI._strip_heights(6, 1, 0, False, 10) == (0, 0, 4)
    assert TuiUI._strip_heights(5, 1, 0, False, 10) == (0, 0, 3)


def test_ask_box_never_covers_transcript_on_short_terminal():
    from collections import defaultdict
    import queue

    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    class Screen:
        def __init__(self, h, w):
            self.h, self.w = h, w
            self.rows = [[" "] * w for _ in range(h)]

        def getmaxyx(self):
            return (self.h, self.w)

        def erase(self):
            self.rows = [[" "] * self.w for _ in range(self.h)]

        def addnstr(self, y, x, text, limit, attr=0):
            if 0 <= y < self.h:
                for i, ch in enumerate(str(text)[:limit]):
                    if 0 <= x + i < self.w:
                        self.rows[y][x + i] = ch

        def addch(self, y, x, ch, attr=0):
            if isinstance(ch, int):
                try:
                    ch = chr(ch)
                except ValueError:
                    ch = "+"
            if 0 <= y < self.h and 0 <= x < self.w:
                self.rows[y][x] = ch

        def move(self, y, x):
            pass

        def refresh(self):
            pass

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.styles = defaultdict(int)
    ui._terminal_size = lambda stdscr=None: (10, 80)
    ui._add_line("context line", "assistant")
    # Two input lines make the input box tall, leaving the ask box the
    # tightest realistic vertical space on a minimum-size terminal.
    ui.state.input_buf = "one\ntwo"
    response_q = queue.Queue()
    ui._apply_event(UIEvent("modal", {
        "kind": "ask", "title": "Ask user", "question": "Which one?",
        "choices": ["Alpha", "Beta"], "response_q": response_q,
    }))

    screen = Screen(10, 80)
    ui._draw(screen)
    rows = ["".join(row) for row in screen.rows]

    # Header intact and the ask box starts below the output box (row >= 2),
    # never over the header or transcript.
    assert "cody" in rows[0]
    ask_y = next(y for y, row in enumerate(rows) if "Ask user" in row)
    assert ask_y >= 2
    assert any("Which one?" in row for row in rows[ask_y:])
    ui.executor.shutdown(wait=False, cancel_futures=True)


# --- bracketed paste (short-term #5) ---


class _SeqStdscr:
    """Fake curses window that yields a fixed sequence of characters."""

    def __init__(self, chars):
        self._chars = list(chars)

    def nodelay(self, _flag):
        pass

    def get_wch(self):
        if self._chars:
            return self._chars.pop(0)
        raise curses.error("no input")


def test_escape_sequence_parser_detects_paste_markers():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    # The leading ESC is consumed by the caller; these are the bytes after it.
    # ESC [ 2 0 0 ~  -> paste start.
    assert ui._read_escape_sequence(_SeqStdscr(["[", "2", "0", "0", "~"])) == "PASTE_START"
    # ESC [ 2 0 1 ~  -> paste end.
    assert ui._read_escape_sequence(_SeqStdscr(["[", "2", "0", "1", "~"])) == "PASTE_END"


def test_read_paste_returns_multiline_content_verbatim():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    content = "line one\nline two\nline three"
    chars = list(content) + ["\x1b", "[", "2", "0", "1", "~"]
    assert ui._read_paste(_SeqStdscr(chars)) == content


def test_insert_pasted_multiline_does_not_submit():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.state.input_buf = "prefix "
    ui.state.cursor = len("prefix ")
    ui._insert_pasted("line one\nline two")
    # Newlines are inserted verbatim into the buffer; nothing is submitted/cleared.
    assert ui.state.input_buf == "prefix line one\nline two"
    assert ui.state.cursor == len("prefix line one\nline two")


def test_insert_pasted_targets_text_modal_value():
    import queue
    from cody.ui.base import UIEvent
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    response_q = queue.Queue()
    ui._apply_event(UIEvent("modal", {
        "kind": "ask", "question": "Q?", "choices": [], "response_q": response_q,
    }))
    assert ui.state.modal["text_mode"] is True
    ui._insert_pasted("a\nb")
    assert ui.state.modal["value"] == "a\nb"
    assert ui.state.modal["cursor"] == 3


def test_insert_pasted_ignored_for_selection_modal():
    import queue
    from cody.ui.base import UIEvent
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    response_q = queue.Queue()
    ui._apply_event(UIEvent("modal", {
        "kind": "confirm", "prompt": "Allow?", "response_q": response_q,
    }))
    before = ui.state.modal["selected"]
    ui._insert_pasted("ignored")
    # Selection modals keep their state; paste is ignored.
    assert ui.state.modal["selected"] == before
    assert "value" not in ui.state.modal


def test_run_disables_bracketed_paste_on_exit(monkeypatch):
    import sys
    import cody.ui.tui as tui

    written = []
    monkeypatch.setattr(sys.stdout, "write", lambda s: written.append(s))
    monkeypatch.setattr(sys.stdout, "flush", lambda: None)
    monkeypatch.setattr(tui.curses, "wrapper", lambda _main: 0)

    ui = tui.TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    assert ui.run(lambda *_args: False) == 0
    assert any(tui.BRACKETED_PASTE_DISABLE in chunk for chunk in written)


def test_regular_newline_still_submits():
    from cody.ui.tui import TuiUI

    ui = TuiUI(model="m", base_url="http://x/v1", cwd=".", verbose=False)
    ui.state.input_buf = "/help"
    called = []

    def handler(text, ui, run_id=0, token=None):
        called.append(text)
        return True

    ui._handle_key("\n", handler)
    assert called == ["/help"]


def test_tool_diff_event_renders_summary_line_only():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._apply_event(UIEvent('tool_diff', {'diff': {
        'path': 'src/a.py', 'added': 1, 'removed': 1,
        'hunks': [{'old_start': 2, 'new_start': 2, 'gap_before': False,
                   'lines': ['   2 |  keep', '   3 |-old', '   3 |+new']}],
    }}))

    texts = [l.text for l in ui.state.lines]
    roles = [l.role for l in ui.state.lines]
    # The summary line is shown...
    assert any('src/a.py (+1 −1)' in t for t in texts)
    assert 'diff_meta' in roles
    # ...and the per-hunk lines are NOT rendered (too noisy — 0.102.3).
    assert not any(r in ('diff_add', 'diff_del', 'diff_ctx', 'diff_gap') for r in roles)
    assert len(ui.state.lines) == 1


def test_tool_diff_event_ignores_hunks_entirely():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._apply_event(UIEvent('tool_diff', {'diff': {
        'path': 'b.txt', 'added': 2, 'removed': 2,
        'hunks': [
            {'old_start': 3, 'new_start': 3, 'gap_before': False, 'lines': ['   3 |-a']},
            {'old_start': 18, 'new_start': 18, 'gap_before': True, 'lines': ['  18 |+b']},
        ],
    }}))

    # Only the header, regardless of hunk content or gap markers.
    assert len(ui.state.lines) == 1
    assert any('b.txt (+2 −2)' in l.text for l in ui.state.lines)


def test_tool_diff_event_missing_diff_is_ignored():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    before = len(ui.state.lines)
    ui._apply_event(UIEvent('tool_diff', {}))  # no 'diff' key
    assert len(ui.state.lines) == before


def test_cancelled_event_notice_without_queue():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui._apply_event(UIEvent('cancelled', {}))
    texts = [l.text for l in ui.state.lines]
    # Three-part notice: stopped + kept, and a prompt to continue (nothing queued).
    assert any('Stopped. Completed work is kept' in t and 'type a message to continue' in t for t in texts)


def test_cancelled_event_notice_with_queued_redirect():
    from cody.ui.tui import TuiUI
    from cody.ui.base import UIEvent

    ui = TuiUI(model='m', base_url='http://x/v1', cwd='.', verbose=False)
    ui.state.pending_prompts.append('do this instead')
    ui._apply_event(UIEvent('cancelled', {}))
    texts = [l.text for l in ui.state.lines]
    # A queued redirect is acknowledged and will run next.
    assert any('Stopped. Completed work is kept' in t and 'queued message next' in t for t in texts)