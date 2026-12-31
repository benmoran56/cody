"""End-to-end TUI smoke test using a real curses terminal and a fake llama.cpp server.

Run manually with::

    PYTHONPATH=src python tests/tui_smoke.py

This is intentionally a standalone script rather than a pytest test: it needs a
PTY, a live subprocess, and a local HTTP server. None of that belongs in the
fast unit-test suite.
"""
from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
SPINNER_CHARS = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
TABLE_LONG_VALUE = 'averylongvaluethatneedstruncationwhentheterminalisnarrowandonlyappearsagainafterawideresize'


class FakeLlamaHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    requests: list[str] = []
    payloads: list[dict] = []
    retry_attempts = 0
    midstream_attempts = 0

    def log_message(self, *_args):
        pass

    def _send_json(self, obj):
        raw = json.dumps(obj).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith('/v1/models'):
            self._send_json({
                'object': 'list',
                'data': [{
                    'id': 'fake-model',
                    'object': 'model',
                    'meta': {'n_ctx': 8192, 'n_ctx_train': 32768},
                }],
            })
            return
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        payload = json.loads(self.rfile.read(length) or b'{}')
        self.payloads.append(payload)
        messages = payload.get('messages', [])
        user_text = ''
        last_user_idx = -1
        for i, m in enumerate(messages):
            if m.get('role') == 'user' and isinstance(m.get('content'), str):
                user_text = m['content']
                last_user_idx = i
        # Compaction requests are recognized by a stable marker from
        # COMPACTION_TEMPLATE (present in every compaction system prompt,
        # initial and anchored-update alike). Keeping this in sync matters:
        # a missed match makes the fake answer /compact almost instantly and
        # turns the "queued during /compact" step below into a race.
        is_compact = any(
            isinstance(m.get('content'), str) and 'Return only the structured summary in the format below' in m['content']
            for m in messages
        )
        has_ask_result = any(
            m.get('role') == 'tool' and m.get('name') == 'ask_user'
            for m in messages[last_user_idx + 1:]
        )
        kind = 'compact' if is_compact else (
            'ask_other_result' if ('ASK_OTHER' in user_text and has_ask_result) else (
                'ask_other' if 'ASK_OTHER' in user_text else (
                    'ask_choices_result' if ('ASK_CHOICES' in user_text and has_ask_result) else (
                        'ask_choices' if 'ASK_CHOICES' in user_text else (
                            'ask_skip_result' if ('ASK_SKIP' in user_text and has_ask_result) else (
                                'ask_skip' if 'ASK_SKIP' in user_text else (
                                    'ask_result' if ('ASK' in user_text and has_ask_result) else (
                                        'ask' if 'ASK' in user_text else (
                                            'retry' if 'RETRY' in user_text else (
                                                'midstream' if 'MIDSTREAM' in user_text else (
                                                    'table' if 'TABLE' in user_text else (
                                                        'slow' if 'SLOW' in user_text else 'normal'
                                                    )
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        self.requests.append(kind)

        if kind == 'retry':
            FakeLlamaHandler.retry_attempts += 1
            if FakeLlamaHandler.retry_attempts <= 2:
                # Simulate a transient connection drop before the response
                # starts. HTTP 5xx is a persistent server error and is no longer
                # retried, so exercise the transport-retry path instead.
                self.close_connection = True
                return

        if not payload.get('stream'):
            text = 'SUMMARY OF CONVERSATION' if is_compact else f'ANSWER_{kind}'
            self._send_json({
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 5, 'total_tokens': 105},
            })
            return

        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()

        def send(obj):
            self.wfile.write(b'data: ' + json.dumps(obj).encode('utf-8') + b'\n\n')
            self.wfile.flush()

        try:
            send({'object': 'chunk', 'choices': [], 'prompt_progress': {'total': 100, 'cache': 0, 'processed': 15, 'time_ms': 120}})
            if kind == 'compact':
                for i in range(8):
                    send({'object': 'chunk', 'choices': [], 'prompt_progress': {'total': 100, 'cache': 0, 'processed': 20 + i * 10, 'time_ms': 200 + i * 100}})
                    time.sleep(0.12)
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'SUMMARY OF CONVERSATION'}}]})
            elif kind == 'slow':
                for i in range(30):
                    send({'object': 'chunk', 'choices': [], 'prompt_progress': {'total': 100, 'cache': 0, 'processed': 20 + i * 2, 'time_ms': 200 + i * 100}})
                    time.sleep(0.12)
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'ANSWER_SLOW\n\n# Heading\n\n- Modify `bench.py` with `--plot`\n- _italic_ and **_both_**\n2. In maybe_plot():\n   - Add check at the start: if not args.plot: return\n   - [x] done\n\n```py\n  code\n```'}}]})
            elif kind == 'table':
                send({'object': 'chunk', 'choices': [], 'prompt_progress': {'total': 100, 'cache': 0, 'processed': 60, 'time_ms': 300}})
                time.sleep(0.15)
                table = (
                    'ANSWER_TABLE\n\n'
                    '| Item | Detail |\n'
                    '|---|---|\n'
                    '| short | tiny |\n'
                    f'| long | {TABLE_LONG_VALUE} |'
                )
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': table}}]})
            elif kind in {'ask', 'ask_skip', 'ask_choices', 'ask_other'}:
                if kind == 'ask_skip':
                    question = 'Skip me?'
                    tool_args = {'question': question}
                elif kind in {'ask_choices', 'ask_other'}:
                    question = 'Which option?'
                    tool_args = {
                        'question': question,
                        'choices': ['Alpha', 'Beta', 'Gamma'],
                    }
                else:
                    question = 'Which option? Type two lines.'
                    tool_args = {'question': question}
                send({'choices': [{'index': 0, 'delta': {
                    'role': 'assistant',
                    'tool_calls': [{
                        'index': 0,
                        'id': 'ask_1',
                        'type': 'function',
                        'function': {
                            'name': 'ask_user',
                            'arguments': json.dumps(tool_args),
                        },
                    }],
                }}]})
            elif kind in {'ask_result', 'ask_skip_result', 'ask_choices_result', 'ask_other_result'}:
                answer = ''
                for m in reversed(messages):
                    if m.get('role') == 'tool' and m.get('name') == 'ask_user':
                        answer = str(m.get('content', ''))
                        break
                if kind == 'ask_skip_result':
                    time.sleep(2.0)
                prefixes = {
                    'ask_result': 'ANSWER_ASK',
                    'ask_skip_result': 'ANSWER_ASK_SKIP',
                    'ask_choices_result': 'ANSWER_ASK_CHOICES',
                    'ask_other_result': 'ANSWER_ASK_OTHER',
                }
                prefix = prefixes[kind]
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': prefix + ' / ' + answer.replace('\n', ' | ')}}]})
            elif kind == 'retry':
                send({'object': 'chunk', 'choices': [], 'prompt_progress': {'total': 100, 'cache': 0, 'processed': 40, 'time_ms': 200}})
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'ANSWER_RETRY'}}]})
            elif kind == 'midstream':
                if FakeLlamaHandler.midstream_attempts == 0:
                    FakeLlamaHandler.midstream_attempts += 1
                    send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'PARTIAL_'}}]})
                    time.sleep(0.1)
                    self.close_connection = True
                    return
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'ANSWER_MIDSTREAM'}}]})
            else:
                send({'object': 'chunk', 'choices': [], 'prompt_progress': {'total': 100, 'cache': 0, 'processed': 80, 'time_ms': 240}})
                send({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': f'ANSWER_{user_text.strip().upper().replace(" ", "_")}'}}]})
            send({'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 5, 'total_tokens': 105}})
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class SmokeFailure(AssertionError):
    pass


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix='cody-tui-smoke-'))
    workspace = tmp / 'workspace'
    workspace.mkdir()
    xdg = tmp / 'xdg'
    xdg.mkdir()

    server = ThreadingHTTPServer(('127.0.0.1', 0), FakeLlamaHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f'http://127.0.0.1:{server.server_port}/v1'
    print(f'workspace={workspace}')
    print(f'server={base_url}')

    # Configure via the config file (XDG_CONFIG_HOME points at `xdg`) and
    # pre-initialize the workspace; Cody takes no CLI arguments.
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from cody.project import initialize
    initialize(workspace)
    (xdg / 'cody').mkdir(parents=True)
    (xdg / 'cody' / 'config.json').write_text(json.dumps({'base_url': base_url, 'model': 'fake-model'}))

    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 30, 110, 0, 0))
    env = os.environ.copy()
    env.update({
        'TERM': 'xterm-256color',
        'COLUMNS': '110',
        'LINES': '30',
        'XDG_CONFIG_HOME': str(xdg),
        'PYTHONPATH': str(SRC),
    })
    proc = subprocess.Popen(
        [sys.executable, '-m', 'cody.cli'],
        stdin=slave, stdout=slave, stderr=slave, env=env, cwd=str(workspace),
    )
    os.close(slave)

    chunks: list[bytes] = []

    def read_output():
        while True:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    def text() -> str:
        return b''.join(chunks).decode('utf-8', errors='replace')

    def clean() -> str:
        s = text()
        s = re.sub(r'\x1b\[[0-9;?]*[a-zA-Z]', '', s)
        s = re.sub(r'\x1b\][^\x07]*\x07', '', s)
        return s

    def wait_for(needle: str, timeout: float = 8.0) -> str:
        return wait_for_after(needle, 0, timeout)

    def wait_for_after(needle: str, after: int, timeout: float = 8.0) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = clean()
            if needle in current[after:]:
                return current[after:]
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        raise SmokeFailure(f'timed out waiting for {needle!r}; process rc={proc.poll()}\n--- tail ---\n{clean()[-2500:]}')

    def send(value: str) -> None:
        os.write(master, value.encode('utf-8'))

    def wait_footer(needle: str, timeout: float = 20.0) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rendered = clean()
            if needle in rendered:
                return rendered
            if proc.poll() is not None:
                raise SmokeFailure(f'footer pattern {needle!r} not found within timeout')
            time.sleep(0.05)
        raise SmokeFailure(f'footer pattern {needle!r} not found')

    checks: list[str] = []
    try:
        wait_for('Ask anything', 15)
        checks.append('TUI rendered')

        # 1. Streaming answer + queued prompt.
        send('SLOW first\r')
        time.sleep(0.35)
        wait_for('Processing', 5)
        checks.append('agent run shows Processing status during prefill')
        # 12. The footer surfaces the prefill progress reported by prompt_progress
        #    while the model is still working the prompt. The ctx label carries
        #    the estimated marker (~used/limit); the braille bar now sits
        #    between "ctx" and the counts, so match on the marker itself.
        prefill_footer = wait_footer('~', 25)
        if not prefill_footer:
            raise SmokeFailure('footer did not refresh to estimated prefill after prompt_progress')
        checks.append('footer shows estimated prefill during Processing')
        # tok/s must update during prefill from prompt_progress's
        # processed/cache/time_ms counters (llama.cpp has no n_outputs).
        wait_footer('tok/s', 25)
        checks.append('footer shows a live tok/s during Processing')
        send('queued second\r')
        wait_for('queued: queued second', 5)
        checks.append('prompt queued while busy')
        wait_for('ANSWER_SLOW', 12)
        wait_for('bench.py', 12)
        wait_for('--plot', 12)
        checks.append('inline code visible in rendered answer')
        wait_for('italic', 12)
        wait_for('both', 12)
        checks.append('italic spans visible in rendered answer')
        wait_for('   • ', 12)
        wait_for('Add check', 12)
        checks.append('nested bullet is indented')
        wait_for('ANSWER_QUEUED_SECOND', 12)
        checks.append('queued prompt ran after first response')
        wait_for('Ready', 8)

        # 2. Esc Esc cancel.
        send('SLOW cancel\r')
        wait_for('Processing', 5)
        time.sleep(0.25)
        send('\x1b')
        time.sleep(0.15)
        send('\x1b')
        wait_for('Cancel requested (Esc Esc).', 5)
        wait_for('Stopped. Completed work is kept', 8)
        checks.append('Esc Esc cancelled active run')
        wait_for('Ready', 8)

        # 3. Resize during a running spinner must not start a redraw storm.
        resize_base = len(clean())
        send('SLOW resize\r')
        wait_for_after('Processing', resize_base, 5)
        time.sleep(0.2)
        before = len(chunks)
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', 20, 80, 0, 0))
        time.sleep(1.0)
        after = len(chunks)
        tail = clean()[-1000:]
        if after - before >= 500:
            raise SmokeFailure(f'resize caused {after - before} output chunks in ~1s (redraw loop?)')
        if 'Processing' not in tail or not any(c in tail for c in SPINNER_CHARS):
            raise SmokeFailure('spinner/text disappeared after resize')
        checks.append(f'resize while busy stays stable ({after - before} chunks/s)')
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', 30, 110, 0, 0))
        time.sleep(0.2)
        cancel_base = len(clean())
        send('\x1b')
        time.sleep(0.15)
        send('\x1b')
        wait_for_after('Stopped. Completed work is kept', cancel_base, 8)
        wait_for_after(' Cancelled', cancel_base, 8)

        # 4. Table cells truncate when narrow and reveal their data when widened.
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 80, 0, 0))
        time.sleep(0.2)
        table_base = len(clean())
        send('TABLE please\r')
        wait_for_after('ANSWER_TABLE', table_base, 8)
        wait_for_after('Ready', table_base, 8)
        narrow_tail = clean()[-1500:]
        if '…' not in narrow_tail:
            raise SmokeFailure('table cell ellipsis missing at 80 columns')
        if TABLE_LONG_VALUE in narrow_tail:
            raise SmokeFailure('long table cell was not truncated in final render at 80 columns')
        checks.append('table cell truncated at narrow width')
        wide_base = len(clean())
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', 30, 120, 0, 0))
        time.sleep(0.3)
        wait_for_after(TABLE_LONG_VALUE, wide_base, 8)
        checks.append('table cell revealed after widening window')
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', 30, 110, 0, 0))
        time.sleep(0.2)

        # 5. Transient 503s are retried with visible status and no lost answer.
        retry_base = len(clean())
        send('RETRY please\r')
        wait_for_after('Connection lost; retrying in 1s (1/3)', retry_base, 6)
        wait_for_after('ANSWER_RETRY', retry_base, 12)
        wait_for_after('Ready', retry_base, 8)
        if FakeLlamaHandler.retry_attempts < 3:
            raise SmokeFailure('transient 503 responses were not retried to success')
        checks.append('transient failures retried with status')

        # 6. Mid-stream failure clears the partial answer and retries the whole step.
        stream_retry_base = len(clean())
        send('MIDSTREAM please\r')
        wait_for_after('ANSWER_MIDSTREAM', stream_retry_base, 8)
        wait_for_after('Ready', stream_retry_base, 8)
        tail = clean()[stream_retry_base:]
        final_answer_at = tail.rfind('ANSWER_MIDSTREAM')
        if FakeLlamaHandler.midstream_attempts < 1 or final_answer_at < 0 or 'PARTIAL_' in tail[final_answer_at:]:
            raise SmokeFailure(f'mid-stream retry did not reset partial output; tail={tail[-800:]!r}')
        checks.append('mid-stream retry resets partial output')

        # 7. PLAN-mode ask_user collects a multiline answer and continues the turn.
        ask_base = len(clean())
        send('ASK please\r')
        wait_for_after('Which option?', ask_base, 8)
        send('line one')
        send('\x1b\r')
        send('line two\r')
        wait_for_after('User answer: line one | line two', ask_base, 12)
        wait_for_after('Ready', ask_base, 8)
        checks.append('ask_user collected a multiline answer')

        # 7b. ask_user choices submit immediately with a numeric key.
        choices_base = len(clean())
        send('ASK_CHOICES please\r')
        wait_for_after('1. Alpha', choices_base, 8)
        send('2')
        wait_for_after('User answer: Beta', choices_base, 10)
        wait_for_after('Ready', choices_base, 8)
        checks.append('ask_user choice submitted by number')

        # 7c. "Something else..." opens free-text entry.
        other_base = len(clean())
        send('ASK_OTHER please\r')
        wait_for_after('4. Something else...', other_base, 8)
        send('4')
        for ch in 'custom choice':
            send(ch)
        send('\r')
        wait_for_after('User answer: custom choice', other_base, 10)
        wait_for_after('Ready', other_base, 8)
        checks.append('ask_user Something else accepts free text')

        # 8. Esc skips the ask question; a second Esc cancels the run.
        skip_base = len(clean())
        send('ASK_SKIP please\r')
        wait_for_after('Skip me?', skip_base, 8)
        send('\x1b')
        wait_for_after('Press Esc again to cancel run.', skip_base, 5)
        send('\x1b')
        wait_for_after('Stopped. Completed work is kept', skip_base, 8)
        wait_for_after(' Cancelled', skip_base, 8)
        checks.append('ask_user Esc skip then Esc cancels run')

        # 9. Manual /compact runs in background with progress; queued prompt resumes.
        compact_base = len(clean())
        send('/compact\r')
        wait_for_after('Compacting', compact_base, 5)
        progress = wait_for_after('▱▱▱▱▱▱▱▱▱▱', compact_base, 6)
        if 'Compacting' not in progress:
            raise SmokeFailure('compact progress bar appeared without Compacting status')
        if 'Thinking' in progress:
            raise SmokeFailure('compact progress still shows Thinking status')
        checks.append('/compact shows Compacting progress')
        # The fake compaction streams ~8 progress chunks at 0.12s each (~1s),
        # so sending here (shortly after the progress bar appears) lands
        # safely inside the run window and the prompt is queued.
        time.sleep(0.15)
        send('after compact\r')
        wait_for_after('queued: after compact', compact_base, 5)
        checks.append('UI accepted input during /compact')
        wait_for_after('Compacted context:', compact_base, 12)
        wait_for_after('ANSWER_AFTER_COMPACT', compact_base, 12)
        checks.append('queued prompt resumed after /compact')
        wait_for('Ready', 8)

        # 10. Output size follows the server-advertised context size (8192 * 12%).
        bad_payloads = [p for p in FakeLlamaHandler.payloads if p.get('max_tokens') != 983]
        if bad_payloads:
            raise SmokeFailure(f'expected max_tokens=983 on every chat request; bad payloads={bad_payloads[:3]}')
        checks.append('chat requests cap output at configured percent of context')

        # 11. Clean exit and session persistence.
        send('/exit\r')
        deadline = time.monotonic() + 8
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=5)
        if proc.returncode != 0:
            raise SmokeFailure(f'clean exit failed: rc={proc.returncode}')
        checks.append('clean /exit rc=0')
        sessions = list((workspace / '.cody' / 'sessions').glob('*.json'))
        if not sessions:
            raise SmokeFailure('no session file saved')
        session_text = '\n'.join(p.read_text(encoding='utf-8') for p in sessions)
        # The manual /compact above replaces older turns with a summary, so the
        # final session keeps the most recent completed answer, not the first.
        if 'ANSWER_AFTER_COMPACT' not in session_text:
            raise SmokeFailure('session file does not contain completed answer')
        if 'Conversation summary (auto-compacted):' not in session_text:
            raise SmokeFailure('session file does not contain compaction summary')
        checks.append(f'session saved with post-compaction answer ({len(sessions)} file(s))')

        print('\nSMOKE PASS')
        for c in checks:
            print(f'  - {c}')
        print(f'  - server requests: {FakeLlamaHandler.requests}')
        return 0
    except SmokeFailure as e:
        print('\nSMOKE FAIL')
        print(e)
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            pass
        return 1
    finally:
        (tmp / 'tui_smoke_pty.txt').write_text(clean(), encoding='utf-8', errors='replace')
        (tmp / 'tui_smoke_raw.txt').write_text(text(), encoding='utf-8', errors='replace')
        server.shutdown()
        server.server_close()
        os.close(master)


if __name__ == '__main__':
    raise SystemExit(main())
