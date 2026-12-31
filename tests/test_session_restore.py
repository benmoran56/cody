from types import SimpleNamespace
from pathlib import Path

from cody.agent import Agent
from cody.cli import Session
from cody.config import Config
from cody.prompts import mode_reminder
from cody.sessions import SessionMeta, save_session, new_session_id
from cody.tools import ToolRegistry
from cody.ui.base import UIEvent


class FakeUI:
    verbose = False
    def __init__(self):
        self.errors = []
        self.infos = []
    def emit(self, event): pass
    def confirm(self, prompt): return False
    def pick_model(self, models, current): return None
    def pick_option(self, title, options, current=0): return None
    def prompt_text(self, prompt, initial=""): return None
    def show_help(self, lines, title="Help"): pass
    def info(self, message): self.infos.append(message)
    def error(self, message): self.errors.append(message)


class FakeLLM:
    def __init__(self):
        self.last_messages = None
    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None, stream=False, on_delta=None, cancel_token=None, on_progress=None):
        self.last_messages = [dict(m) for m in messages]
        return SimpleNamespace(message={"role":"assistant","content":"ok"}, usage={"prompt_tokens":1,"completion_tokens":1,"total_tokens":2})


def test_resumed_session_sends_history(tmp_path: Path):
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False, )
    sid = new_session_id()
    meta = SessionMeta(id=sid, title='t', created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model='m', base_url='http://localhost:1/v1', mode='build')
    msgs = [
        {'role':'system','content':'sys'},
        {'role':'user','content':'remember BLUE'},
        {'role':'assistant','content':'ok'},
    ]
    (tmp_path/'.cody').mkdir(exist_ok=True)
    save_session(tmp_path, meta, msgs, agent_usage={'context_used': 10})
    assert s.load_session_by_id(sid, ui) is True
    s.handle_input('what color?', ui)
    assert llm.last_messages is not None
    contents = [m.get('content') for m in llm.last_messages if m.get('role') in {'user','assistant'}]
    assert 'remember BLUE' in contents
    assert any(isinstance(c, str) and c.startswith('what color?') for c in contents)
    assert any(isinstance(c, str) and c.endswith(mode_reminder('build')) for c in contents)
    # The request-only reminder must not leak into the persisted transcript.
    assert any(
        m.get('role') == 'user' and m.get('content') == 'what color?'
        for m in s.messages
    )


def test_resume_repeats_restored_mode_after_stale_claim(tmp_path: Path):
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False)
    sid = new_session_id()
    meta = SessionMeta(id=sid, title='t', created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model='m', base_url='http://localhost:1/v1', mode='build')
    msgs = [
        {'role': 'system', 'content': 'You are in PLAN mode.'},
        {'role': 'user', 'content': 'What mode are you in?'},
        {'role': 'assistant', 'content': "I'm in PLAN mode."},
    ]
    (tmp_path / '.cody').mkdir(exist_ok=True)
    save_session(tmp_path, meta, msgs)

    assert s.load_session_by_id(sid, ui) is True
    s.handle_input('What mode are you in now?', ui)

    sent = llm.last_messages
    assert 'You are in BUILD mode.' in sent[0]['content']
    # The stale assistant claim remains in history, so the restored mode is
    # repeated on the latest user turn to keep it authoritative.
    assert sent[-2]['content'] == "I'm in PLAN mode."
    assert sent[-1]['content'] == f'What mode are you in now?\n\n{mode_reminder("build")}'


def test_load_session_strips_transient_retry_nudges(tmp_path: Path):
    # Sessions saved before the leak fix can still contain retry nudges. Loading
    # must sanitize them so resuming does not immediately repeat the failure.
    from cody.agent import EMPTY_RESPONSE_RETRY_PROMPT, TOOL_ARGS_REPAIR_PROMPT

    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False)
    sid = new_session_id()
    meta = SessionMeta(id=sid, title='t', created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model='m', base_url='http://localhost:1/v1', mode='build')
    msgs = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'remember BLUE'},
        {'role': 'user', 'content': TOOL_ARGS_REPAIR_PROMPT + '\n\nServer error: missing closing quote'},
        {'role': 'user', 'content': EMPTY_RESPONSE_RETRY_PROMPT},
        {'role': 'assistant', 'content': 'ok'},
    ]
    (tmp_path / '.cody').mkdir(exist_ok=True)
    save_session(tmp_path, meta, msgs)

    assert s.load_session_by_id(sid, ui) is True

    contents = [m.get('content') for m in s.messages]
    assert 'remember BLUE' in contents
    assert not any(
        isinstance(c, str) and c.startswith(TOOL_ARGS_REPAIR_PROMPT) for c in contents
    )
    assert EMPTY_RESPONSE_RETRY_PROMPT not in contents


def test_load_session_strips_malformed_tool_call(tmp_path: Path):
    # A cut-off tool call saved before the fix poisons every later request.
    # Loading must remove the bad assistant turn and its tool result while
    # preserving valid tool history.
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False)
    sid = new_session_id()
    meta = SessionMeta(id=sid, title='t', created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model='m', base_url='http://localhost:1/v1', mode='build')
    msgs = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'write the chip'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{
            'id': 'call_good', 'type': 'function',
            'function': {'name': 'file_read', 'arguments': '{"path":"mos6510/cia.py"}'},
        }]},
        {'role': 'tool', 'tool_call_id': 'call_good', 'name': 'file_read', 'content': 'cia source'},
        {'role': 'assistant', 'content': 'writing', 'tool_calls': [{
            'id': 'call_bad', 'type': 'function',
            'function': {'name': 'file_write', 'arguments': '{"path":"sid.py","content":"cut'},
        }]},
        {'role': 'tool', 'tool_call_id': 'call_bad', 'name': 'file_write', 'content': 'Error: invalid JSON arguments for file_write'},
        {'role': 'user', 'content': 'try again'},
    ]
    (tmp_path / '.cody').mkdir(exist_ok=True)
    save_session(tmp_path, meta, msgs)

    assert s.load_session_by_id(sid, ui) is True

    assert [m.get('role') for m in s.messages] == ['system', 'user', 'assistant', 'tool', 'user']
    assert s.messages[2]['tool_calls'][0]['id'] == 'call_good'
    assert s.messages[3]['tool_call_id'] == 'call_good'
    assert s.messages[-1]['content'] == 'try again'
    assert any('malformed tool call' in message.lower() for message in ui.infos)

    # The next request must also be clean even if the caller skips loading.
    s.handle_input('go on', ui)
    sent = llm.last_messages
    assert not any(m.get('tool_calls') and any(
        tc.get('id') == 'call_bad' for tc in m['tool_calls']
    ) for m in sent)


def test_mode_switch_blocked_while_busy(tmp_path: Path):
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False)
    s.messages.append({'role': 'user', 'content': 'hello'})
    old_agent = s.agent
    old_system = s.messages[0]['content']
    s.active_cancel_token = object()  # simulate active run
    s.set_mode('build', ui)
    assert s.mode == 'plan'
    assert s.agent is old_agent
    assert s.messages[0]['content'] == old_system
    assert ui.errors and 'unavailable while running' in ui.errors[-1].lower()


def test_mode_switch_preserves_compaction_summary(tmp_path: Path):
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False)
    summary = "\n\nConversation summary (auto-compacted):\n- did stuff"
    s.messages[0]['content'] = s.messages[0]['content'] + summary
    s.set_mode('build', ui)
    assert s.mode == 'build'
    assert 'You are in BUILD mode.' in s.messages[0]['content']
    assert summary.strip() in s.messages[0]['content']
    # switched back keeps summary too
    s.set_mode('plan', ui)
    assert 'You are in PLAN mode.' in s.messages[0]['content']
    assert summary.strip() in s.messages[0]['content']


def test_mode_switch_preserves_history(tmp_path: Path):
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False, )
    s.messages.append({'role':'user','content':'hello'})
    s.messages.append({'role':'assistant','content':'hi'})
    old_id = s.session_id
    s.set_mode('build', ui)
    assert s.session_id == old_id
    roles = [m.get('role') for m in s.messages]
    assert 'user' in roles and 'assistant' in roles
    assert s.messages[0]['role'] == 'system'
    assert 'BUILD' in s.messages[0]['content'] or 'build' in s.messages[0]['content'].lower()


def test_restore_hides_tool_output_by_default(tmp_path: Path):
    cfg = Config(base_url='http://localhost:1/v1', model='m')
    llm = FakeLLM()
    ui = FakeUI()
    s = Session(config=cfg, llm=llm, cwd=tmp_path, ui=ui, verbose=False, )
    sid = new_session_id()
    meta = SessionMeta(id=sid, title='t', created_at=1.0, updated_at=2.0, cwd=str(tmp_path), model='m', base_url='http://localhost:1/v1', mode='build')
    msgs = [
        {'role':'system','content':'sys'},
        {'role':'user','content':'hi'},
        {'role':'assistant','content':'','tool_calls':[{'id':'1','type':'function','function':{'name':'file_read','arguments':'{}'}}]},
        {'role':'tool','tool_call_id':'1','name':'file_read','content':'SECRET_TOOL_OUTPUT'},
        {'role':'assistant','content':'done'},
    ]
    (tmp_path/'.cody').mkdir(exist_ok=True)
    save_session(tmp_path, meta, msgs)
    # TUI-like UI with verbose_tools off
    from cody.ui.tui import TuiUI
    tui = TuiUI(model='m', base_url='http://localhost:1/v1', cwd=str(tmp_path), verbose=False)
    tui.state.verbose_tools = False
    assert s.load_session_by_id(sid, tui) is True
    rendered = '\n'.join(l.text for l in tui.state.lines)
    assert 'SECRET_TOOL_OUTPUT' not in rendered

    tui2 = TuiUI(model='m', base_url='http://localhost:1/v1', cwd=str(tmp_path), verbose=True)
    tui2.state.verbose_tools = True
    assert s.load_session_by_id(sid, tui2) is True
    rendered2 = '\n'.join(l.text for l in tui2.state.lines)
    assert 'SECRET_TOOL_OUTPUT' in rendered2
