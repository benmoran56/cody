from cody.commands import (
    COMMANDS,
    busy_blocked,
    classify_command,
    command_names,
    completion_names,
    help_lines,
    is_known_command,
)


def test_command_registry_unique():
    names = []
    for spec in COMMANDS:
        names.extend(spec.all_names)
    assert len(names) == len(set(names))


def test_known_commands_and_aliases():
    assert is_known_command("/help")
    assert is_known_command("/quit")
    assert is_known_command("/sessions")
    assert not is_known_command("/session")
    assert not is_known_command("/nope")
    assert is_known_command("/models")
    assert not is_known_command("/model")


def test_help_uses_canonical_models_command():
    text = "\n".join(help_lines())
    assert "/models" in text
    assert "/model " not in text


def test_classify_command():
    assert classify_command("/models") == "background"
    assert classify_command("/help") == "immediate"
    assert classify_command("/queue drop 1") == "immediate"
    assert classify_command("hello") == "agent"
    assert classify_command("/unknown") == "immediate"


def test_busy_blocked():
    assert busy_blocked("/models")
    assert busy_blocked("/sessions")
    assert not busy_blocked("/session")
    assert not busy_blocked("/help")
    assert not busy_blocked("/queue")


def test_help_lines_include_commands():
    lines = "\n".join(help_lines())
    for name in command_names():
        if name == "/queue":
            assert "/queue" in lines
        else:
            assert name in lines


def test_help_shows_sessions_subcommands_but_not_old_command():
    lines = "\n".join(help_lines())
    assert "/sessions current" in lines
    assert "/sessions rename [id] [title]" in lines
    assert "/sessions delete [id]" in lines
    assert "/sessions use <id>" in lines
    assert "/session " not in lines


def test_completion_names_include_aliases():
    comps = completion_names()
    assert "/quit" in comps
    assert "/exit" in comps


def test_help_uses_alt_enter_and_session_model_wording():
    lines = "\n".join(help_lines())
    assert "Alt+Enter" in lines
    assert "Shift+Enter" not in lines
    assert "Switch model for this session" in lines
