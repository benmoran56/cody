from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CommandMode = Literal["immediate", "background", "agent"]


@dataclass(frozen=True)
class CommandSpec:
    name: str
    help: str
    mode: CommandMode = "immediate"
    busy_allowed: bool = True
    aliases: tuple[str, ...] = ()
    group: str = "general"
    show_in_help: bool = True

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec("/help", "Show this help", mode="immediate", busy_allowed=True, group="general"),
    CommandSpec("/clear", "Clear conversation", mode="immediate", busy_allowed=True, group="general"),
    CommandSpec("/exit", "Exit Cody", mode="immediate", busy_allowed=True, aliases=("/quit",), group="general"),
    CommandSpec("/models", "Switch model for this session", mode="background", busy_allowed=False, group="general"),
    CommandSpec("/config", "Open config", mode="background", busy_allowed=False, group="general"),
    CommandSpec("/queue", "Show queued prompts", mode="immediate", busy_allowed=True, group="run"),
    CommandSpec("/cancel", "Cancel active run (or Esc Esc in TUI)", mode="immediate", busy_allowed=True, group="run"),
    CommandSpec("/plan", "Switch to PLAN mode (keeps session)", mode="immediate", busy_allowed=False, group="mode"),
    CommandSpec("/build", "Switch to BUILD mode (keeps session)", mode="immediate", busy_allowed=False, group="mode"),
    CommandSpec("/compact", "Compact conversation context", mode="immediate", busy_allowed=False, group="context"),
    CommandSpec("/context", "Show context usage", mode="immediate", busy_allowed=True, group="context"),
    CommandSpec("/new", "Start a new session", mode="immediate", busy_allowed=False, group="session"),
    CommandSpec("/sessions", "List/switch sessions", mode="background", busy_allowed=False, group="session"),
)

COMMAND_BY_NAME: dict[str, CommandSpec] = {}
for spec in COMMANDS:
    for name in spec.all_names:
        COMMAND_BY_NAME[name] = spec


def normalize_command_name(text: str) -> str:
    cmd = (text or "").strip()
    if not cmd:
        return ""
    return cmd.split()[0].lower()


def get_spec(text: str) -> CommandSpec | None:
    return COMMAND_BY_NAME.get(normalize_command_name(text))


def is_known_command(text: str) -> bool:
    return get_spec(text) is not None


def classify_command(text: str) -> CommandMode:
    spec = get_spec(text)
    if spec is not None:
        return spec.mode
    if (text or "").strip().startswith("/"):
        return "immediate"
    return "agent"


def busy_blocked(text: str) -> bool:
    spec = get_spec(text)
    return bool(spec and not spec.busy_allowed)


def command_names(*, include_aliases: bool = False) -> list[str]:
    names: list[str] = []
    for spec in COMMANDS:
        names.append(spec.name)
        if include_aliases:
            names.extend(spec.aliases)
    return names


def completion_names() -> list[str]:
    # Include aliases for completion/recognition, but keep canonical order.
    out: list[str] = []
    for spec in COMMANDS:
        out.extend(spec.all_names)
    # dedupe preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for n in out:
        if n not in seen:
            seen.add(n)
            deduped.append(n)
    return deduped


def help_lines() -> list[str]:
    lines = ["Commands"]
    for spec in COMMANDS:
        if not spec.show_in_help:
            continue
        label = spec.name
        if spec.name == "/queue":
            # show common subcommands in help
            lines.append(f"  {label:<22} {spec.help}")
            lines.append(f"  {'/queue clear':<22} Clear queued prompts")
            lines.append(f"  {'/queue drop <n>':<22} Drop queued prompt")
            continue
        if spec.name == "/sessions":
            lines.append(f"  {label:<22} {spec.help}")
            lines.append(f"  {'/sessions current':<22} Show active session")
            lines.append(f"  {'/sessions rename [id] [title]':<22} Rename a session")
            lines.append(f"  {'/sessions delete [id]':<22} Delete a session")
            lines.append(f"  {'/sessions use <id>':<22} Resume a session")
            continue
        lines.append(f"  {label:<22} {spec.help}")
    lines.extend([
        "",
        "Keys (TUI)",
        "  Enter                 Send input",
        "  Alt+Enter             Newline in input",
        "  Tab                   Complete command / switch mode on empty input",
        "  Shift+Tab             Switch mode",
        "  Ctrl-D                Exit",
        "  Esc Esc               Cancel active run",
        "  Ctrl-L                Clear screen",
        "  PgUp/PgDn             Scroll output",
        "  Mouse wheel           Scroll output",
        "  F2                    Toggle verbose tool output",
    ])
    return lines
