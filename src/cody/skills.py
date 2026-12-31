"""Agent Skills support (open spec: agentskills.io).

A skill is a folder with a ``SKILL.md`` (YAML frontmatter + Markdown body)
and optional ``scripts/``/``references/`` resources. Two sources are scanned:
built-in skills shipped inside the package (``cody/skills/``) and workspace
skills under ``.agents/skills/`` (the spec's cross-client convention).

Discovery is deliberately forgiving: a malformed skill folder is skipped with
a warning instead of failing the session.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_NAME_LEN = 64
MAX_DESCRIPTION_LEN = 1024
MAX_BODY_CHARS = 32_000
_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

# Built-in skills ship inside the package; the package-data globs in
# pyproject.toml must list any new resource files added under this folder.
BUILTIN_DIR = Path(__file__).resolve().parent / "skills"


@dataclass(frozen=True)
class Skill:
    """One discovered skill folder (spec: name + description are required)."""

    name: str
    description: str
    path: Path
    source: str  # "builtin" | "workspace"
    allowed_tools: tuple[str, ...] = ()
    compatibility: str = ""

    def body(self) -> str:
        """The SKILL.md content with the frontmatter fence removed (capped)."""
        try:
            text = (self.path / "SKILL.md").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        text = _strip_frontmatter(text).strip()
        if len(text) > MAX_BODY_CHARS:
            text = text[:MAX_BODY_CHARS].rstrip() + "\n...[skill body truncated]"
        return text


def parse_frontmatter(text: str) -> dict[str, str]:
    """Minimal flat-YAML frontmatter parser (stdlib-only; no PyYAML).

    Only top-level ``key: value`` lines inside a leading ``---`` fence are
    recognized; nested mappings, lists, comments, and malformed lines are
    skipped. Returns an empty dict when no fence is present.
    """
    meta: dict[str, str] = {}
    lines = _normalize(text).split("\n")
    if not lines or lines[0].strip() != "---":
        return meta
    for line in lines[1:]:
        if line.strip() in ("---", "..."):
            break
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line[:1] in (" ", "\t"):
            continue
        if ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value:
            meta[key] = value
    return meta


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")


def _strip_frontmatter(text: str) -> str:
    lines = _normalize(text).split("\n")
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() in ("---", "..."):
                return "\n".join(lines[i + 1:])
    return text


def _parse_allowed_tools(value: str) -> tuple[str, ...]:
    names: list[str] = []
    for part in str(value or "").split():
        if part and part not in names:
            names.append(part)
    return tuple(names)


def _load_skill(skill_file: Path, source: str) -> Skill | None:
    try:
        text = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    meta = parse_frontmatter(text)
    name = str(meta.get("name", "")).strip()
    description = str(meta.get("description", "")).strip()
    if (
        not name
        or name != skill_file.parent.name
        or not _NAME_RE.match(name)
        or len(name) > MAX_NAME_LEN
    ):
        return None
    if not description or len(description) > MAX_DESCRIPTION_LEN:
        return None
    return Skill(
        name=name,
        description=description,
        path=skill_file.parent,
        source=source,
        allowed_tools=_parse_allowed_tools(meta.get("allowed-tools", "")),
        compatibility=str(meta.get("compatibility", "")).strip(),
    )


def discover_skills(
    cwd: Path, builtin_dir: Path | None = None
) -> tuple[list[Skill], list[str]]:
    """Discover built-in and workspace (``.agents/skills/``) skills.

    Returns ``(skills, warnings)``. Malformed skill folders are skipped with a
    warning. A workspace skill shadows a built-in skill of the same name.
    """
    builtin_dir = BUILTIN_DIR if builtin_dir is None else builtin_dir
    warnings: list[str] = []
    by_name: dict[str, Skill] = {}
    roots = (("builtin", builtin_dir), ("workspace", Path(cwd) / ".agents" / "skills"))
    for source, root in roots:
        try:
            entries = sorted(root.iterdir()) if root.is_dir() else []
        except OSError:
            entries = []
        for entry in entries:
            skill_file = entry / "SKILL.md"
            if not entry.is_dir() or not skill_file.is_file():
                continue
            skill = _load_skill(skill_file, source)
            if skill is None:
                warnings.append(
                    f"Skipped skill '{entry.name}': invalid SKILL.md (the name "
                    "must match the folder, be lowercase-hyphenated, and a "
                    "description is required)."
                )
                continue
            # Workspace is scanned last, so it shadows built-ins by name.
            by_name[skill.name] = skill
    return list(by_name.values()), warnings
