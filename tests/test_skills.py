"""Tests for Agent Skills support: skills.py, prompt catalog, subagent wiring."""

from pathlib import Path
from types import SimpleNamespace

from cody.agent import Agent
from cody.llm import ChatResult
from cody.prompts import MAX_SKILLS_IN_PROMPT, build_subagent_prompt, build_system_prompt
from cody.skills import BUILTIN_DIR, Skill, discover_skills, parse_frontmatter
from cody.subagents import SubagentRunner
from cody.tools import ToolRegistry


def _write_skill(root: Path, name: str, *, front: str | None = None,
                 body: str = "# Body\nDo the thing.\n") -> Path:
    d = root / name
    d.mkdir(parents=True)
    if front is None:
        front = f"---\nname: {name}\ndescription: Does {name} things.\n---\n"
    (d / "SKILL.md").write_text(front + body, encoding="utf-8")
    return d


def _discover(tmp_path: Path) -> list[Skill]:
    return discover_skills(tmp_path, builtin_dir=tmp_path / "missing-builtin")[0]


# --- frontmatter parsing ---


def test_parse_frontmatter_basic():
    text = "---\nname: demo\ndescription: A demo.\nallowed-tools: file_read grep\n---\nbody\n"
    assert parse_frontmatter(text) == {
        "name": "demo", "description": "A demo.", "allowed-tools": "file_read grep",
    }


def test_parse_frontmatter_no_fence():
    assert parse_frontmatter("# Just markdown\n") == {}


def test_parse_frontmatter_skips_nested_and_malformed():
    text = "---\nname: x\nmetadata:\n  nested: yes\nno colon here\nquoted: \"v\"\n---\nbody\n"
    assert parse_frontmatter(text) == {"name": "x", "quoted": "v"}


def test_parse_frontmatter_tolerates_bom_and_crlf():
    assert parse_frontmatter("\ufeff---\r\nname: crlf\r\n---\r\n") == {"name": "crlf"}


# --- discovery ---


def test_discover_builtin_and_workspace(tmp_path: Path):
    _write_skill(tmp_path / "builtin", "alpha")
    _write_skill(tmp_path / ".agents" / "skills", "beta")
    skills, warnings = discover_skills(tmp_path, builtin_dir=tmp_path / "builtin")
    assert warnings == []
    assert {s.name: s.source for s in skills} == {"alpha": "builtin", "beta": "workspace"}


def test_discover_workspace_shadows_builtin(tmp_path: Path):
    _write_skill(tmp_path / "builtin", "same")
    _write_skill(tmp_path / ".agents" / "skills", "same", body="# Workspace wins\n")
    skills, _ = discover_skills(tmp_path, builtin_dir=tmp_path / "builtin")
    assert len(skills) == 1
    assert skills[0].source == "workspace"
    assert skills[0].body() == "# Workspace wins"


def test_discover_skips_invalid_with_warning(tmp_path: Path):
    _write_skill(tmp_path / ".agents" / "skills", "good")
    _write_skill(tmp_path / ".agents" / "skills", "Bad_Name",
                 front="---\nname: Bad_Name\ndescription: x\n---\n")
    skills = _discover(tmp_path)
    warnings = discover_skills(tmp_path, builtin_dir=tmp_path / "missing-builtin")[1]
    assert [s.name for s in skills] == ["good"]
    assert len(warnings) == 1 and "Bad_Name" in warnings[0]


def test_discover_requires_description(tmp_path: Path):
    _write_skill(tmp_path / ".agents" / "skills", "nodesc", front="---\nname: nodesc\n---\n")
    assert _discover(tmp_path) == []


def test_discover_name_must_match_folder(tmp_path: Path):
    d = tmp_path / ".agents" / "skills" / "folder-a"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: other-name\ndescription: x\n---\n", encoding="utf-8")
    assert _discover(tmp_path) == []


def test_discover_parses_allowed_tools_and_compatibility(tmp_path: Path):
    _write_skill(tmp_path / ".agents" / "skills", "ro", front=(
        "---\nname: ro\ndescription: x\nallowed-tools: file_read grep\n"
        "compatibility: read-only\n---\n"
    ))
    skill = _discover(tmp_path)[0]
    assert skill.allowed_tools == ("file_read", "grep")
    assert skill.compatibility == "read-only"


def test_skill_body_strips_frontmatter_and_caps(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("cody.skills.MAX_BODY_CHARS", 50)
    _write_skill(tmp_path / ".agents" / "skills", "big", body="x" * 500 + "\n")
    body = _discover(tmp_path)[0].body()
    assert not body.startswith("---")
    assert "skill body truncated" in body
    assert len(body) <= 50 + len("\n...[skill body truncated]")


def test_builtin_skills_ship_with_playbooks():
    assert BUILTIN_DIR.is_dir()
    names = {p.name for p in BUILTIN_DIR.iterdir() if (p / "SKILL.md").is_file()}
    assert {"codebase-explorer", "change-reviewer"} <= names
    skills = discover_skills(Path("."), builtin_dir=BUILTIN_DIR)[0]
    for name in ("codebase-explorer", "change-reviewer"):
        skill = next(s for s in skills if s.name == name)
        assert skill.source == "builtin"
        assert skill.allowed_tools  # playbooks declare their read-only toolsets
        assert len(skill.body()) > 200


# --- prompt catalog ---


def _demo(tmp_path: Path) -> Skill:
    _write_skill(tmp_path / ".agents" / "skills", "demo-skill")
    return _discover(tmp_path)[0]


def test_system_prompt_catalog(tmp_path: Path):
    prompt = build_system_prompt(tmp_path, mode="build", skills=[_demo(tmp_path)])
    assert "Skills\n" in prompt
    assert "demo-skill — Does demo-skill things." in prompt
    assert "read it with file_read" in prompt


def test_system_prompt_without_skills_has_no_section(tmp_path: Path):
    assert "Skills\n" not in build_system_prompt(tmp_path, mode="build")


def test_system_prompt_builtin_line_mentions_skill_param(tmp_path: Path):
    skill = Skill(name="bi", description="D", path=tmp_path, source="builtin")
    prompt = build_system_prompt(tmp_path, mode="build", skills=[skill])
    assert "(built-in; drive it via the subagent tool's `skill` parameter)" in prompt


def test_system_prompt_catalog_caps(tmp_path: Path):
    skills = [Skill(name=f"s{i}", description="d", path=tmp_path, source="workspace")
              for i in range(MAX_SKILLS_IN_PROMPT + 5)]
    prompt = build_system_prompt(tmp_path, mode="build", skills=skills)
    assert "…and 5 more skills" in prompt


def test_subagent_prompt_injects_skill_body(tmp_path: Path):
    skill = _demo(tmp_path)
    prompt = build_subagent_prompt(tmp_path, mode="build", skills=[skill], skill=skill)
    assert "Active skill: demo-skill" in prompt
    assert "# Body" in prompt
    assert "Skill directory:" in prompt
    assert "demo-skill — Does demo-skill things." in prompt  # catalog too


def test_subagent_prompt_without_skill(tmp_path: Path):
    prompt = build_subagent_prompt(tmp_path, mode="build")
    assert "Active skill:" not in prompt
    assert "Skills\n" not in prompt


# --- subagent runner integration ---


def _msg(content="done"):
    return SimpleNamespace(role="assistant", content=content, tool_calls=None)


class ScriptedLLM:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def chat(self, *, model, messages, tools, temperature=0.2, max_tokens=None,
             stream=False, on_delta=None, on_reasoning=None, on_stream_reset=None,
             cancel_token=None, on_progress=None):
        self.calls.append({"model": model, "messages": list(messages), "tools": tools})
        outcome = self.outcomes.pop(0) if self.outcomes else _msg()
        return ChatResult(message=outcome, raw={"streamed": True}, usage=None, elapsed_s=0.0)


def _attach(tmp_path: Path, llm, skills, mode: str = "build"):
    agent = Agent(llm=llm, tools=ToolRegistry(tmp_path, mode=mode), model="test-model")
    events = []
    runner = SubagentRunner(parent=agent, emit=events.append, cwd=tmp_path, skills=skills)
    agent.tools.set_subagent_runner(runner)
    return agent


def _runner_skills(tmp_path: Path, front: str, name: str = "researcher") -> list[Skill]:
    _write_skill(tmp_path / "builtin", name, front=front)
    return discover_skills(tmp_path, builtin_dir=tmp_path / "builtin")[0]


def test_subagent_skill_injects_body_and_seeds_whitelist(tmp_path: Path):
    skills = _runner_skills(
        tmp_path,
        "---\nname: researcher\ndescription: Research.\nallowed-tools: file_read grep glob\n---\n# Playbook\nBe terse.\n",
    )
    llm = ScriptedLLM([_msg("child report")])
    agent = _attach(tmp_path, llm, skills)
    out = agent.tools.dispatch("subagent", {"task": "Find x", "skill": "researcher"})
    assert "child report" in out
    sys_prompt = llm.calls[0]["messages"][0]["content"]
    assert "Active skill: researcher" in sys_prompt
    assert "Be terse." in sys_prompt
    names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert names == {"file_read", "grep", "glob"}


def test_subagent_unknown_skill_error(tmp_path: Path):
    llm = ScriptedLLM([])
    agent = _attach(tmp_path, llm, [])
    out = agent.tools.dispatch("subagent", {"task": "x", "skill": "nope"})
    assert out.startswith("Error: unknown skill 'nope'")
    assert llm.calls == []


def test_subagent_skill_and_explicit_tools_intersect(tmp_path: Path):
    skills = _runner_skills(tmp_path, "---\nname: ro\ndescription: x\nallowed-tools: file_read grep\n---\n", name="ro")
    llm = ScriptedLLM([_msg("ok")])
    agent = _attach(tmp_path, llm, skills)
    out = agent.tools.dispatch("subagent", {"task": "x", "skill": "ro", "tools": ["file_read", "run_shell"]})
    assert "ok" in out
    names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert names == {"file_read"}


def test_subagent_skill_intersection_empty_error(tmp_path: Path):
    skills = _runner_skills(tmp_path, "---\nname: ro\ndescription: x\nallowed-tools: file_read\n---\n", name="ro")
    llm = ScriptedLLM([_msg("ok")])
    agent = _attach(tmp_path, llm, skills)
    out = agent.tools.dispatch("subagent", {"task": "x", "skill": "ro", "tools": ["run_shell"]})
    assert "leaves no usable tools" in out
    assert llm.calls == []


def test_subagent_skill_tools_unavailable_in_mode(tmp_path: Path):
    skills = _runner_skills(
        tmp_path, "---\nname: builder\ndescription: x\nallowed-tools: file_write\n---\n",
        name="builder",
    )
    llm = ScriptedLLM([_msg("ok")])
    agent = _attach(tmp_path, llm, skills, mode="plan")
    out = agent.tools.dispatch("subagent", {"task": "x", "skill": "builder"})
    assert "requires tools not available" in out
    assert llm.calls == []


def test_subagent_tool_schema_has_skill(tmp_path: Path):
    agent = _attach(tmp_path, ScriptedLLM([]), [])
    spec = next(s for s in agent.tools.specs() if s["function"]["name"] == "subagent")
    props = spec["function"]["parameters"]["properties"]
    assert "skill" in props
    assert "task" in props


def test_subagent_skill_wrong_type_error(tmp_path: Path):
    agent = _attach(tmp_path, ScriptedLLM([]), [])
    out = agent.tools.dispatch("subagent", {"task": "x", "skill": 42})
    assert "skill must be a string" in out
