"""Render only skill metadata into the System Prompt (Codex-style progressive disclosure)."""

from bu_agent_sdk.skills.discovery import SkillCatalog

MAX_CATALOG_CHARS = 4000

USAGE_INSTRUCTIONS = """\
- Trigger rules: If the user names a skill (`/skill-name` or plain text) OR the task clearly matches a skill's description above, you must use that skill for this turn. Do not carry skills across turns unless re-mentioned.
- Missing/blocked: If a named skill isn't listed or its files cannot be read, say so briefly and continue with the best fallback.
- How to use a skill (progressive disclosure):
  1) After deciding to use a skill, call `skill_load(name="<skill-name>")` and read its `SKILL.md` completely before taking task actions.
  2) When `SKILL.md` references supporting files (e.g. `templates/`, `references/`), call `skill_load(name="<skill-name>", resource="<relative-path>")` only for the files relevant to the current task.
  3) Progressive disclosure applies to selecting relevant files, not partially reading a chosen instruction file. Do not load unrelated references, scripts, or assets.
  4) Prefer provided scripts or templates over retyping large code blocks.
- Coordination and sequencing: If multiple skills apply, choose the minimal set that covers the request and state the order. Announce which skill(s) you use and why (one short line); if you skip an obvious skill, say why.
- Safety and fallback: If a skill cannot be applied cleanly (missing files, unclear instructions), state the issue, pick the next-best approach, and continue."""


def render_catalog_section(catalog: SkillCatalog) -> str:
    """Return the skill catalog block to append to the System Prompt."""
    if not catalog.skills:
        return ""

    lines = [
        "## Skills",
        "A skill is a reusable set of instructions stored in a `SKILL.md` file. "
        "Below is the list of skills available in this session. Each entry includes "
        "a name and description used only to decide whether to load the skill.",
        "### Available skills",
    ]
    for name in catalog.names():
        info = catalog.skills[name]
        lines.append(f"- {name}: {info.short_description or info.description}")

    if sum(len(line) for line in lines) > MAX_CATALOG_CHARS:
        lines = lines[:3] + [f"- {name}" for name in catalog.names()]

    lines.append("")
    lines.append(USAGE_INSTRUCTIONS)
    return "\n".join(lines)
