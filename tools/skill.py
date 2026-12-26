"""Progressive skill loading tool."""

from typing import Annotated

from bu_agent_sdk.skills import SkillCatalog, get_skill_catalog, load_skill
from bu_agent_sdk.tools import Depends, tool


@tool("Load a skill's SKILL.md instructions or a supporting resource on demand")
async def skill_load(
    name: str,
    catalog: Annotated[SkillCatalog, Depends(get_skill_catalog)],
    resource: str | None = None,
    offset: int = 1,
) -> str:
    """Load a selected skill's instructions or one of its supporting files.

    Args:
        name: Skill name from the available skills list in the System Prompt.
        catalog: Skill catalog injected by the framework.
        resource: Optional relative path inside the skill directory (e.g. templates/report.md); omit to read SKILL.md.
        offset: 1-based line number to continue from when a long file was truncated (default: 1).
    """
    if offset < 1:
        return "Error: offset must be >= 1."
    return load_skill(catalog, name, resource, offset=offset)
