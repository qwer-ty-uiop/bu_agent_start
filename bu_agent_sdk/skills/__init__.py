"""Skill discovery, catalog rendering, and progressive loading."""

from bu_agent_sdk.skills.catalog import MAX_CATALOG_CHARS, render_catalog_section
from bu_agent_sdk.skills.discovery import SKILL_FILENAME, SkillCatalog, SkillInfo, discover_skills
from bu_agent_sdk.skills.loader import load_skill, resolve_skill_file
from bu_agent_sdk.skills.parser import SkillFrontmatter, SkillParseError, parse_skill_frontmatter


def get_skill_catalog() -> SkillCatalog:
    """Dependency injection marker. Override this in the agent."""
    raise RuntimeError("get_skill_catalog() must be overridden via dependency_overrides")


__all__ = [
    "MAX_CATALOG_CHARS",
    "SKILL_FILENAME",
    "SkillCatalog",
    "SkillFrontmatter",
    "SkillInfo",
    "SkillParseError",
    "discover_skills",
    "get_skill_catalog",
    "load_skill",
    "parse_skill_frontmatter",
    "render_catalog_section",
    "resolve_skill_file",
]
