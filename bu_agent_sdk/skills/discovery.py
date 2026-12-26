"""Discover SKILL.md files at startup and parse only their metadata."""

from dataclasses import dataclass, field
from pathlib import Path

from bu_agent_sdk.skills.parser import SkillParseError, parse_skill_frontmatter

SKILL_FILENAME = "SKILL.md"
MAX_SKILLS_PER_ROOT = 100


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    short_description: str | None
    path: Path
    root: Path


@dataclass
class SkillCatalog:
    skills: dict[str, SkillInfo] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    roots: list[Path] = field(default_factory=list)

    def get(self, name: str) -> SkillInfo | None:
        return self.skills.get(name)

    def names(self) -> list[str]:
        return sorted(self.skills)


def discover_skills(roots: list[Path]) -> SkillCatalog:
    """Scan skills roots for <name>/SKILL.md, isolating per-skill errors."""
    catalog = SkillCatalog(roots=list(roots))
    seen_roots: set[Path] = set()
    for root in roots:
        try:
            resolved_root = root.resolve()
        except OSError as exc:
            catalog.warnings.append(f"Cannot resolve skills root {root}: {exc}")
            continue
        if resolved_root in seen_roots:
            continue
        seen_roots.add(resolved_root)
        catalog.roots.append(resolved_root)
        if not resolved_root.is_dir():
            continue

        try:
            entries = sorted(resolved_root.iterdir(), key=lambda p: p.name.lower())
        except OSError as exc:
            catalog.warnings.append(f"Cannot scan skills root {resolved_root}: {exc}")
            continue

        for entry in entries[:MAX_SKILLS_PER_ROOT]:
            if not entry.is_dir():
                continue
            skill_md = entry / SKILL_FILENAME
            if not skill_md.is_file():
                continue
            try:
                contents = skill_md.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                catalog.warnings.append(f"Skipped {skill_md}: cannot read ({exc})")
                continue
            try:
                frontmatter = parse_skill_frontmatter(contents, default_name=entry.name)
            except SkillParseError as exc:
                catalog.warnings.append(f"Skipped {skill_md}: {exc}")
                continue

            if frontmatter.name in catalog.skills:
                catalog.warnings.append(
                    f"Skipped {skill_md}: duplicate skill name '{frontmatter.name}'"
                )
                continue

            catalog.skills[frontmatter.name] = SkillInfo(
                name=frontmatter.name,
                description=frontmatter.description,
                short_description=frontmatter.short_description,
                path=skill_md,
                root=entry.resolve(),
            )
    return catalog
