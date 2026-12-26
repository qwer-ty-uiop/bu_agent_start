"""Load a selected skill's SKILL.md or a supporting resource on demand."""

from pathlib import Path

from bu_agent_sdk.skills.discovery import SkillCatalog, SkillInfo

MAX_SKILL_CHARS = 12000


def _list_relative_files(root: Path, limit: int = 20) -> list[str]:
    try:
        files = sorted(
            str(p.relative_to(root)).replace("\\", "/")
            for p in root.rglob("*")
            if p.is_file()
        )
    except OSError:
        return []
    return files[:limit]


def resolve_skill_file(
    catalog: SkillCatalog, name: str, resource: str | None = None
) -> tuple[SkillInfo | None, Path | None, str | None]:
    """Resolve a skill resource path, rejecting escapes outside the skill directory."""
    info = catalog.get(name)
    if info is None:
        available = ", ".join(catalog.names()) or "(none)"
        return None, None, f"Unknown skill '{name}'. Available skills: {available}"

    if resource is None:
        return info, info.path, None

    candidate = Path(resource)
    if candidate.is_absolute() or ".." in candidate.parts:
        return (
            info,
            None,
            "Invalid resource path: use a relative path inside the skill directory.",
        )

    try:
        target = (info.root / candidate).resolve()
        skill_root = info.root.resolve()
    except OSError as exc:
        return info, None, f"Cannot resolve resource path: {exc}"

    if target != skill_root and skill_root not in target.parents:
        return (
            info,
            None,
            "Invalid resource path: path escapes the skill directory.",
        )
    return info, target, None


def load_skill(
    catalog: SkillCatalog,
    name: str,
    resource: str | None = None,
    *,
    max_chars: int = MAX_SKILL_CHARS,
) -> str:
    """Return the formatted contents of SKILL.md or a supporting resource."""
    info, path, error = resolve_skill_file(catalog, name, resource)
    if error:
        return error
    assert info is not None and path is not None

    if not path.exists():
        available = _list_relative_files(info.root)
        hint = f" Available files: {', '.join(available)}" if available else ""
        return f"Resource not found in skill '{name}': {resource}{hint}"
    if path.is_dir():
        return f"Resource is a directory: {resource}; specify a file path."

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"Cannot read skill resource '{name}/{resource or 'SKILL.md'}': {exc}"

    rel = path.relative_to(info.root).as_posix()
    if len(text) > max_chars:
        text = (
            text[:max_chars]
            + f"\n... [truncated: {len(text) - max_chars} chars omitted; "
            "read the file in sections with read if needed]"
        )
    return f"Skill '{name}' / {rel}:\n{text}"
