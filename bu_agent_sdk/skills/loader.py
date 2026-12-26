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


def _continuation_hint(name: str, resource: str | None, next_offset: int) -> str:
    if resource is None:
        return f'call skill_load(name="{name}", offset={next_offset}) to continue'
    return (
        f'call skill_load(name="{name}", resource="{resource}", '
        f"offset={next_offset}) to continue"
    )


def load_skill(
    catalog: SkillCatalog,
    name: str,
    resource: str | None = None,
    *,
    offset: int = 1,
    max_chars: int = MAX_SKILL_CHARS,
) -> str:
    """Return the formatted contents of SKILL.md or a supporting resource.

    Long files are paged by line: pass the returned next offset to continue, so
    skills outside the workspace sandbox never need the read tool.
    """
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
    if offset < 1:
        return f"Error: offset must be >= 1 (got {offset})."
    if offset == 1 and len(text) <= max_chars:
        return f"Skill '{name}' / {rel}:\n{text}"

    lines = text.splitlines()
    total = len(lines)
    if offset > total:
        return (
            f"Line offset {offset} is beyond the end of skill '{name}' "
            f"resource '{rel}' (total {total} lines)."
        )

    start_index = offset - 1
    kept: list[str] = []
    used = 0
    index = start_index
    long_line_note = ""
    while index < total:
        line = lines[index]
        cost = len(line) + (1 if kept else 0)
        if used + cost > max_chars:
            if not kept:
                kept.append(line[:max_chars])
                long_line_note = (
                    f"... [line truncated: {len(line) - max_chars} chars omitted]"
                )
                index += 1
            break
        kept.append(line)
        used += cost
        index += 1

    first_line = offset
    last_line = offset + len(kept) - 1
    sections = [
        f"Skill '{name}' / {rel} (lines {first_line}-{last_line} of {total}):",
        "\n".join(kept),
    ]
    if long_line_note:
        sections.append(long_line_note)
    if index < total:
        sections.append(
            f"... [more: {total - index} line(s) remaining; "
            f"{_continuation_hint(name, resource, index + 1)}]"
        )
    return "\n".join(sections)
