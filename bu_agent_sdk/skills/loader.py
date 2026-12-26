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


def _continuation_hint(
    name: str,
    resource: str | None,
    next_offset: int,
    char_offset: int = 0,
) -> str:
    args = [f'name="{name}"']
    if resource is not None:
        args.append(f'resource="{resource}"')
    args.append(f"offset={next_offset}")
    if char_offset:
        args.append(f"char_offset={char_offset}")
    return f"call skill_load({', '.join(args)}) to continue"


def load_skill(
    catalog: SkillCatalog,
    name: str,
    resource: str | None = None,
    *,
    offset: int = 1,
    char_offset: int = 0,
    max_chars: int = MAX_SKILL_CHARS,
) -> str:
    """Return the formatted contents of SKILL.md or a supporting resource.

    Long files are paged by line with ``offset``; when a single line is longer
    than the page budget, ``char_offset`` resumes inside that line. Pass the
    values from the returned continuation hint to read the whole file, so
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
    if char_offset < 0:
        return f"Error: char_offset must be >= 0 (got {char_offset})."
    if offset == 1 and char_offset == 0 and len(text) <= max_chars:
        return f"Skill '{name}' / {rel}:\n{text}"

    lines = text.splitlines()
    total = len(lines)
    if offset > total:
        return (
            f"Line offset {offset} is beyond the end of skill '{name}' "
            f"resource '{rel}' (total {total} lines)."
        )
    start_line_length = len(lines[offset - 1])
    if char_offset > 0 and char_offset >= start_line_length:
        return (
            f"Character offset {char_offset} is beyond the end of line {offset} "
            f"in skill '{name}' resource '{rel}' (line length {start_line_length})."
        )

    kept: list[str] = []
    used = 0
    line_no = offset
    pos = char_offset
    partial_line_no: int | None = None
    next_offset: int | None = None
    next_char = 0
    while line_no <= total:
        line = lines[line_no - 1]
        remaining = line[pos:]
        separator = 1 if kept else 0
        cost = separator + len(remaining)
        if used + cost <= max_chars:
            kept.append(remaining)
            used += cost
            line_no += 1
            pos = 0
            continue
        available = max_chars - used - separator
        if kept or available <= 0:
            # Preserve line-based paging: a line that did not fit stays whole
            # for the next page instead of being split mid-line.
            next_offset = line_no
            next_char = 0
        else:
            # The very first line of this page is longer than one page:
            # return a prefix and let char_offset resume inside the line.
            kept.append(remaining[:available])
            partial_line_no = line_no
            next_char = pos + available
        break

    if partial_line_no is not None:
        last_line = partial_line_no
    elif next_offset is not None:
        last_line = next_offset - 1
    else:
        last_line = total

    sections = [
        f"Skill '{name}' / {rel} (lines {offset}-{last_line} of {total}):",
        "\n".join(kept),
    ]
    if partial_line_no is not None:
        remaining_chars = len(lines[partial_line_no - 1]) - next_char
        sections.append(
            f"... [line {partial_line_no} has {remaining_chars} char(s) remaining; "
            f"{_continuation_hint(name, resource, partial_line_no, next_char)}]"
        )
    elif next_offset is not None:
        sections.append(
            f"... [more: {total - next_offset + 1} line(s) remaining; "
            f"{_continuation_hint(name, resource, next_offset)}]"
        )
    return "\n".join(sections)
