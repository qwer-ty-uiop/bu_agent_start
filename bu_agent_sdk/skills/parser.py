"""Parse and validate SKILL.md YAML frontmatter (Codex-style, no external YAML dependency)."""

from dataclasses import dataclass

MAX_NAME_LEN = 64
MAX_DESCRIPTION_LEN = 1024


class SkillParseError(ValueError):
    """Raised when a SKILL.md frontmatter block is missing or invalid."""


@dataclass(frozen=True)
class SkillFrontmatter:
    name: str
    description: str
    short_description: str | None = None


def _single_line(raw: str) -> str:
    return " ".join(raw.split())


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1].strip()
    return value


def extract_frontmatter(contents: str) -> str | None:
    """Return the text between the opening and closing --- delimiters."""
    lines = contents.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[1:index])
    return None


def parse_skill_frontmatter(
    contents: str, default_name: str
) -> SkillFrontmatter:
    """Parse name, description and optional metadata.short-description.

    Uses line-oriented key: value parsing so prose containing colons (e.g.
    ``description: Build for AWS: ECS``) works without quoting, similar to
    Codex's frontmatter repair logic.
    """
    block = extract_frontmatter(contents)
    if block is None:
        raise SkillParseError("missing YAML frontmatter delimited by ---")

    fields: dict[str, str] = {}
    in_metadata = False
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent > 0 and not in_metadata:
            continue
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = _unquote(value)
        if key == "metadata":
            in_metadata = True
            continue
        if indent > 0:
            if in_metadata and key == "short-description":
                fields["short_description"] = value
            continue
        in_metadata = False
        if key in ("name", "description"):
            fields[key] = value

    name = _single_line(fields.get("name") or default_name)
    description = _single_line(fields.get("description", ""))
    short_description = _single_line(fields.get("short_description", ""))

    if not name:
        raise SkillParseError("missing field `name`")
    if len(name) > MAX_NAME_LEN:
        raise SkillParseError(f"invalid name: exceeds maximum length of {MAX_NAME_LEN}")
    if not description:
        raise SkillParseError("missing field `description`")
    if len(description) > MAX_DESCRIPTION_LEN:
        raise SkillParseError(
            f"invalid description: exceeds maximum length of {MAX_DESCRIPTION_LEN}"
        )

    return SkillFrontmatter(
        name=name,
        description=description,
        short_description=short_description or None,
    )
