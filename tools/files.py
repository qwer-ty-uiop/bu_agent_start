"""File operation tools: read, write, edit."""

from typing import Annotated, Literal

from bu_agent_sdk.tools import Depends, tool

from tools.common import read_text_safe, replace_text_in_file, truncate
from tools.sandbox import SandboxContext, get_sandbox_context

MAX_READ_LINES = 500


@tool("Read a numbered line range from a file; locate with grep/glob_search first")
async def read(
    file_path: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    offset: int = 1,
    limit: int = 200,
) -> str:
    """Read a file in numbered line slices.

    Args:
        file_path: Path to the file, relative to the working directory.
        offset: 1-based line number to start from (default: 1).
        limit: Maximum lines to return (default: 200, max: 500).
    """
    if offset < 1:
        return "Error: offset must be >= 1."
    if limit < 1 or limit > MAX_READ_LINES:
        return f"Error: limit must be between 1 and {MAX_READ_LINES}."

    try:
        path = ctx.resolve_path(file_path)
    except Exception as e:
        return f"Security error: {e}"

    if not path.exists():
        return f"File not found: {file_path}"
    if path.is_dir():
        return f"Path is a directory: {file_path}; use glob_search to list files."

    content, encoding, error, _confidence = read_text_safe(path)
    if content is None:
        return error or f"Error reading file: {file_path}"

    lines = content.splitlines()
    total = len(lines)
    if total == 0:
        return f"File is empty: {file_path}"

    start = offset - 1
    end = min(start + limit, total)
    if start >= total:
        return f"Line offset {offset} is beyond the end of {file_path} (total {total} lines)."

    numbered = [f"{i + 1:4d}  {line}" for i, line in enumerate(lines[start:end], start)]
    header = f"{file_path}: lines {start + 1}-{end} of {total}"
    if encoding != "utf-8":
        header += f" [encoding: {encoding}]"
    body = truncate("\n".join(numbered), hint="use bash to inspect long lines")
    if end < total:
        body += f"\n... [more: {total - end} lines remaining; call read with offset={end + 1}]"
    return f"{header}\n{body}"


@tool("Create a file, overwrite it, or replace a specific text span")
async def write(
    file_path: str,
    content: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    mode: Literal["create", "overwrite", "replace"] = "create",
    old_string: str | None = None,
    replace_all: bool = False,
) -> str:
    """Write a new file, overwrite an existing one, or replace text in place.

    Args:
        file_path: Path to the file, relative to the working directory.
        content: Full contents for create/overwrite; replacement text for replace mode.
        mode: "create" (default, fails if file exists), "overwrite" (full rewrite), or "replace" (replace old_string inside the existing file).
        old_string: Exact text to replace; required when mode="replace".
        replace_all: Allow replacing all matches in replace mode (default: require unique match).
    """
    try:
        path = ctx.resolve_path(file_path)
    except Exception as e:
        return f"Security error: {e}"

    if mode == "replace":
        if not path.exists():
            return f"File not found: {file_path}"
        if path.is_dir():
            return f"Path is a directory: {file_path}"
        if old_string is None:
            return "Error: old_string is required when mode='replace'."
        return replace_text_in_file(path, old_string, content, replace_all=replace_all)

    if path.exists() and mode == "create":
        return (
            f"File already exists: {file_path}. "
            "Read it first, then use mode='overwrite' to rewrite it entirely, "
            "mode='replace' with old_string for a partial edit, or the edit tool."
        )
    if path.is_dir():
        return f"Path is a directory: {file_path}"

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as e:
        return f"Error writing file: {e}"

    size = len(content.encode("utf-8"))
    lines = len(content.splitlines())
    verb = "Overwrote" if mode == "overwrite" else "Created"
    return f"{verb} {file_path} ({size} bytes, {lines} lines)"


@tool("Replace a specific text span in a file with unique-match checking")
async def edit(
    file_path: str,
    old_string: str,
    new_string: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    replace_all: bool = False,
) -> str:
    """Replace old_string with new_string in a file.

    Args:
        file_path: Path to the file, relative to the working directory.
        old_string: Exact text to find; must be unique unless replace_all=True.
        new_string: Replacement text.
        replace_all: Replace every occurrence instead of requiring a unique match.
    """
    try:
        path = ctx.resolve_path(file_path)
    except Exception as e:
        return f"Security error: {e}"

    if not path.exists():
        return f"File not found: {file_path}"
    if path.is_dir():
        return f"Path is a directory: {file_path}"
    return replace_text_in_file(path, old_string, new_string, replace_all=replace_all)


@tool("Delete a file inside the sandbox; directories are not removed")
async def delete(
    file_path: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
) -> str:
    """Delete a single file.

    Args:
        file_path: Path to the file, relative to the working directory.
        ctx: Sandbox context injected by the framework.
    """
    try:
        path = ctx.resolve_path(file_path)
    except Exception as e:
        return f"Security error: {e}"
    if not path.exists():
        return f"File not found: {file_path}"
    if path.is_dir():
        return f"Path is a directory: {file_path}; recursive deletion is not allowed."
    try:
        path.unlink()
    except OSError as e:
        return f"Error deleting file: {e}"
    return f"Deleted {file_path}"


@tool("Move or rename a file within the sandbox")
async def move(
    source: str,
    destination: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    overwrite: bool = False,
) -> str:
    """Move or rename a file within the sandbox.

    Args:
        source: Existing file path, relative to the working directory.
        destination: Target file path, relative to the working directory.
        ctx: Sandbox context injected by the framework.
        overwrite: Replace destination if it already exists (default: false).
    """
    try:
        src = ctx.resolve_path(source)
        dst = ctx.resolve_path(destination)
    except Exception as e:
        return f"Security error: {e}"
    if not src.exists():
        return f"Source not found: {source}"
    if src.is_dir() or dst.is_dir():
        return "Error: move only operates on files, not directories."
    if dst.exists() and not overwrite:
        return f"Destination already exists: {destination}; pass overwrite=True to replace it."
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            src.replace(dst)
        else:
            src.rename(dst)
    except OSError as e:
        return f"Error moving file: {e}"
    return f"Moved {source} -> {destination}"
