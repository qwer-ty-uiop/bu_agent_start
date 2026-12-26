"""File operation tools: read, write, edit."""

import asyncio
import stat as stat_module
from pathlib import Path
from typing import Annotated, Literal

from bu_agent_sdk.tools import Depends, tool

from tools.common import decode_bytes_smart, replace_text_in_file, truncate
from tools.sandbox import SandboxContext, get_sandbox_context

MAX_READ_LINES = 500
# Line separators that str.splitlines() recognizes besides "\n" and "\r\n".
_EXOTIC_LINE_CHARS = "\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"


def _slice_lf_lines(text: str, start: int, end: int, total: int) -> list[str]:
    """Extract lines [start, end) from LF-only text; split from the nearer end."""
    if start == 0:
        return text.split("\n", end - start)[: end - start]
    if start <= total - start:
        segment = text.split("\n", start)[-1]
        return segment.split("\n", end - start)[: end - start]
    # Split only the tail from the right; the first piece ends with line `start`.
    splits = total - start - (0 if text.endswith("\n") else 1)
    parts = text.rsplit("\n", splits) if splits > 0 else [text]
    first = parts[0]
    line_start = first.rfind("\n") + 1
    lines = [first[line_start:]]
    need = end - start
    if need > 1:
        lines.extend(parts[1:need])
    return lines


def _format_read(
    file_path: str,
    start: int,
    end: int,
    total: int,
    lines: list[str],
    encoding: str,
) -> str:
    numbered = [f"{i + 1:4d}  {line}" for i, line in enumerate(lines, start)]
    header = f"{file_path}: lines {start + 1}-{end} of {total}"
    if encoding != "utf-8":
        header += f" [encoding: {encoding}]"
    body = truncate("\n".join(numbered), hint="use bash to inspect long lines")
    if end < total:
        body += f"\n... [more: {total - end} lines remaining; call read with offset={end + 1}]"
    return f"{header}\n{body}"


def _read_text_file(file_path: str, path: Path, offset: int, limit: int) -> str:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return f"Error reading file: {exc}"
    if not raw:
        return f"File is empty: {file_path}"

    # Fast path: valid UTF-8. Pure-LF files avoid materializing every line;
    # CRLF/CR/mixed files use splitlines() for exact line-ending semantics.
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is not None and (
        "\r" in text or any(ch in text for ch in _EXOTIC_LINE_CHARS)
    ):
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return f"File is empty: {file_path}"
        start = offset - 1
        if start >= total:
            return (
                f"Line offset {offset} is beyond the end of {file_path} "
                f"(total {total} lines)."
            )
        end = min(start + limit, total)
        return _format_read(file_path, start, end, total, lines[start:end], "utf-8")
    if text is not None:
        newlines = text.count("\n")
        total = newlines if text.endswith("\n") else newlines + 1
        start = offset - 1
        if start >= total:
            return (
                f"Line offset {offset} is beyond the end of {file_path} "
                f"(total {total} lines)."
            )
        end = min(start + limit, total)
        lines = _slice_lf_lines(text, start, end, total)
        return _format_read(file_path, start, end, total, lines, "utf-8")

    # Slow path: other encodings, mixed newlines or exotic line separators.
    content, encoding, error, _confidence = decode_bytes_smart(raw)
    if content is None:
        return error or f"Error reading file: {file_path}"
    lines = content.splitlines()
    total = len(lines)
    if total == 0:
        return f"File is empty: {file_path}"
    start = offset - 1
    if start >= total:
        return (
            f"Line offset {offset} is beyond the end of {file_path} "
            f"(total {total} lines)."
        )
    end = min(start + limit, total)
    return _format_read(file_path, start, end, total, lines[start:end], encoding)


@tool("Read a numbered line range from a file; locate with grep/glob_search first", supports_parallel=True)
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

    try:
        file_stat = path.stat()
    except OSError:
        return f"File not found: {file_path}"
    if stat_module.S_ISDIR(file_stat.st_mode):
        return f"Path is a directory: {file_path}; use glob_search to list files."

    # Small files complete faster inline; large reads are offloaded so parallel
    # tool calls and CLI streaming are not blocked by the event loop.
    if file_stat.st_size <= 128 * 1024:
        return _read_text_file(file_path, path, offset, limit)
    return await asyncio.to_thread(_read_text_file, file_path, path, offset, limit)


def _write_file(
    file_path: str,
    path: Path,
    content: str,
    mode: str,
    old_string: str | None,
    replace_all: bool,
) -> str:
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

    return await asyncio.to_thread(
        _write_file, file_path, path, content, mode, old_string, replace_all
    )


def _edit_file(
    path: Path, old_string: str, new_string: str, replace_all: bool
) -> str:
    return replace_text_in_file(
        path, old_string, new_string, replace_all=replace_all
    )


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

    try:
        mode = path.stat().st_mode
    except OSError:
        return f"File not found: {file_path}"
    if stat_module.S_ISDIR(mode):
        return f"Path is a directory: {file_path}"
    return await asyncio.to_thread(_edit_file, path, old_string, new_string, replace_all)


def _delete_file(path: Path, file_path: str) -> str:
    try:
        mode = path.stat().st_mode
    except OSError:
        return f"File not found: {file_path}"
    if stat_module.S_ISDIR(mode):
        return f"Path is a directory: {file_path}; recursive deletion is not allowed."
    try:
        path.unlink()
    except OSError as e:
        return f"Error deleting file: {e}"
    return f"Deleted {file_path}"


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
    return await asyncio.to_thread(_delete_file, path, file_path)


def _move_file(
    src: Path,
    dst: Path,
    source: str,
    destination: str,
    overwrite: bool,
) -> str:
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
    return await asyncio.to_thread(_move_file, src, dst, source, destination, overwrite)
