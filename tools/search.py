"""Search tools: glob pattern matching and grep content search."""

import re
from typing import Annotated

from bu_agent_sdk.tools import Depends, tool

from tools.common import read_text_safe, truncate
from tools.sandbox import SandboxContext, get_sandbox_context

NOISE_DIRS = {".git", "__pycache__"}
MATCH_WINDOW = 80


def _has_noise_dir(parts) -> bool:
    return any(part in NOISE_DIRS for part in parts)


def _match_snippet(line: str, regex: re.Pattern[str]) -> str:
    """Show a window centered on the match rather than truncating the first N chars."""
    match = regex.search(line)
    if match is None:
        return truncate(line, 200)
    start = max(0, match.start() - MATCH_WINDOW)
    end = min(len(line), match.end() + MATCH_WINDOW)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(line) else ""
    return f"{prefix}{line[start:end]}{suffix}"


@tool("Find files matching a glob pattern; returns sorted, paginated results")
async def glob_search(
    pattern: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    path: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> str:
    """Find files matching a glob pattern like **/*.py.

    Args:
        pattern: Glob pattern to match against file paths.
        path: Optional subdirectory to search (default: working directory).
        limit: Maximum files to return (default: 50, max: 200).
        offset: 0-based index to start from for paging through results.
    """
    if limit < 1 or limit > 200:
        return "Error: limit must be between 1 and 200."
    if offset < 0:
        return "Error: offset must be >= 0."

    try:
        search_dir = ctx.resolve_path(path) if path else ctx.working_dir
    except Exception as e:
        return f"Security error: {e}"

    if not search_dir.exists():
        return f"Search directory not found: {path}"
    if not search_dir.is_dir():
        return f"Search path is not a directory: {path}"

    try:
        matches = sorted(
            (
                m.relative_to(ctx.root_dir)
                for m in search_dir.glob(pattern)
                if m.is_file() and not _has_noise_dir(m.relative_to(search_dir).parts)
            ),
            key=lambda p: str(p).lower(),
        )
    except Exception as e:
        return f"Error: {e}"

    total = len(matches)
    if total == 0:
        return f"No files match pattern: {pattern}"
    if offset >= total:
        return f"Offset {offset} is beyond the {total} file(s) found; use a smaller offset."

    start = offset
    end = min(start + limit, total)
    lines = [str(p) for p in matches[start:end]]
    header = f"Found {total} file(s) for '{pattern}' (showing {start + 1}-{end}; ignored .git, __pycache__)"
    body = "\n".join(lines)
    if end < total:
        body += f"\n... [more: {total - end} file(s) remaining; call glob_search with offset={end}]"
    return f"{header}\n{body}"


@tool("Search file contents with regex; reports skipped files and match windows")
async def grep(
    pattern: str,
    ctx: Annotated[SandboxContext, Depends(get_sandbox_context)],
    path: str | None = None,
    limit: int = 50,
    offset: int = 0,
    case_sensitive: bool = True,
    context_lines: int = 0,
) -> str:
    """Search file contents recursively with a regular expression.

    Args:
        pattern: Regular expression to search for.
        path: Optional file or subdirectory to search (default: working directory).
        limit: Maximum result lines to return (default: 50, max: 200).
        offset: 0-based index to start from for paging through results.
        case_sensitive: Set to false for case-insensitive matching.
        context_lines: Number of surrounding lines to include around each match (0-5).
    """
    if limit < 1 or limit > 200:
        return "Error: limit must be between 1 and 200."
    if offset < 0:
        return "Error: offset must be >= 0."
    if context_lines < 0 or context_lines > 5:
        return "Error: context_lines must be between 0 and 5."

    try:
        search_path = ctx.resolve_path(path) if path else ctx.working_dir
    except Exception as e:
        return f"Security error: {e}"

    if not search_path.exists():
        return f"Search path not found: {path}"

    try:
        regex = re.compile(pattern, 0 if case_sensitive else re.IGNORECASE)
    except re.error as e:
        return f"Invalid regex: {e}"

    files = (
        [search_path]
        if search_path.is_file()
        else sorted(
            (p for p in search_path.rglob("*") if p.is_file()),
            key=lambda p: str(p).lower(),
        )
    )

    results: list[str] = []
    skipped: list[str] = []
    for file_path in files:
        if _has_noise_dir(file_path.relative_to(search_path).parts):
            continue
        try:
            rel_path = file_path.relative_to(ctx.root_dir)
        except ValueError:
            rel_path = file_path

        content, _encoding, error, _confidence = read_text_safe(file_path)
        if content is None:
            skipped.append(f"{rel_path}: {error}")
            continue

        lines = content.splitlines()
        hits = {i for i, line in enumerate(lines, 1) if regex.search(line)}
        if not hits:
            continue
        window = set(hits)
        if context_lines:
            for hit in hits:
                window.update(range(max(1, hit - context_lines), min(len(lines), hit + context_lines) + 1))

        for lineno in sorted(window):
            if lineno in hits:
                results.append(f"{rel_path}:{lineno}: {_match_snippet(lines[lineno - 1], regex)}")
            else:
                results.append(f"{rel_path}-{lineno}- {truncate(lines[lineno - 1], 200)}")

    total = len(results)
    if total == 0:
        msg = f"No matches for: {pattern}"
        if skipped:
            msg += (
                f"\n... [warning: {len(skipped)} file(s) could not be read and may contain matches:\n"
                + "\n".join(skipped[:10])
                + (f"\n... (+{len(skipped) - 10} more)" if len(skipped) > 10 else "")
                + "]"
            )
        return msg
    if offset >= total:
        return f"Offset {offset} is beyond the {total} result line(s) found; use a smaller offset."

    start = offset
    end = min(start + limit, total)
    body = "\n".join(results[start:end])
    if end < total:
        body += f"\n... [more: {total - end} result line(s) remaining; call grep with offset={end}]"
    if skipped:
        body += (
            f"\n... [warning: {len(skipped)} file(s) skipped and may contain matches:\n"
            + "\n".join(skipped[:10])
            + (f"\n... (+{len(skipped) - 10} more)" if len(skipped) > 10 else "")
            + "]"
        )
    return f"Found {total} result line(s) for '{pattern}' (showing {start + 1}-{end})\n{body}"
