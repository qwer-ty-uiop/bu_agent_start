"""Search tools: glob pattern matching and grep content search."""

import asyncio
import os
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from bu_agent_sdk.tools import Depends, tool

from tools.common import read_text_safe, truncate
from tools.sandbox import SandboxContext, get_sandbox_context

NOISE_DIRS = {".git", "__pycache__"}
MATCH_WINDOW = 80
# Directory entries use cached metadata from scandir; small-file I/O latency
# dominates grep on Windows, so read/scan a batch of files concurrently.
_GREP_MAX_WORKERS = min(8, os.cpu_count() or 4)
_GREP_PARALLEL_THRESHOLD = 8
_GREP_POOL = ThreadPoolExecutor(
    max_workers=_GREP_MAX_WORKERS, thread_name_prefix="grep"
)


def _has_noise_dir(parts) -> bool:
    return any(part in NOISE_DIRS for part in parts)


def _match_snippet(line: str, start: int, end: int) -> str:
    """Show a window centered on the match rather than truncating the first N chars."""
    window_start = max(0, start - MATCH_WINDOW)
    window_end = min(len(line), end + MATCH_WINDOW)
    prefix = "..." if window_start > 0 else ""
    suffix = "..." if window_end < len(line) else ""
    return f"{prefix}{line[window_start:window_end]}{suffix}"


def _translate_segment(segment: str) -> str:
    out: list[str] = []
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if ch == "*":
            while i < n and segment[i] == "*":
                i += 1
            out.append("[^/]*")
            continue
        if ch == "?":
            out.append("[^/]")
        elif ch == "[":
            j = i + 1
            if j < n and segment[j] in ("!", "^"):
                j += 1
            if j < n and segment[j] == "]":
                j += 1
            while j < n and segment[j] != "]":
                j += 1
            if j >= n:
                out.append(r"\[")
            else:
                stuff = segment[i + 1 : j]
                if stuff.startswith(("!", "^")):
                    stuff = "^" + stuff[1:]
                escaped = stuff.replace("\\", "\\\\")
                out.append(f"[{escaped}]")
                i = j
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


@lru_cache(maxsize=128)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    if os.path.isabs(pattern):
        raise ValueError("Non-relative patterns are unsupported")
    normalized = pattern.replace("\\", "/") if os.name == "nt" else pattern
    raw_parts = normalized.split("/")
    parts: list[str] = []
    for segment in raw_parts:
        if segment in ("", "."):
            continue
        if segment == "..":
            if parts and parts[-1] not in ("**", ".."):
                parts.pop()
                continue
            raise ValueError("Pattern escapes the search directory")
        parts.append(segment)
    pieces: list[str] = []
    last = len(parts) - 1
    for index, segment in enumerate(parts):
        if segment == "**":
            if index == last:
                pieces.append(".*")
            else:
                pieces.append("(?:[^/]+/)*")
        else:
            pieces.append(_translate_segment(segment))
            if index < last:
                pieces.append("/")
    flags = re.IGNORECASE if os.name == "nt" else 0
    return re.compile(f"^{''.join(pieces)}$", flags)


def _walk_files(root: Path):
    """Yield (full_path, posix_relative_path), pruning noise directories before descent.

    Directory and file symlinks are not followed, so links pointing outside
    the sandbox are never read by glob/grep.
    """
    stack: list[tuple[str, str]] = [(str(root), "")]
    while stack:
        dirpath, prefix = stack.pop()
        try:
            with os.scandir(dirpath) as entries_iter:
                entries = list(entries_iter)
        except OSError:
            continue
        subdirs: list[tuple[str, str]] = []
        for entry in entries:
            name = entry.name
            if name in NOISE_DIRS:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    subdirs.append((entry.path, f"{prefix}{name}/"))
                elif entry.is_file(follow_symlinks=False):
                    yield entry.path, prefix + name
            except OSError:
                continue
        for item in reversed(subdirs):
            stack.append(item)


def _base_display_prefix(search_dir: Path, root_dir: Path) -> str | None:
    """Return the output prefix for a search dir relative to root_dir, or None if outside."""
    try:
        rel = search_dir.relative_to(root_dir)
    except ValueError:
        return None
    text = str(rel)
    return "" if text == "." else text + os.sep


def _glob_search_sync(
    pattern: str,
    search_dir: Path,
    root_dir: Path,
    limit: int,
    offset: int,
) -> str:
    try:
        regex = _compile_glob(pattern)
        prefix = _base_display_prefix(search_dir, root_dir)
        matches: list[str] = []
        convert_sep = os.sep != "/"
        for full, rel in _walk_files(search_dir):
            if regex.match(rel):
                if prefix is None:
                    matches.append(full)
                else:
                    matches.append(prefix + (rel.replace("/", os.sep) if convert_sep else rel))
    except Exception as e:
        return f"Error: {e}"

    matches.sort(key=str.lower)
    total = len(matches)
    if total == 0:
        return f"No files match pattern: {pattern}"
    if offset >= total:
        return f"Offset {offset} is beyond the {total} file(s) found; use a smaller offset."

    start = offset
    end = min(start + limit, total)
    lines = matches[start:end]
    header = f"Found {total} file(s) for '{pattern}' (showing {start + 1}-{end}; ignored .git, __pycache__)"
    body = "\n".join(lines)
    if end < total:
        body += f"\n... [more: {total - end} file(s) remaining; call glob_search with offset={end}]"
    return f"{header}\n{body}"


@tool(
    "Find files matching a glob pattern; returns sorted, paginated results",
    supports_parallel=True,
    ephemeral=2,
)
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

    return await asyncio.to_thread(
        _glob_search_sync, pattern, search_dir, ctx.root_dir, limit, offset
    )


def _literal_pattern(pattern: str, case_sensitive: bool) -> str | None:
    """Return pattern as a plain substring when it has no regex meaning."""
    if not case_sensitive or not pattern:
        return None
    if "\n" in pattern or "\r" in pattern:
        return None
    if re.escape(pattern) == pattern:
        return pattern
    return None


_EXOTIC_LINE_CHARS = "\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"


def _has_exotic_linebreak(content: str) -> bool:
    """True when splitlines() breaks lines somewhere other than LF/CRLF."""
    if "\r" in content and "\r" in content.replace("\r\n", ""):
        return True
    return any(ch in content for ch in _EXOTIC_LINE_CHARS)


def _scan_content(
    content: str,
    literal: str | None,
    regex: re.Pattern[str],
    prefilter: re.Pattern[str] | None,
) -> dict[int, tuple[int, int]]:
    """Return 1-based match lines mapped to the matched (start, end) column span."""
    if literal is not None:
        # Cheap rejection before allocating the line list; matched files use
        # splitlines() so CR/exotic line separators behave like per-line regex.
        if literal not in content:
            return {}
        width = len(literal)
        hits: dict[int, tuple[int, int]] = {}
        for i, line in enumerate(content.splitlines(), 1):
            pos = line.find(literal)
            if pos != -1:
                hits[i] = (pos, pos + width)
        return hits

    if (
        prefilter is not None
        and not _has_exotic_linebreak(content)
        and prefilter.search(content) is None
    ):
        return {}
    lines = content.splitlines()
    search = regex.search
    hits = {}
    for i, line in enumerate(lines, 1):
        match = search(line)
        if match is not None:
            hits[i] = match.span()
    return hits


def _grep_file(
    full_path: str,
    rel_path: str,
    regex: re.Pattern[str],
    literal: str | None,
    prefilter: re.Pattern[str] | None,
    context_lines: int,
) -> tuple[list[tuple[int, bool, int, int, str]] | None, str | None]:
    """Scan one file and return lightweight line records plus an optional skip warning.

    Formatting snippets and windows is deferred until the requested page is known;
    matches outside the page still count toward the total without building strings.
    """
    content, _encoding, error, _confidence = read_text_safe(full_path)
    if content is None:
        return None, f"{rel_path}: {error}"

    hits = _scan_content(content, literal, regex, prefilter)
    if not hits:
        return [], None

    lines = content.splitlines()
    if context_lines:
        window = set(hits)
        line_count = len(lines)
        for hit in hits:
            window.update(range(max(1, hit - context_lines), min(line_count, hit + context_lines) + 1))
        line_numbers = sorted(window)
    else:
        line_numbers = sorted(hits)

    entries = []
    for lineno in line_numbers:
        text = lines[lineno - 1]
        span = hits.get(lineno)
        if span is None:
            entries.append((lineno, False, 0, 0, text))
        else:
            entries.append((lineno, True, span[0], span[1], text))
    return entries, None


def _bounded_pool_map(pool: ThreadPoolExecutor, fn, items, max_in_flight: int):
    """Map fn over items with a bounded number of in-flight futures.

    Yields results in input order while keeping at most ``max_in_flight``
    submitted-but-unconsumed tasks, so huge repositories do not queue one
    future per file up front.
    """
    iterator = iter(items)
    pending: deque = deque()

    def submit_next() -> bool:
        try:
            item = next(iterator)
        except StopIteration:
            return False
        pending.append(pool.submit(fn, item))
        return True

    for _ in range(max(1, max_in_flight)):
        if not submit_next():
            break
    while pending:
        future = pending.popleft()
        result = future.result()
        submit_next()
        yield result


def _grep_sync(
    pattern: str,
    search_path: Path,
    root_dir: Path,
    limit: int,
    offset: int,
    case_sensitive: bool,
    context_lines: int,
) -> str:
    try:
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"Invalid regex: {e}"

    literal = _literal_pattern(pattern, case_sensitive)
    # Cheap whole-file prefilter: if this cannot match, no line can match.
    # Anchors whose per-line semantics differ from whole-file semantics disable it.
    prefilter = None
    if not any(token in pattern for token in ("$", "\\A", "\\Z")):
        try:
            prefilter = re.compile(pattern, flags | re.MULTILINE)
        except re.error:
            prefilter = None

    if search_path.is_file():
        try:
            display = str(search_path.relative_to(root_dir))
        except ValueError:
            display = str(search_path)
        files = [(str(search_path), display)]
    else:
        prefix = _base_display_prefix(search_path, root_dir)
        convert_sep = os.sep != "/"
        file_pairs: list[tuple[str, str]] = []
        for full, rel in _walk_files(search_path):
            if prefix is None:
                display = full
            else:
                display = prefix + (rel.replace("/", os.sep) if convert_sep else rel)
            file_pairs.append((full, display))
        file_pairs.sort(key=lambda pair: pair[0].lower())
        files = file_pairs

    results: list[str] = []
    skipped: list[str] = []
    total = 0
    page_end = offset + limit

    def process(item: tuple[str, str]):
        full_path, rel_path = item
        entries, skipped_entry = _grep_file(
            full_path, rel_path, regex, literal, prefilter, context_lines
        )
        return rel_path, entries, skipped_entry

    if len(files) >= _GREP_PARALLEL_THRESHOLD:
        outcomes = _bounded_pool_map(
            _GREP_POOL, process, files, _GREP_MAX_WORKERS * 4
        )
    else:
        outcomes = (process(item) for item in files)

    for rel_path, entries, skipped_entry in outcomes:
        if skipped_entry:
            skipped.append(skipped_entry)
        if not entries:
            continue
        file_total = len(entries)
        # Materialize formatted lines only for the requested [offset, offset+limit)
        # window; every match still contributes to the reported total.
        start = max(0, offset - total)
        end = min(file_total, page_end - total)
        if start < end:
            for lineno, is_match, match_start, match_end, text in entries[start:end]:
                if is_match:
                    results.append(
                        f"{rel_path}:{lineno}: {_match_snippet(text, match_start, match_end)}"
                    )
                else:
                    results.append(f"{rel_path}-{lineno}- {truncate(text, 200)}")
        total += file_total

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
    body = "\n".join(results)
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


@tool(
    "Search file contents with regex; reports skipped files and match windows",
    supports_parallel=True,
    ephemeral=2,
)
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

    return await asyncio.to_thread(
        _grep_sync,
        pattern,
        search_path,
        ctx.root_dir,
        limit,
        offset,
        case_sensitive,
        context_lines,
    )
