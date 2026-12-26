"""Shared helpers for consistent tool results and safe file edits."""

import codecs
import difflib
import re
from pathlib import Path

try:
    from charset_normalizer import from_bytes as _charset_from_bytes
except ImportError:
    _charset_from_bytes = None

MAX_OUTPUT_CHARS = 12000
MAX_DIFF_CHARS = 2000
MAX_CONTROL_RATIO = 0.05
HIGH_CONFIDENCE = 0.8
MAX_STATISTICAL_CHAOS = 0.5
FALLBACK_ENCODINGS = ("gb18030", "big5", "cp1252")
BINARY_FILE_ERROR = (
    "File appears to be binary or uses an unsupported encoding; use bash to inspect it."
)
_SNIFF_BYTES = 65536
_CHARSET_PROBE_BYTES = 100_000
# Bytes that are control characters in decoded text (except common whitespace).
_CONTROL_BYTES = bytes(
    b for b in range(256) if (b < 32 and b not in b"\t\n\r\f\v") or b == 127
)
_UTF16_32_BOMS = (
    codecs.BOM_UTF16_LE,
    codecs.BOM_UTF16_BE,
    codecs.BOM_UTF32_LE,
    codecs.BOM_UTF32_BE,
)


def truncate(
    text: str,
    limit: int = MAX_OUTPUT_CHARS,
    hint: str = "narrow your search or use offset/limit",
) -> str:
    """Truncate text and explicitly report how much was omitted."""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated: {omitted} chars omitted; {hint}]"


def truncate_middle(
    text: str,
    limit: int = MAX_OUTPUT_CHARS,
    hint: str = "narrow your command or reduce its scope",
) -> str:
    """Keep both the beginning and the end of long output (errors often appear last)."""
    if len(text) <= limit:
        return text
    head = max(1, limit // 2)
    tail = max(1, limit - head)
    omitted = len(text) - head - tail
    return (
        f"{text[:head]}\n"
        f"... [truncated: {omitted} chars omitted in the middle; {hint}]\n"
        f"{text[-tail:]}"
    )


def _looks_binary(text: str) -> bool:
    """Reject decodings that produce a high ratio of control characters."""
    if not text:
        return False
    control = sum(
        1
        for ch in text
        if (ord(ch) < 32 and ch not in "\t\n\r\f\v") or ord(ch) == 127
    )
    return control / len(text) > MAX_CONTROL_RATIO


def _looks_binary_bytes(sample: bytes) -> bool:
    """Fast byte-level binary sniff used before attempting expensive decoders."""
    if not sample:
        return False
    kept = sample.translate(None, _CONTROL_BYTES)
    return (len(sample) - len(kept)) / len(sample) > MAX_CONTROL_RATIO


def decode_bytes_smart(
    raw: bytes,
) -> tuple[str | None, str | None, str | None, float | None]:
    """Decode bytes to text, returning (text, encoding, error, confidence).

    Confidence is 1.0 for exact UTF-8, explicit BOM, or deterministic fallback
    candidates, and the statistical confidence for charset-normalizer guesses.
    """
    if not raw:
        return "", "utf-8", None, 1.0

    try:
        return raw.decode("utf-8"), "utf-8", None, 1.0
    except UnicodeDecodeError:
        pass

    for bom, encoding in (
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
    ):
        if raw.startswith(bom):
            try:
                text = raw.decode(encoding)
                if not _looks_binary(text):
                    return text, encoding, None, 1.0
            except UnicodeDecodeError:
                pass
            break

    if raw.count(0) / len(raw) > 0.1:
        for encoding in ("utf-32-le", "utf-32-be", "utf-16-le", "utf-16-be"):
            try:
                text = raw.decode(encoding)
            except UnicodeDecodeError:
                continue
            if not _looks_binary(text):
                return text, encoding, None, 0.6

    # Fast reject binary data before invoking the statistical detector.
    sample = raw[:_SNIFF_BYTES]
    if sample.count(0) / len(sample) <= 0.1 and _looks_binary_bytes(sample):
        return None, None, BINARY_FILE_ERROR, None

    if _charset_from_bytes is not None:
        probe = raw if len(raw) <= _CHARSET_PROBE_BYTES else raw[:_CHARSET_PROBE_BYTES]
        best = _charset_from_bytes(probe).best()
        chaos = float(best.chaos) if best is not None else 1.0
        coherence = float(best.coherence) if best is not None else 0.0
        if best is not None and best.encoding and chaos <= MAX_STATISTICAL_CHAOS and coherence > 0:
            encoding = best.encoding
            try:
                text = raw.decode(encoding)
            except (LookupError, UnicodeDecodeError):
                text = None
            if text is not None and not _looks_binary(text):
                return text, encoding, None, 1.0 - chaos

    for encoding in FALLBACK_ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if _looks_binary(text):
            continue
        confidence = 0.6 if encoding == "cp1252" else 1.0
        return text, encoding, None, confidence

    return (
        None,
        None,
        BINARY_FILE_ERROR,
        None,
    )


def _sample_obviously_binary(sample: bytes) -> bool:
    """Sniff the first bytes so huge binaries are never read or decoded fully."""
    if not sample:
        return False
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        pass
    if sample.startswith(_UTF16_32_BOMS):
        return False
    if sample.count(0) / len(sample) > 0.1:
        return False
    return _looks_binary_bytes(sample)


def read_text_safe(
    path: Path | str,
) -> tuple[str | None, str | None, str | None, float | None]:
    """Read a text file with encoding detection; return (content, encoding, error, confidence)."""
    try:
        with open(path, "rb") as fh:
            sample = fh.read(_SNIFF_BYTES)
            if _sample_obviously_binary(sample):
                return None, None, BINARY_FILE_ERROR, None
            # Avoid a second read syscall for files that fit in the first read.
            raw = sample if len(sample) < _SNIFF_BYTES else sample + fh.read()
    except OSError as exc:
        return None, None, f"Error reading file: {exc}", None
    return decode_bytes_smart(raw)


def _occurrence_line_numbers(
    text: str, old: str, *, limit: int | None = None
) -> list[int]:
    """Return 1-based start lines of non-overlapping occurrences of old."""
    numbers: list[int] = []
    search_from = 0
    counted_to = 0
    line = 1
    while limit is None or len(numbers) < limit:
        index = text.find(old, search_from)
        if index == -1:
            break
        line += text.count("\n", counted_to, index)
        numbers.append(line)
        # Keep counting from this match start so newlines inside `old` count too.
        counted_to = index
        search_from = index + len(old)
    return numbers


def _dominant_newline(text: str) -> str:
    if "\r" not in text:
        return "\n"
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf > 0 and crlf >= lf and crlf >= cr:
        return "\r\n"
    if cr > 0 and cr > lf:
        return "\r"
    return "\n"


def _normalize_newlines(text: str, newline: str) -> str:
    if newline == "\n" and "\r" not in text:
        return text
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", newline)


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(,\d+)? \+(\d+)(,\d+)? @@(.*)$")


def _shift_hunk_header(line: str, offset: int) -> str:
    if offset == 0:
        return line
    match = _HUNK_HEADER_RE.match(line)
    if match is None:
        return line
    old_start = int(match.group(1)) + offset
    new_start = int(match.group(3)) + offset
    return (
        f"@@ -{old_start}{match.group(2) or ''} "
        f"+{new_start}{match.group(4) or ''} @@{match.group(5)}"
    )


def compact_diff(before: str, after: str, path: Path) -> str:
    """Return a short unified diff summary of the change.

    Only the changed region plus one context line per side is diffed, so editing
    near the end of a very large file stays fast instead of comparing every line.
    """
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    if before_lines == after_lines:
        return "(no line changes)"

    max_prefix = min(len(before_lines), len(after_lines))
    prefix = 0
    while prefix < max_prefix and before_lines[prefix] == after_lines[prefix]:
        prefix += 1

    max_suffix = max_prefix - prefix
    suffix = 0
    while (
        suffix < max_suffix
        and before_lines[-1 - suffix] == after_lines[-1 - suffix]
    ):
        suffix += 1

    start = max(0, prefix - 1)
    before_end = min(len(before_lines), len(before_lines) - suffix + 1)
    after_end = min(len(after_lines), len(after_lines) - suffix + 1)
    diff_lines = list(
        difflib.unified_diff(
            before_lines[start:before_end],
            after_lines[start:after_end],
            fromfile=f"a/{path.name}",
            tofile=f"b/{path.name}",
            lineterm="",
            n=1,
        )
    )
    if len(diff_lines) <= 2:
        return "(no line changes)"
    diff = "\n".join(
        _shift_hunk_header(line, start) if line.startswith("@@") else line
        for line in diff_lines[2:]
    )
    return truncate(diff, MAX_DIFF_CHARS)


def replace_text_in_file(
    path: Path,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
) -> str:
    """Replace a specific text span in an existing file, preserving encoding and line endings."""
    if not old_string:
        return "Error: old_string must not be empty; provide the exact text to replace."

    content, encoding, error, confidence = read_text_safe(path)
    if content is None:
        return error or "Error reading file."

    newline = _dominant_newline(content)
    needle = _normalize_newlines(old_string, newline)
    replacement = _normalize_newlines(new_string, newline)

    count = content.count(needle)
    if count == 0:
        return (
            f"String not found in {path.name}: {old_string[:80]!r}. "
            "Use grep to locate the exact text before editing."
        )
    line_numbers = _occurrence_line_numbers(content, needle, limit=20)
    if count > 1 and not replace_all:
        shown = ", ".join(str(n) for n in line_numbers)
        more = f" (+{count - 20} more)" if count > 20 else ""
        return (
            f"Ambiguous edit: {count} matches in {path.name} at lines {shown}{more}. "
            "Include surrounding context in old_string for a unique match, "
            "or pass replace_all=True to replace every occurrence."
        )

    if confidence is not None and confidence < HIGH_CONFIDENCE:
        return (
            f"Detected encoding '{encoding}' with low confidence ({confidence:.2f}); "
            "refusing to write back to avoid corrupting the file. "
            "Convert it to UTF-8 first (e.g. via bash/iconv), then retry."
        )

    updated = content.replace(needle, replacement) if replace_all else content.replace(
        needle, replacement, 1
    )
    try:
        path.write_bytes(updated.encode(encoding))
    except OSError as exc:
        return f"Error writing file: {exc}"

    lines = ", ".join(str(n) for n in line_numbers)
    more = f" (+{count - 20} more)" if count > 20 else ""
    encoding_note = f" [encoding: {encoding}]" if encoding != "utf-8" else ""
    return (
        f"Replaced {count} occurrence(s) in {path.name} at lines {lines}{more}{encoding_note}.\n"
        f"{compact_diff(content, updated, path)}"
    )
