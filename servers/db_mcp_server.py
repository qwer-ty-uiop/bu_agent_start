#!/usr/bin/env python3
"""Read-only relational database MCP server over Streamable HTTP.

Exposes three tools to an MCP client: ``list_tables``, ``describe_table`` and
``query`` (single read-only SELECT / WITH ... SELECT statement). SQLAlchemy is
used as the database abstraction layer, so the same server works with SQLite,
PostgreSQL, MySQL/MariaDB, SQL Server, Oracle and other SQLAlchemy dialects
once the matching driver is installed.

Quick start (SQLite needs no extra driver)::

    python -m pip install "sqlalchemy>=2.0"
    python servers/db_mcp_server.py --database-url sqlite:///./data/app.db

Other databases (install the driver first)::

    postgresql+psycopg://user:pass@host:5432/dbname
    mysql+pymysql://user:pass@host:3306/dbname
    mssql+pyodbc://user:pass@dsn
    oracle+oracledb://user:pass@host:1521/?service_name=ORCLPDB1

The server listens on http://127.0.0.1:8765/mcp by default. Point
``mcp_servers.json`` at it with::

    {"mcpServers": {"db": {"url": "http://127.0.0.1:8765/mcp"}}}

Safety notes:
- The ``query`` tool accepts only a single standard-SQL ``SELECT`` or
  ``WITH ... SELECT`` statement. The validator targets standard SQL only:
  database-specific syntax such as MySQL ``#`` comments, backslash-escaped
  quotes or ``/*! ... */`` executable comments is not recognised (and
  ``/*!`` comments are rejected). Write/DDL keywords, multiple statements,
  ``SELECT ... INTO`` and similar constructs are rejected before execution.
- Read-only enforcement lives in the database session: SQLite sets
  ``PRAGMA query_only=ON``; PostgreSQL/MySQL/MariaDB start transactions as
  read-only; other dialects have no session switch and should use a
  SELECT-only database account. Every request rolls back when done.
- Use a database account that only has SELECT privileges as a second layer
  of defence.
- Row count, field size, total result size and concurrent queries are
  bounded; rows are fetched one at a time so the size budget stops reading
  early. Query duration is bounded on SQLite, PostgreSQL, MySQL and MariaDB
  (about 10 seconds per request, metadata calls included); other dialects
  have no portable timeout switch.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import decimal
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.engine import Engine, make_url
    from sqlalchemy.exc import SQLAlchemyError
    from sqlalchemy.pool import StaticPool
except ImportError:
    print(
        "error: SQLAlchemy is required for the database MCP server.\n"
        'Install it with: python -m pip install "sqlalchemy>=2.0"',
        file=sys.stderr,
    )
    raise SystemExit(1) from None


SERVER_NAME = "bu-agent-db-mcp"
SERVER_VERSION = "0.1.0"
LATEST_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2025-06-18", "2025-11-25")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_PATH = "/mcp"
DEFAULT_LIMIT = 100
MAX_LIMIT = 500
MAX_BODY_BYTES = 2 * 1024 * 1024
ERROR_TEXT_LIMIT = 1500
MAX_FIELD_CHARS = 4096
MAX_RESULT_BYTES = 200 * 1024
MAX_CONCURRENT_QUERIES = 8
QUERY_TIMEOUT_SECONDS = 10.0

# Session-level read-only switches. Dialects not listed have no portable
# session switch; there the SQL validator and a SELECT-only account apply.
_READ_ONLY_SESSION_STATEMENTS: dict[str, tuple[str, ...]] = {
    "sqlite": ("PRAGMA query_only = ON",),
    "postgresql": ("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",),
    "mysql": ("SET SESSION TRANSACTION READ ONLY",),
    "mariadb": ("SET SESSION TRANSACTION READ ONLY",),
}
_QUERY_TIMEOUT_STATEMENTS: dict[str, str] = {
    "postgresql": f"SET LOCAL statement_timeout = {int(QUERY_TIMEOUT_SECONDS * 1000)}",
    "mysql": f"SET SESSION max_execution_time = {int(QUERY_TIMEOUT_SECONDS * 1000)}",
    "mariadb": f"SET SESSION max_statement_time = {QUERY_TIMEOUT_SECONDS:g}",
}

_FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "MERGE",
    "CREATE",
    "ALTER",
    "DROP",
    "TRUNCATE",
    "RENAME",
    "GRANT",
    "REVOKE",
    "CALL",
    "EXEC",
    "EXECUTE",
    "INTO",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "COPY",
    "LOCK",
    "UNLOCK",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "BEGIN",
    "TRANSACTION",
    "REINDEX",
    "ANALYZE",
)
_FORBIDDEN_PATTERNS = tuple(
    re.compile(rf"\b{keyword}\b") for keyword in _FORBIDDEN_KEYWORDS
)


class ToolError(Exception):
    """Validation or execution error returned to the model as a tool error."""


class DatabaseConfigError(Exception):
    """Database URL or connection setup error shown at startup."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]

    def to_mcp(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_tables",
        description=(
            "List the tables and views in the connected database. Call this "
            "first to learn the exact table and view names before writing SQL."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "schema": {
                    "type": "string",
                    "description": (
                        "Optional schema name (for example 'public'). Omit to "
                        "use the database's default schema."
                    ),
                }
            },
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="describe_table",
        description=(
            "Describe a table or view: columns and data types, nullability, "
            "defaults, primary key, foreign keys and indexes. Call this before "
            "writing a query so column names and types are accurate."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "table": {
                    "type": "string",
                    "description": "Exact table or view name from list_tables.",
                },
                "schema": {
                    "type": "string",
                    "description": "Optional schema name; omit for the default schema.",
                },
            },
            "required": ["table"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="query",
        description=(
            "Run a single read-only SQL query in standard SQL (SELECT or "
            "WITH ... SELECT); database-specific syntax is not supported. Use "
            ":name placeholders and pass values in 'params', for example: "
            "SELECT id, name FROM users WHERE id = :id with params {\"id\": 1}. "
            "Returns columns, rows, row_count, truncated and truncated_reason "
            "(row 'limit' default 100 / max 500, or result byte budget). "
            "The database session is forced read-only and write statements "
            "are rejected."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": (
                        "One SELECT or WITH ... SELECT statement. Avoid "
                        "database-specific syntax when portability matters."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Named bind parameters referenced as :name in 'sql'. "
                        "Values must be strings, numbers, booleans or null."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum number of rows to return.",
                },
            },
            "required": ["sql"],
            "additionalProperties": False,
        },
    ),
)
_TOOL_NAMES = frozenset(spec.name for spec in TOOL_SPECS)


# --------------------------------------------------------------------------- SQL guard


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out quoted values, quoted identifiers and comments.

    The returned string keeps statement punctuation (including semicolons)
    that appears outside literals/comments. This server targets standard SQL
    only: string literals escape a quote by doubling it (``''``), a backslash
    is an ordinary character, ``#`` is not a comment marker, and the
    database-specific ``/*! ... */`` executable comment is rejected. Quoted
    identifier styles that some dialects use (double quotes, brackets or
    backticks) are still skipped so their content is never read as SQL.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] not in "\r\n":
                i += 1
            out.append(" ")
            continue

        if ch == "/" and nxt == "*":
            if i + 2 < n and sql[i + 2] == "!":
                raise ToolError(
                    "MySQL-style executable comments (/*! ... */) are not standard SQL "
                    "and are not supported."
                )
            i += 2
            while i < n and not (sql[i] == "*" and i + 1 < n and sql[i + 1] == "/"):
                i += 1
            if i >= n:
                raise ToolError("Unterminated /* ... */ comment in SQL.")
            i += 2
            out.append(" ")
            continue

        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            closed = False
            while i < n:
                current = sql[i]
                if current == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ToolError(f"Unterminated quoted value in SQL ({quote}...).")
            out.append(" ")
            continue

        if ch == "[":
            i += 1
            closed = False
            while i < n:
                if sql[i] == "]":
                    if i + 1 < n and sql[i + 1] == "]":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ToolError("Unterminated [identifier] in SQL.")
            out.append(" ")
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def validate_read_only_sql(sql: str) -> str:
    """Validate one read-only SELECT statement and return it without a trailing ';'."""
    if not isinstance(sql, str) or not sql.strip():
        raise ToolError("'sql' must be a non-empty string.")
    if "\x00" in sql:
        raise ToolError("SQL must not contain NUL bytes.")

    stripped = _strip_literals_and_comments(sql).strip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    if not stripped:
        raise ToolError("SQL is empty after removing comments.")
    if ";" in stripped:
        raise ToolError("Only one SQL statement is allowed (found an extra ';').")

    match = re.match(r"^\(*\s*([A-Za-z]+)", stripped)
    if not match:
        raise ToolError("SQL must start with SELECT or WITH.")
    verb = match.group(1).upper()
    if verb not in {"SELECT", "WITH"}:
        raise ToolError(
            f"Only read-only SELECT or WITH ... SELECT queries are allowed (got '{verb}')."
        )

    upper = stripped.upper()
    for keyword, pattern in zip(_FORBIDDEN_KEYWORDS, _FORBIDDEN_PATTERNS):
        if pattern.search(upper):
            raise ToolError(
                f"Query contains forbidden keyword '{keyword}'; this server only allows "
                "read-only SELECT queries."
            )

    statement = sql.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()
    return statement


def _escape_colons(segment: str) -> str:
    """Escape every ':' as '\\:' for SQLAlchemy ``text()``.

    SQLAlchemy turns ``\\:`` back into ``:`` when compiling, so escaping every
    colon (even one already preceded by a backslash) preserves both the colon
    and any literal backslashes: ``'a\\:b'`` becomes ``'a\\\\:b'``, which
    compiles to ``'a\\:b'`` again.
    """
    return segment.replace(":", "\\:")


def _escape_bind_colons(sql: str) -> str:
    """Protect colons inside string literals, quoted identifiers and comments.

    SQLAlchemy's ``text()`` treats every ``:name`` as a bind parameter, even
    inside string literals such as ``SELECT ':foo'``. Escaping those colons to
    ``\\:`` keeps real ``:param`` placeholders in SQL code intact. The scanner
    follows the same standard-SQL rules as the validator: no ``#`` comments
    and no backslash escapes inside string literals.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "-" and nxt == "-":
            start = i
            i += 2
            while i < n and sql[i] not in "\r\n":
                i += 1
            out.append(_escape_colons(sql[start:i]))
            continue

        if ch == "/" and nxt == "*":
            start = i
            i += 2
            while i < n and not (sql[i] == "*" and i + 1 < n and sql[i + 1] == "/"):
                i += 1
            if i < n:
                i += 2
            out.append(_escape_colons(sql[start:i]))
            continue

        if ch in ("'", '"', "`"):
            quote = ch
            start = i
            i += 1
            while i < n:
                current = sql[i]
                if current == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(_escape_colons(sql[start:i]))
            continue

        if ch == "[":
            start = i
            i += 1
            while i < n:
                if sql[i] == "]":
                    if i + 1 < n and sql[i + 1] == "]":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(_escape_colons(sql[start:i]))
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _validate_params(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ToolError("'params' must be an object mapping parameter names to values.")
    params: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ToolError("Parameter names in 'params' must be non-empty strings.")
        if isinstance(item, float) and not math.isfinite(item):
            raise ToolError(f"Parameter '{key}' must be a finite number.")
        if item is not None and not isinstance(item, (str, int, float, bool)):
            raise ToolError(
                f"Parameter '{key}' must be a string, number, boolean or null."
            )
        params[key] = item
    return params


def _validate_limit(value: Any) -> int:
    if value is None:
        return DEFAULT_LIMIT
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError("'limit' must be an integer between 1 and 500.")
    if value < 1 or value > MAX_LIMIT:
        raise ToolError(f"'limit' must be between 1 and {MAX_LIMIT}.")
    return value


def _reject_extra_args(arguments: dict[str, Any], allowed: set[str]) -> None:
    extra = sorted(set(arguments) - allowed)
    if extra:
        raise ToolError(
            "Unexpected argument(s): "
            + ", ".join(extra)
            + ". Allowed: "
            + ", ".join(sorted(allowed))
            + "."
        )


def _optional_name(arguments: dict[str, Any], key: str) -> str | None:
    value = arguments.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"'{key}' must be a non-empty string when provided.")
    return value.strip()


# --------------------------------------------------------------------------- values / errors


def _clip_text(text_value: str) -> str:
    if len(text_value) <= MAX_FIELD_CHARS:
        return text_value
    omitted = len(text_value) - MAX_FIELD_CHARS
    return text_value[:MAX_FIELD_CHARS] + f"... [truncated {omitted} chars]"


def _json_value(value: Any) -> Any:
    """Convert a database value into a JSON-serializable, size-capped value."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _clip_text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        max_raw_bytes = (MAX_FIELD_CHARS * 3) // 4
        if len(raw) > max_raw_bytes:
            encoded = base64.b64encode(raw[:max_raw_bytes]).decode("ascii")
            omitted = len(raw) - max_raw_bytes
            return f"base64:{encoded}... [truncated {omitted} bytes]"
        return "base64:" + base64.b64encode(raw).decode("ascii")
    if isinstance(value, uuid.UUID):
        return str(value)
    return _clip_text(str(value))


def _redact(text_value: str, database_url: str, limit: int = ERROR_TEXT_LIMIT) -> str:
    """Hide the database password in driver error messages and cap their length."""
    try:
        password = make_url(database_url).password
    except Exception:
        password = None
    if password:
        text_value = text_value.replace(str(password), "***")
    text_value = text_value.strip()
    if len(text_value) > limit:
        text_value = text_value[:limit] + "..."
    return text_value


# --------------------------------------------------------------------------- database tools


class DatabaseTools:
    """Implementation of the three database tools."""

    def __init__(self, engine: Engine, database_url: str):
        self._engine = engine
        self._database_url = database_url
        self._query_slots = threading.BoundedSemaphore(MAX_CONCURRENT_QUERIES)

    def error_text(self, exc: BaseException) -> str:
        return _redact(str(exc), self._database_url)

    @staticmethod
    def read_only_supported(dialect_name: str) -> bool:
        return dialect_name in _READ_ONLY_SESSION_STATEMENTS

    @staticmethod
    def query_timeout_supported(dialect_name: str) -> bool:
        return dialect_name == "sqlite" or dialect_name in _QUERY_TIMEOUT_STATEMENTS

    @staticmethod
    def _apply_read_only(conn) -> None:
        """Switch the session to read-only and commit the setup transaction.

        Committing keeps session-level settings (PostgreSQL rolls back SET on
        rollback) and makes the next transaction start read-only.
        """
        statements = _READ_ONLY_SESSION_STATEMENTS.get(conn.dialect.name)
        if not statements:
            return
        for statement in statements:
            conn.exec_driver_sql(statement)
        conn.commit()

    @contextmanager
    def _connect(self):
        with self._engine.connect() as conn:
            self._apply_read_only(conn)
            # Every tool (including metadata inspection) runs under the
            # timeout guard.
            with self._query_timeout(conn):
                try:
                    yield conn
                finally:
                    try:
                        conn.rollback()
                    except Exception:
                        pass

    @contextmanager
    def _query_timeout(self, conn):
        dialect = conn.dialect.name
        if dialect == "sqlite":
            raw = getattr(conn.connection, "dbapi_connection", None)
            setter = getattr(raw, "set_progress_handler", None)
            if setter is None:
                yield
                return
            deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
            setter(lambda: 1 if time.monotonic() > deadline else 0, 10000)
            try:
                yield
            finally:
                try:
                    setter(None, 0)
                except Exception:
                    pass
            return
        statement = _QUERY_TIMEOUT_STATEMENTS.get(dialect)
        if statement:
            conn.exec_driver_sql(statement)
        yield

    def list_tables(self, arguments: dict[str, Any]) -> str:
        _reject_extra_args(arguments, {"schema"})
        schema = _optional_name(arguments, "schema")
        try:
            with self._connect() as conn:
                inspector = inspect(conn)
                tables = sorted(inspector.get_table_names(schema=schema))
                try:
                    views = sorted(inspector.get_view_names(schema=schema))
                except NotImplementedError:
                    views = []
        except SQLAlchemyError as exc:
            raise ToolError(f"Listing tables failed: {self.error_text(exc)}") from None
        return json.dumps(
            {"schema": schema, "tables": tables, "views": views},
            ensure_ascii=False,
        )

    def describe_table(self, arguments: dict[str, Any]) -> str:
        _reject_extra_args(arguments, {"table", "schema"})
        table = arguments.get("table")
        if not isinstance(table, str) or not table.strip():
            raise ToolError("'table' is required and must be a non-empty string.")
        table = table.strip()
        schema = _optional_name(arguments, "schema")

        try:
            with self._connect() as conn:
                inspector = inspect(conn)
                table_names = set(inspector.get_table_names(schema=schema))
                try:
                    view_names = set(inspector.get_view_names(schema=schema))
                except NotImplementedError:
                    view_names = set()
                if table not in table_names and table not in view_names:
                    raise ToolError(
                        f"Table or view '{table}' was not found. "
                        "Use list_tables to see available names."
                    )
                raw_columns = inspector.get_columns(table, schema=schema)
                primary_key: list[str] = []
                try:
                    pk_info = inspector.get_pk_constraint(table, schema=schema) or {}
                    primary_key = [
                        str(col) for col in (pk_info.get("constrained_columns") or [])
                    ]
                except (NotImplementedError, SQLAlchemyError):
                    primary_key = []

                foreign_keys: list[dict[str, Any]] = []
                try:
                    for fk in inspector.get_foreign_keys(table, schema=schema):
                        foreign_keys.append(
                            {
                                "name": fk.get("name"),
                                "columns": list(fk.get("constrained_columns") or []),
                                "referred_schema": fk.get("referred_schema"),
                                "referred_table": fk.get("referred_table"),
                                "referred_columns": list(fk.get("referred_columns") or []),
                            }
                        )
                except (NotImplementedError, SQLAlchemyError):
                    foreign_keys = []

                indexes: list[dict[str, Any]] = []
                try:
                    for idx in inspector.get_indexes(table, schema=schema):
                        indexes.append(
                            {
                                "name": idx.get("name"),
                                "columns": list(idx.get("column_names") or []),
                                "unique": bool(idx.get("unique")),
                            }
                        )
                except (NotImplementedError, SQLAlchemyError):
                    indexes = []
        except SQLAlchemyError as exc:
            raise ToolError(f"Describing table failed: {self.error_text(exc)}") from None

        primary_key_set = set(primary_key)
        columns = [
            {
                "name": str(col["name"]),
                "type": str(col["type"]),
                "nullable": bool(col.get("nullable", True)),
                "default": None if col.get("default") is None else str(col["default"]),
                "primary_key": str(col["name"]) in primary_key_set,
            }
            for col in raw_columns
        ]
        return json.dumps(
            {
                "table": table,
                "schema": schema,
                "columns": columns,
                "primary_key": primary_key,
                "foreign_keys": foreign_keys,
                "indexes": indexes,
            },
            ensure_ascii=False,
        )

    def query(self, arguments: dict[str, Any]) -> str:
        _reject_extra_args(arguments, {"sql", "params", "limit"})
        sql = arguments.get("sql")
        if not isinstance(sql, str):
            raise ToolError("'sql' is required and must be a string.")
        statement = validate_read_only_sql(sql)
        params = _validate_params(arguments.get("params"))
        limit = _validate_limit(arguments.get("limit"))
        escaped = _escape_bind_colons(statement)

        if not self._query_slots.acquire(timeout=2.0):
            raise ToolError("Database server is busy with other queries; try again later.")
        try:
            try:
                with self._connect() as conn:
                    result = conn.execute(text(escaped), params)
                    try:
                        if not result.returns_rows:
                            raise ToolError(
                                "The statement did not return rows; only SELECT queries are supported."
                            )
                        columns = list(result.keys())
                        rows: list[list[Any]] = []
                        truncated_by_limit = False
                        truncated_by_size = False
                        budget = MAX_RESULT_BYTES

                        # Fetch row by row so an oversized result stops reading
                        # as soon as the byte budget is exhausted instead of
                        # materialising up to limit + 1 raw rows first.
                        while len(rows) < limit:
                            batch = result.fetchmany(1)
                            if not batch:
                                break
                            row = [_json_value(value) for value in batch[0]]
                            row_bytes = len(
                                json.dumps(row, ensure_ascii=False).encode("utf-8")
                            )
                            if row_bytes > budget:
                                truncated_by_size = True
                                break
                            rows.append(row)
                            budget -= row_bytes
                        if not truncated_by_size and len(rows) == limit:
                            if result.fetchmany(1):
                                truncated_by_limit = True
                    finally:
                        close = getattr(result, "close", None)
                        if close is not None:
                            close()
            except SQLAlchemyError as exc:
                raise ToolError(f"Query failed: {self.error_text(exc)}") from None
        finally:
            self._query_slots.release()

        if truncated_by_size:
            truncated_reason = "size"
        elif truncated_by_limit:
            truncated_reason = "limit"
        else:
            truncated_reason = None
        return json.dumps(
            {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated_reason is not None,
                "truncated_reason": truncated_reason,
            },
            ensure_ascii=False,
        )


def call_database_tool(
    db: DatabaseTools, name: str, arguments: dict[str, Any]
) -> tuple[str, bool]:
    """Run a tool and return (text content, is_error)."""
    handlers = {
        "list_tables": db.list_tables,
        "describe_table": db.describe_table,
        "query": db.query,
    }
    handler = handlers.get(name)
    if handler is None:
        return f"Error: unknown tool '{name}'.", True
    try:
        return handler(arguments), False
    except ToolError as exc:
        return f"Error: {exc}", True
    except SQLAlchemyError as exc:
        return f"Error: database error: {db.error_text(exc)}", True
    except Exception as exc:  # noqa: BLE001 - report unexpected tool failures to the model
        return f"Error: {type(exc).__name__}: {db.error_text(exc)}", True


# --------------------------------------------------------------------------- HTTP / MCP


class RpcError(Exception):
    """JSON-RPC error returned as an error object."""

    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class McpHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        *,
        db: DatabaseTools,
        mcp_path: str = DEFAULT_PATH,
        verbose: bool = False,
    ):
        self.db = db
        self.mcp_path = mcp_path
        self.verbose = verbose
        self.sessions: set[str] = set()
        self.sessions_lock = threading.Lock()
        super().__init__(address, McpRequestHandler)


class McpRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: McpHttpServer
    server_version = f"{SERVER_NAME}/{SERVER_VERSION}"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if self.server.verbose:
            super().log_message(format, *args)

    # -- response helpers -------------------------------------------------

    def _send(
        self,
        status: int,
        body: bytes = b"",
        *,
        content_type: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(
            status,
            body,
            content_type="application/json; charset=utf-8",
            headers=headers,
        )

    def _send_rpc_error(
        self, http_status: int, rpc_id: Any, code: int, message: str
    ) -> None:
        self._send_json(
            http_status,
            {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}},
        )

    def _route_path(self) -> str:
        return urlsplit(self.path).path

    def _check_path(self) -> bool:
        if self._route_path() == self.server.mcp_path:
            return True
        # A POST body for the wrong path is still unread; do not reuse the socket.
        self.close_connection = True
        self._send(404, b"Not found", content_type="text/plain; charset=utf-8")
        return False

    def _require_session(self) -> str | None:
        session_id = self.headers.get("Mcp-Session-Id")
        session_id = session_id.strip() if session_id else ""
        if not session_id:
            self._send_rpc_error(
                400, None, -32600, "Missing Mcp-Session-Id header; call initialize first."
            )
            return None
        with self.server.sessions_lock:
            exists = session_id in self.server.sessions
        if not exists:
            self._send_rpc_error(
                404,
                None,
                -32000,
                "Unknown or expired MCP session; call initialize again.",
            )
            return None
        return session_id

    # -- HTTP verbs -------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_path():
            return
        self._send(
            405,
            b"Method Not Allowed",
            content_type="text/plain; charset=utf-8",
            headers={"Allow": "POST, DELETE"},
        )

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._check_path():
            return
        session_id = self.headers.get("Mcp-Session-Id")
        session_id = session_id.strip() if session_id else ""
        if not session_id:
            self._send(
                400,
                b"Missing Mcp-Session-Id header",
                content_type="text/plain; charset=utf-8",
            )
            return
        with self.server.sessions_lock:
            existed = session_id in self.server.sessions
            self.server.sessions.discard(session_id)
        if not existed:
            self._send(404, b"Unknown MCP session", content_type="text/plain; charset=utf-8")
            return
        self._send(204)

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_path():
            return

        if self.headers.get("Transfer-Encoding"):
            # The body is not framed by Content-Length, so it cannot be drained
            # safely; close the connection after replying.
            self.close_connection = True
            self._send_rpc_error(
                400, None, -32600, "Transfer-Encoding is not supported; send Content-Length."
            )
            return
        length_header = self.headers.get("Content-Length")
        try:
            length = int(length_header) if length_header is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            # The request body length is unknown, so unread bytes could be
            # misread as the next request on a keep-alive connection.
            self.close_connection = True
            self._send_rpc_error(400, None, -32600, "Missing or invalid Content-Length header.")
            return
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_rpc_error(413, None, -32600, "Request body is too large.")
            return
        raw_body = self.rfile.read(length)
        if len(raw_body) < length:
            self.close_connection = True
            self._send_rpc_error(400, None, -32700, "Incomplete request body.")
            return
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_rpc_error(400, None, -32700, f"Parse error: {exc}")
            return
        if isinstance(payload, list):
            self._send_rpc_error(400, None, -32600, "Batch requests are not supported.")
            return
        if (
            not isinstance(payload, dict)
            or payload.get("jsonrpc") != "2.0"
            or not isinstance(payload.get("method"), str)
        ):
            self._send_rpc_error(400, None, -32600, "Invalid JSON-RPC 2.0 request.")
            return

        method: str = payload["method"]
        rpc_id = payload.get("id")
        if "id" not in payload:
            # Notifications (notifications/initialized, notifications/cancelled, ...)
            self._send(202)
            return

        if method == "initialize":
            self._handle_initialize(rpc_id, payload.get("params"))
            return

        protocol_header = self.headers.get("MCP-Protocol-Version")
        if protocol_header and protocol_header not in SUPPORTED_PROTOCOL_VERSIONS:
            self._send_rpc_error(
                400,
                rpc_id,
                -32600,
                f"Unsupported MCP-Protocol-Version: {protocol_header}",
            )
            return

        if self._require_session() is None:
            return

        try:
            result = self._dispatch(method, payload.get("params"))
        except RpcError as exc:
            self._send_rpc_error(200, rpc_id, exc.code, exc.message)
            return
        except Exception as exc:  # noqa: BLE001 - never leak a traceback to the client
            self._send_rpc_error(
                200, rpc_id, -32603, f"Internal error: {type(exc).__name__}: {exc}"
            )
            return
        self._send_json(200, {"jsonrpc": "2.0", "id": rpc_id, "result": result})

    # -- MCP methods ------------------------------------------------------

    def _handle_initialize(self, rpc_id: Any, params: Any) -> None:
        if params is not None and not isinstance(params, dict):
            self._send_rpc_error(400, rpc_id, -32602, "'params' must be an object.")
            return
        requested = (params or {}).get("protocolVersion")
        if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
            protocol_version = requested
        else:
            protocol_version = LATEST_PROTOCOL_VERSION

        existing = self.headers.get("Mcp-Session-Id")
        existing = existing.strip() if existing else ""
        with self.server.sessions_lock:
            if existing and existing in self.server.sessions:
                session_id = existing
            else:
                session_id = secrets.token_urlsafe(24)
                self.server.sessions.add(session_id)

        result = {
            "protocolVersion": protocol_version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                "Read-only SQL database server. Call list_tables and describe_table "
                "first to learn the schema, then call query with one standard SQL "
                "SELECT or WITH ... SELECT statement. Use :name placeholders and "
                "pass values in params. Write and DDL statements are rejected."
            ),
        }
        self._send_json(
            200,
            {"jsonrpc": "2.0", "id": rpc_id, "result": result},
            headers={"Mcp-Session-Id": session_id},
        )

    def _dispatch(self, method: str, params: Any) -> Any:
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [spec.to_mcp() for spec in TOOL_SPECS]}
        if method == "tools/call":
            if not isinstance(params, dict):
                raise RpcError(-32602, "tools/call 'params' must be an object.")
            name = params.get("name")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(name, str) or not name:
                raise RpcError(-32602, "tools/call requires a tool 'name'.")
            if name not in _TOOL_NAMES:
                known = ", ".join(sorted(_TOOL_NAMES))
                raise RpcError(-32602, f"Unknown tool '{name}'. Available tools: {known}.")
            if not isinstance(arguments, dict):
                raise RpcError(-32602, "tools/call 'arguments' must be an object.")
            text_value, is_error = call_database_tool(self.server.db, name, arguments)
            return {
                "content": [{"type": "text", "text": text_value}],
                "isError": is_error,
            }
        raise RpcError(-32601, f"Method not found: {method}")


# --------------------------------------------------------------------------- startup


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine, checking SQLite paths and handling pools."""
    try:
        url = make_url(database_url)
    except Exception as exc:
        raise DatabaseConfigError(f"Invalid database URL: {exc}") from None

    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.get_backend_name() == "sqlite":
        kwargs["connect_args"] = {"check_same_thread": False}
        db_path = url.database
        if db_path in (None, "", ":memory:"):
            kwargs["poolclass"] = StaticPool
        else:
            path = Path(db_path)
            if not path.exists():
                raise DatabaseConfigError(f"SQLite database file not found: {path}")
    try:
        return create_engine(url, **kwargs)
    except Exception as exc:
        raise DatabaseConfigError(str(exc)) from None


def display_url(database_url: str) -> str:
    try:
        return make_url(database_url).render_as_string(hide_password=True)
    except Exception:
        return "<invalid database URL>"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only SQL database MCP server (Streamable HTTP). "
            "Requires SQLAlchemy: python -m pip install \"sqlalchemy>=2.0\""
        )
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL", ""),
        help=(
            "SQLAlchemy database URL (default: DATABASE_URL environment variable), "
            "e.g. sqlite:///./data.db or postgresql+psycopg://user:pass@host/db"
        ),
    )
    parser.add_argument(
        "--host",
        default=os.getenv("MCP_HOST", DEFAULT_HOST),
        help=f"Bind address (default: {DEFAULT_HOST}, or MCP_HOST env var)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MCP_PORT", str(DEFAULT_PORT))),
        help=f"Listen port (default: {DEFAULT_PORT}, or MCP_PORT env var)",
    )
    parser.add_argument(
        "--path",
        default=os.getenv("MCP_PATH", DEFAULT_PATH),
        help=f"Endpoint path (default: {DEFAULT_PATH})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log every HTTP request to stderr",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    database_url = args.database_url.strip()
    if not database_url:
        print(
            "error: no database URL configured.\n"
            "Pass --database-url or set DATABASE_URL, for example:\n"
            "  python servers/db_mcp_server.py --database-url sqlite:///./data.db\n"
            "  $env:DATABASE_URL=\"postgresql+psycopg://user:pass@localhost/dbname\"",
            file=sys.stderr,
        )
        return 2

    mcp_path = args.path if args.path.startswith("/") else "/" + args.path
    if not (1 <= args.port <= 65535):
        print("error: --port must be between 1 and 65535", file=sys.stderr)
        return 2

    try:
        engine = create_db_engine(database_url)
    except DatabaseConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        with engine.connect() as conn:
            DatabaseTools._apply_read_only(conn)
            read_only_enforced = DatabaseTools.read_only_supported(conn.dialect.name)
            timeout_enforced = DatabaseTools.query_timeout_supported(conn.dialect.name)
            dialect_name = conn.dialect.name
    except Exception as exc:
        message = _redact(str(exc), database_url)
        print(
            f"error: cannot connect to database {display_url(database_url)}: {message}",
            file=sys.stderr,
        )
        engine.dispose()
        return 1

    db = DatabaseTools(engine, database_url)
    try:
        httpd = McpHttpServer(
            (args.host, args.port),
            db=db,
            mcp_path=mcp_path,
            verbose=args.verbose,
        )
    except OSError as exc:
        print(f"error: cannot listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        engine.dispose()
        return 1

    print(f"{SERVER_NAME} {SERVER_VERSION} listening on http://{args.host}:{args.port}{mcp_path}")
    print(f"Database: {display_url(database_url)}")
    print("Tools: list_tables, describe_table, query (read-only)")
    if read_only_enforced:
        print(f"Read-only: enforced by database session ({dialect_name})")
    else:
        print(
            f"warning: database dialect '{dialect_name}' has no session-level read-only "
            "switch; use an account with SELECT privileges only.",
            file=sys.stderr,
        )
    if timeout_enforced:
        print(f"Query timeout: {QUERY_TIMEOUT_SECONDS:g}s ({dialect_name})")
    else:
        print(
            f"warning: database dialect '{dialect_name}' has no query timeout switch; "
            "long-running queries are not interrupted.",
            file=sys.stderr,
        )
    sys.stdout.flush()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", file=sys.stderr)
    finally:
        httpd.server_close()
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
