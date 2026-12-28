"""Tests for the read-only SQL validator of the database MCP server."""

import pytest

pytest.importorskip("sqlalchemy")

from servers.db_mcp_server import ToolError, validate_read_only_sql  # noqa: E402


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "SELECT id, name FROM users WHERE name = 'DROP TABLE users'",
        "WITH recent AS (SELECT id FROM orders) SELECT * FROM recent",
        "SELECT * FROM t -- trailing comment",
        "SELECT * FROM t;",
    ],
)
def test_accepts_read_only_queries(sql: str):
    assert validate_read_only_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "INSERT INTO t VALUES (1)",
        "UPDATE t SET x = 1",
        "DELETE FROM t",
        "DROP TABLE t",
        "PRAGMA table_info(t)",
        "SELECT 1; SELECT 2",
        "SELECT * INTO new_table FROM t",
        "/*! SELECT 1 */",
        "WITH x AS (SELECT 1) DELETE FROM t",
    ],
)
def test_rejects_write_or_multi_statement(sql: str):
    with pytest.raises(ToolError):
        validate_read_only_sql(sql)


def test_trailing_semicolon_is_removed():
    assert validate_read_only_sql("SELECT 1;") == "SELECT 1"
