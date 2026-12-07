"""Model Context Protocol (MCP) server for secure, read-only SQLite access."""

from __future__ import annotations

import os
import re
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError


class SQLSecurityError(ValueError):
    """Raised when a query violates read-only SQL security rules."""


class QueryExecutionError(RuntimeError):
    """Raised when a validated SQL query fails during database execution."""


_FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "GRANT",
    "REVOKE",
)

_FORBIDDEN_PATTERN = re.compile(
    r"\b(" + "|".join(_FORBIDDEN_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# Matches single-quoted or double-quoted SQL string literals so keywords inside
# literal values (e.g. WHERE name = 'Update') are not falsely rejected.
_STRING_LITERAL_PATTERN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")


def _strip_sql_comments(sql: str) -> str:
    """Remove SQL line and block comments outside string literals."""
    sql = re.sub(r"/\*[\s\S]*?\*/", " ", sql)
    sql = re.sub(r"--[^\r\n]*", " ", sql)
    return sql.strip()


def validate_readonly_sql(sql: str) -> str:
    """Validate that a SQL string is a single read-only SELECT/WITH statement.

    Returns the normalized SQL string (with trailing semicolon removed) or
    raises SQLSecurityError if the query is unsafe.
    """
    if not sql or not isinstance(sql, str):
        raise SQLSecurityError("SQL query must be a non-empty string.")

    cleaned = _strip_sql_comments(sql)
    if not cleaned:
        raise SQLSecurityError("SQL query is empty after removing comments.")

    # Allow a single trailing semicolon, but reject multiple statements.
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    without_literals = _STRING_LITERAL_PATTERN.sub("''", cleaned)
    if ";" in without_literals:
        raise SQLSecurityError(
            "Multiple SQL statements are not permitted in read-only mode."
        )

    upper_sql = without_literals.lstrip().upper()
    if not (upper_sql.startswith("SELECT") or upper_sql.startswith("WITH")):
        raise SQLSecurityError(
            "Only read-only SELECT queries are allowed; non-SELECT statements are rejected."
        )

    match = _FORBIDDEN_PATTERN.search(without_literals)
    if match:
        raise SQLSecurityError(
            f"Forbidden SQL keyword '{match.group(1).upper()}' detected. Only read-only SELECT queries are permitted."
        )

    return cleaned


class SQLiteMCPServer:
    """In-process MCP server exposing safe, read-only SQLite tools."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or os.getenv(
            "DATABASE_URL", "sqlite:///./data/sales.db"
        )
        connect_args = (
            {"check_same_thread": False}
            if self.database_url.startswith("sqlite")
            else {}
        )
        self.engine: Engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            future=True,
        )

    def list_tables(self) -> list[str]:
        """Return a sorted list of table names in the SQLite database."""
        inspector = inspect(self.engine)
        return sorted(inspector.get_table_names())

    def describe_schema(self, table_name: str) -> list[dict[str, Any]]:
        """Return column metadata (name, type, nullable, primary_key) for a table."""
        tables = self.list_tables()
        if table_name not in tables:
            raise ValueError(f"Unknown table '{table_name}'. Available tables: {tables}")

        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name)
        pk_cols = set(inspector.get_pk_constraint(table_name).get("constrained_columns", []))
        return [
            {
                "name": col["name"],
                "type": str(col["type"]),
                "nullable": bool(col.get("nullable", True)),
                "primary_key": col["name"] in pk_cols,
            }
            for col in columns
        ]

    def get_full_schema_context(self) -> str:
        """Gather all table schemas via MCP tools into a formatted prompt string."""
        lines: list[str] = []
        for table in self.list_tables():
            cols = self.describe_schema(table)
            col_defs = ", ".join(
                f"{c['name']} {c['type']}" + (" PRIMARY KEY" if c["primary_key"] else "")
                for c in cols
            )
            lines.append(f"- {table} ({col_defs})")
        return "\n".join(lines)

    def execute_query(
        self, sql: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute a validated read-only SELECT query using parameterized execution."""
        safe_sql = validate_readonly_sql(sql)
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(safe_sql), params or {})
                return [dict(row._mapping) for row in result]
        except SQLAlchemyError as exc:
            raise QueryExecutionError(f"Database query failed: {exc}") from exc

