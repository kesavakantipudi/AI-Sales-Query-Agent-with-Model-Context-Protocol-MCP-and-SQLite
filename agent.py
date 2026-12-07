"""LangChain-powered Text-to-SQL agent using the SQLite MCP server."""

from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from mcp_server import QueryExecutionError, SQLiteMCPServer, SQLSecurityError


class UnanswerableQueryError(ValueError):
    """Raised when a natural language question cannot be answered from the schema."""


class LLMConfigurationError(RuntimeError):
    """Raised when the configured LLM provider cannot be initialized or reached."""


_SYSTEM_PROMPT = """You are an expert SQLite data analyst. Your job is to translate a natural language question into a single, accurate, read-only SQLite SELECT query using ONLY the database schema provided below.

Database Schema (retrieved via MCP):
{schema}

Strict Rules:
1. Return ONLY the raw SQLite SELECT query, with no markdown formatting, no backticks, and no explanation.
2. Only use tables and columns that exist in the provided schema.
3. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, ATTACH, PRAGMA, or multiple statements.
4. Use clear, descriptive column aliases (e.g., total_customers, total_revenue, order_count).
5. If the user's question is unrelated to this sales database, asks about concepts/tables not in the schema (such as weather, stocks, or external events), or cannot be answered with a SQL query against the schema, respond ONLY with:
CANNOT_ANSWER: <brief reason why the question cannot be answered from the sales schema>

Examples:
Question: What is the total number of customers?
SELECT COUNT(*) AS total_customers FROM customers;

Question: What is the total revenue from the 'Technology' category?
SELECT ROUND(SUM(oi.quantity * p.price), 2) AS total_revenue FROM order_items oi JOIN products p ON oi.product_id = p.id JOIN orders o ON oi.order_id = o.id WHERE p.category = 'Technology';

Question: Top 3 customers by order count
SELECT c.name, COUNT(o.id) AS order_count FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name ORDER BY order_count DESC LIMIT 3;

Question: Monthly revenue for 2024
SELECT strftime('%Y-%m', order_date) AS month, ROUND(SUM(amount), 2) AS revenue FROM orders WHERE order_date LIKE '2024-%' GROUP BY month ORDER BY month;

Question: Products that have never been ordered
SELECT p.id, p.name, p.category, p.price FROM products p LEFT JOIN order_items oi ON p.id = oi.product_id WHERE oi.product_id IS NULL;

Question: What is the weather like today?
CANNOT_ANSWER: The sales database only contains customers, orders, products, and order_items, and does not have weather data.
"""


def _extract_sql_or_refusal(raw_response: str) -> str:
    """Clean LLM output and detect CANNOT_ANSWER refusals."""
    text = raw_response.strip()

    # Strip markdown code fences such as ```sql ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:sql)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    if text.upper().startswith("CANNOT_ANSWER"):
        reason = text.split(":", 1)[1].strip() if ":" in text else (
            "The question cannot be answered using the available sales database schema."
        )
        raise UnanswerableQueryError(reason)

    return text


def build_chart_data(results: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Convert SQL query result rows into {labels, values} for charting."""
    if not results:
        return {"labels": [], "values": []}

    columns = list(results[0].keys())
    if len(columns) == 1:
        col = columns[0]
        first_val = results[0][col]
        if isinstance(first_val, (int, float)) and not isinstance(first_val, bool):
            if len(results) == 1:
                return {"labels": [col], "values": [first_val]}
            return {
                "labels": [f"Row {i + 1}" for i in range(len(results))],
                "values": [row[col] for row in results],
            }
        return {
            "labels": [str(row[col]) for row in results],
            "values": [1 for _ in results],
        }

    # Find first numeric column for values and first non-numeric (or other) column for labels
    numeric_col: str | None = None
    label_col: str | None = None

    for col in columns:
        sample = next((row[col] for row in results if row[col] is not None), None)
        is_num = isinstance(sample, (int, float)) and not isinstance(sample, bool)
        if is_num and numeric_col is None:
            numeric_col = col
        elif not is_num and label_col is None:
            label_col = col

    if label_col is None:
        label_col = columns[0]
    if numeric_col is None:
        return {
            "labels": [str(row[label_col]) for row in results],
            "values": [1 for _ in results],
        }

    labels = [str(row[label_col]) for row in results]
    values = [
        row[numeric_col] if isinstance(row[numeric_col], (int, float)) else 0
        for row in results
    ]
    return {"labels": labels, "values": values}


class SalesQueryAgent:
    """Orchestrates MCP schema inspection, LangChain SQL generation, and execution."""

    def __init__(
        self,
        mcp_server: SQLiteMCPServer | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        self.mcp_server = mcp_server or SQLiteMCPServer()
        self._llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _SYSTEM_PROMPT),
                ("human", "{question}"),
            ]
        )

    def _get_llm(self) -> BaseChatModel:
        """Lazily initialize Claude (Anthropic) or local Ollama via LangChain."""
        if self._llm is not None:
            return self._llm

        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if api_key:
            from langchain_anthropic import ChatAnthropic

            model_name = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
            self._llm = ChatAnthropic(
                model=model_name,
                anthropic_api_key=api_key,
                temperature=0,
                max_tokens=512,
            )
            return self._llm

        from langchain_ollama import ChatOllama

        ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
        ollama_base_url = os.getenv(
            "OLLAMA_BASE_URL", "http://host.docker.internal:11434"
        )
        self._llm = ChatOllama(
            model=ollama_model,
            base_url=ollama_base_url,
            temperature=0,
        )
        return self._llm

    def generate_sql(self, question: str, schema_context: str) -> str:
        """Invoke the LLM to generate a SQL query from natural language."""
        llm = self._get_llm()
        chain = self.prompt | llm
        try:
            response = chain.invoke(
                {"schema": schema_context, "question": question}
            )
        except Exception as exc:
            raise LLMConfigurationError(
                f"LLM invocation failed: {exc}"
            ) from exc

        content = response.content if hasattr(response, "content") else str(response)
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return _extract_sql_or_refusal(str(content))

    def answer_question(self, question: str) -> dict[str, Any]:
        """Run the full MCP + LangChain Text-to-SQL pipeline."""
        if not question or not question.strip():
            raise UnanswerableQueryError("Question must not be empty.")

        # Step 1: Inspect database schema via MCP tools
        schema_context = self.mcp_server.get_full_schema_context()

        # Step 2: Generate SQL with LangChain LLM
        sql = self.generate_sql(question.strip(), schema_context)

        # Step 3: Execute query safely via MCP server
        results = self.mcp_server.execute_query(sql)

        # Step 4: Format chart_data and return structured response
        chart_data = build_chart_data(results)
        return {
            "sql": sql,
            "results": results,
            "chart_data": chart_data,
        }

