"""Pytest suite for the MCP server and FastAPI /query endpoint."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from agent import SalesQueryAgent
from main import app, get_agent, get_mcp_server
from mcp_server import SQLiteMCPServer, SQLSecurityError


class _StubLLM:
    """Minimal LangChain-compatible stub LLM for deterministic API tests."""

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses

    def __call__(self, prompt_value: Any) -> MagicMock:
        if hasattr(prompt_value, "to_messages"):
            question_text = str(prompt_value.to_messages()[-1].content)
        else:
            question_text = str(prompt_value)
        for key, sql in self.responses.items():
            if key.lower() in question_text.lower():
                msg = MagicMock()
                msg.content = sql
                return msg
        msg = MagicMock()
        msg.content = "CANNOT_ANSWER: Question is outside the sales database schema."
        return msg


@pytest.fixture()
def mcp_server() -> SQLiteMCPServer:
    return get_mcp_server()


@pytest.fixture()
def client(mcp_server: SQLiteMCPServer) -> TestClient:
    stub_llm = _StubLLM(
        {
            "total number of customers": "SELECT COUNT(*) AS total_customers FROM customers;",
            "total revenue from the 'Technology' category": (
                "SELECT ROUND(SUM(oi.quantity * p.price), 2) AS total_revenue "
                "FROM order_items oi "
                "JOIN products p ON oi.product_id = p.id "
                "JOIN orders o ON oi.order_id = o.id "
                "WHERE p.category = 'Technology';"
            ),
            "weather like today": (
                "CANNOT_ANSWER: The sales database does not contain weather information."
            ),
            "drop the customers table": "DROP TABLE customers;",
        }
    )
    test_agent = SalesQueryAgent(mcp_server=mcp_server, llm=stub_llm)  # type: ignore[arg-type]
    app.dependency_overrides[get_agent] = lambda: test_agent
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_mcp_list_tables_and_describe_schema(mcp_server: SQLiteMCPServer) -> None:
    tables = mcp_server.list_tables()
    assert tables == ["customers", "order_items", "orders", "products"]

    customer_cols = [c["name"] for c in mcp_server.describe_schema("customers")]
    assert customer_cols == ["id", "name", "region", "segment"]


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DROP TABLE customers;",
        "DELETE FROM customers WHERE id = 1;",
        "UPDATE customers SET region = 'West';",
        "INSERT INTO customers (name, region, segment) VALUES ('X', 'North', 'Consumer');",
        "SELECT COUNT(*) FROM customers; DROP TABLE customers;",
        "PRAGMA table_info(customers);",
    ],
)
def test_mcp_rejects_non_select_queries(
    mcp_server: SQLiteMCPServer, unsafe_sql: str
) -> None:
    with pytest.raises(SQLSecurityError):
        mcp_server.execute_query(unsafe_sql)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert set(body["tables"]) == {"customers", "order_items", "orders", "products"}


def test_query_total_customers(client: TestClient) -> None:
    resp = client.post(
        "/query",
        json={"question": "What is the total number of customers?"},
    )
    assert resp.status_code == 200
    data = resp.json()

    assert isinstance(data["sql"], str)
    assert "select" in data["sql"].lower()
    assert "customers" in data["sql"].lower()

    assert isinstance(data["results"], list)
    assert len(data["results"]) == 1
    assert list(data["results"][0].values())[0] == 500

    assert "chart_data" in data
    assert isinstance(data["chart_data"]["labels"], list)
    assert isinstance(data["chart_data"]["values"], list)
    assert data["chart_data"]["values"] == [500]


def test_query_technology_revenue(client: TestClient) -> None:
    resp = client.post(
        "/query",
        json={"question": "What is the total revenue from the 'Technology' category?"},
    )
    assert resp.status_code == 200
    data = resp.json()

    sql_lower = data["sql"].lower()
    assert "products" in sql_lower
    assert "order_items" in sql_lower
    assert "orders" in sql_lower
    assert "technology" in sql_lower

    assert len(data["results"]) == 1
    revenue = list(data["results"][0].values())[0]
    assert revenue == pytest.approx(1206216.15)


def test_query_unanswerable_question_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/query",
        json={"question": "What is the weather like today?"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert "detail" in body
    assert len(body["detail"]) > 0


def test_query_blocks_destructive_sql_from_llm(client: TestClient) -> None:
    resp = client.post(
        "/query",
        json={"question": "Please drop the customers table"},
    )
    assert resp.status_code == 500
    body = resp.json()
    assert "detail" in body
    assert "security violation" in body["detail"].lower()

