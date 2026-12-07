"""FastAPI application exposing the AI Sales Query Agent."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import LLMConfigurationError, SalesQueryAgent, UnanswerableQueryError
from mcp_server import QueryExecutionError, SQLiteMCPServer, SQLSecurityError


class QueryRequest(BaseModel):
    """Request payload for natural language sales queries."""

    question: str = Field(..., min_length=1, description="Natural language question.")


class ChartData(BaseModel):
    """Simplified chart representation of query results."""

    labels: list[str]
    values: list[float | int]


class QueryResponse(BaseModel):
    """Structured response containing generated SQL, rows, and chart data."""

    sql: str
    results: list[dict[str, Any]]
    chart_data: ChartData


app = FastAPI(
    title="AI Sales Query Agent (MCP + SQLite)",
    description=(
        "Translates natural language sales questions into read-only SQLite queries "
        "using LangChain and an in-process Model Context Protocol (MCP) server."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_mcp_server() -> SQLiteMCPServer:
    """Return a cached SQLiteMCPServer instance."""
    return SQLiteMCPServer()


@lru_cache(maxsize=1)
def get_agent() -> SalesQueryAgent:
    """Return a cached SalesQueryAgent instance."""
    return SalesQueryAgent(mcp_server=get_mcp_server())


@app.get("/health")
def health_check(mcp_server: SQLiteMCPServer = Depends(get_mcp_server)) -> dict[str, Any]:
    """Verify API and database connectivity via MCP."""
    tables = mcp_server.list_tables()
    return {"status": "healthy", "tables": tables}


@app.post("/query", response_model=QueryResponse)
def query_sales(
    request: QueryRequest,
    agent: SalesQueryAgent = Depends(get_agent),
) -> QueryResponse:
    """Translate a natural language question into SQL and return query results."""
    try:
        payload = agent.answer_question(request.question)
        return QueryResponse(**payload)
    except UnanswerableQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SQLSecurityError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Security violation: {exc}",
        ) from exc
    except QueryExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

