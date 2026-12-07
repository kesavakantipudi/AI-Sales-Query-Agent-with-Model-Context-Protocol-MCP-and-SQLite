# AI Sales Query Agent with Model Context Protocol (MCP) and SQLite

A containerized FastAPI service that translates natural language sales questions into read-only SQLite queries using LangChain (Claude or local Ollama) and an in-process Model Context Protocol (MCP) server.

## Architecture

```text
Client (POST /query)
   │
   ▼
FastAPI (main.py)
   │
   ▼
SalesQueryAgent (agent.py)
   ├── 1. Inspect schema via MCP ──► SQLiteMCPServer (mcp_server.py)
   │      • list_tables()                 │
   │      • describe_schema(table)        ▼
   ├── 2. Generate SQL (LangChain)   SQLite (./data/sales.db)
   │      • Anthropic Claude (if ANTHROPIC_API_KEY is set)
   │      • Local Ollama (fallback when key is empty)
   └── 3. Execute read-only SQL ────► execute_query(sql)
          • Enforces SELECT-only
          • Parameterized SQLAlchemy execution
```

## Database Schema

Located at `./data/sales.db`:

- `customers (id, name, region, segment)` — 500 customer records
- `products (id, name, category, price)` — product catalog across `Technology`, `Furniture`, and `Office Supplies`
- `orders (id, customer_id, amount, order_date)` — 1,200 orders spanning 2024–2025
- `order_items (order_id, product_id, quantity)` — line items linking orders and products

## Setup & Running with Docker

1. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   - Set `ANTHROPIC_API_KEY` to use Claude (`claude-3-5-haiku-latest` by default).
   - Leave `ANTHROPIC_API_KEY` empty to use a local Ollama instance (`OLLAMA_MODEL=llama3`, `OLLAMA_BASE_URL=http://host.docker.internal:11434`).

2. **Build and start the service**:
   ```bash
   docker-compose up --build -d
   ```

3. **Verify health**:
   - Swagger UI: `http://localhost:8000/docs`
   - Health endpoint: `curl http://localhost:8000/health`

## API Usage

### `POST /query`

**Request:**
```json
{
  "question": "What is the total revenue from the 'Technology' category?"
}
```

**Response (`200 OK`):**
```json
{
  "sql": "SELECT ROUND(SUM(oi.quantity * p.price), 2) AS total_revenue FROM order_items oi JOIN products p ON oi.product_id = p.id JOIN orders o ON oi.order_id = o.id WHERE p.category = 'Technology';",
  "results": [
    {
      "total_revenue": 1206216.15
    }
  ],
  "chart_data": {
    "labels": ["total_revenue"],
    "values": [1206216.15]
  }
}
```

## Testing & Evaluation

### Pytest Suite
Run unit and API integration tests inside the running container:
```bash
docker-compose exec api pytest
```
Or locally:
```bash
pytest
```

### End-to-End Evaluation Script
Ensure `evaluator.sh` is executable and run it against the live API:
```bash
chmod +x evaluator.sh
./evaluator.sh
```

