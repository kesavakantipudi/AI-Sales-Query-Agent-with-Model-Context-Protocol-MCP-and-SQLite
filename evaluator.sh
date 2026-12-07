#!/bin/bash
# evaluator.sh
# Runs a series of predefined natural language queries against the running API
# to verify end-to-end functionality.

set -u

API_URL="${API_URL:-http://localhost:8000}"

echo "Waiting for API at ${API_URL}/docs..."
until curl --output /dev/null --silent --head --fail "${API_URL}/docs"; do
  printf '.'
  sleep 5
done
echo ""
echo "API is up!"

queries=(
  "Top 3 customers by order count"
  "Average order value by region"
  "Monthly revenue for 2024"
  "Products that have never been ordered"
  "Total spend by customer segment"
)

SUCCESS_COUNT=0

for q in "${queries[@]}"; do
  echo "Testing query: $q"
  response=$(curl -s -X POST "${API_URL}/query" \
    -H "Content-Type: application/json" \
    -d "{\"question\": \"$q\"}")

  if command -v jq >/dev/null 2>&1; then
    result_length=$(echo "$response" | jq '.results | length' 2>/dev/null || echo 0)
  else
    result_length=$(python3 -c 'import json, sys; data = json.load(sys.stdin); print(len(data.get("results", [])))' <<< "$response" 2>/dev/null || echo 0)
  fi

  if [ "${result_length:-0}" -gt 0 ]; then
    echo "✓ SUCCESS (${result_length} rows)"
    SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
  else
    echo "✗ FAILED - No results returned. Response: $response"
  fi
done

echo "${SUCCESS_COUNT} / ${#queries[@]} queries succeeded."

if [ "$SUCCESS_COUNT" -ne "${#queries[@]}" ]; then
  exit 1
fi

