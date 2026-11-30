# Supermarket Ops Agent

An AI assistant for supermarket store managers. Ask it in Greek or English:

> *«Ποια προϊόντα θα τελειώσουν αυτή την εβδομάδα στο Περιστέρι;»*
> *«Ένα ψυγείο γαλακτοκομικών δείχνει 7 βαθμούς εδώ και 3 ώρες. Τι κάνω;»*
> *«Πόσος κιμάς έχει μείνει και σε τι θερμοκρασία πρέπει να είναι το ψυγείο του;»*

It answers by calling the company's systems (stock, sales forecasts, promotions) through an
**MCP server**, and by searching internal procedures with **LlamaIndex**. A **LangChain** agent
decides which tools to use. Guardrails and an eval set check that the answers are grounded in
real data.

All company data is invented: a fictional Greek chain called ΦρέσκοΜάρκετ with 4 stores and
20 products.

## Architecture

```mermaid
flowchart LR
    U[Store manager] -->|question| API[FastAPI /ask or CLI]
    API --> G1[Input guardrail<br/>injection + PII redaction]
    G1 --> A[LangChain agent<br/>create_agent on LangGraph]
    A <-->|MCP over stdio| M[MCP server<br/>store tools]
    M --> DB[(SQLite<br/>stock, sales, promotions)]
    A <--> D[search_internal_docs<br/>LlamaIndex retriever]
    D --> V[(Vector index<br/>Greek procedure docs)]
    A --> G2[Grounding check<br/>every number must come from a tool]
    G2 -->|answer + tools used + grounded flag| API
```

| Part | What it does | File |
|---|---|---|
| MCP server | Exposes store data as 7 tools: `search_products`, `get_stock`, `forecast_demand`, `low_stock_report`, `get_promotions`, `list_stores`, `today`. Read-only database connection. | `src/ops_agent/mcp_server.py` |
| Store logic | Plain, tested SQL and Python behind the tools. Accent-insensitive Greek search. | `src/ops_agent/store_data.py` |
| Forecast | Baseline: same-weekday average over the last 4 weeks (stores close on Sundays). Swappable for a trained model without changing the tool. | `store_data.forecast_demand` |
| Document search | LlamaIndex loads 5 Greek markdown procedures, splits by heading, embeds with OpenAI, returns chunks labelled `[file › section]` for citations. | `src/ops_agent/docs_search.py` |
| Agent | LangChain `create_agent` with MCP tools (via `langchain-mcp-adapters`) plus the docs tool, model and tool-call limits. | `src/ops_agent/agent.py` |
| Guardrails | Input: prompt-injection patterns, length limit, PII redaction (email, card, Greek mobile). Output: numbers in the answer must appear in this turn's tool results. | `src/ops_agent/guardrails.py` |
| Evals | 18 labelled cases: tool selection, facts, grounding, refusals. Expected numbers are computed live from the database. | `evals/cases.jsonl`, `src/ops_agent/evals.py` |

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
uv sync
cp .env.example .env            # add your OPENAI_API_KEY

uv run --env-file .env ops-agent-index    # build the document index once
uv run --env-file .env ops-agent          # chat in the terminal
uv run --env-file .env ops-agent-evals    # run the eval set

# REST API
uv run --env-file .env uvicorn ops_agent.api:app --reload
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Υπάρχει προσφορά στο ελαιόλαδο στο Περιστέρι;"}'
```

Docker:

```bash
docker build -t supermarket-ops-agent .
docker run -p 8000:8000 --env-file .env supermarket-ops-agent
```

The MCP server also works on its own with any MCP client (for example Claude Desktop):
`uv run ops-agent-mcp`.

## Tests

```bash
uv run pytest
```

The tests need **no API key**. The agent tests use a scripted fake chat model, so the full loop
runs for real (agent → MCP server subprocess → SQLite → guardrails) without calling OpenAI.
CI runs lint, tests and a Docker build on every push.

## Design decisions

- **MCP for internal systems.** The store tools live behind an MCP server, not inside the agent.
  Any MCP client can reuse them, and the database connection is read-only, so the agent cannot
  change data even if it is tricked.
- **Two frameworks, each where it is strongest.** LangChain/LangGraph runs the agent loop and
  tool calling. LlamaIndex handles document loading, heading-based chunking and retrieval.
- **Guardrails in code, not in the prompt.** Prompt instructions can be ignored by the model.
  The input check runs before any model call, and the grounding check runs on the final answer.
  If the model states a number no tool returned, the answer is flagged and the API returns
  `grounded: false`.
- **Deterministic data and evals.** The data is generated from a fixed seed and a fixed date,
  and eval expectations are computed from the database, so results are comparable run to run.

## Eval results

Not run yet. Run `uv run ops-agent-evals` with your key; results are saved to
`evals/results/latest.json`.

## Next steps

- Replace the baseline forecast with a trained model from my M5 retail demand forecasting project.
- LLM-as-judge for answer quality on the document questions, next to the deterministic checks.
- Hybrid search (BM25 + vectors) for Greek, measured against the eval set.
- Postgres instead of SQLite, and the MCP server over HTTP so several agents can share it.
