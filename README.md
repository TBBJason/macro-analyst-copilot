# Autonomous Quant & Macro Analyst Copilot

Production-grade quantitative research and macro analyst copilot combining **LangGraph**, **PydanticAI**, **Docling**, **Deepgram Nova-3**, **PostgreSQL + pgvector (HNSW)**, **PyIceberg (ZSTD Parquet + Write-Audit-Publish)**, **DuckDB**, and **Polars** behind a **FastAPI + APScheduler** service.

## Architecture

```text
  arXiv + Semantic Scholar ──▶ Docling (PDF → LaTeX/MD) ──┐
                                                           ├──▶ LangGraph + PydanticAI
  sounddevice / Audio File ──▶ Deepgram Nova-3 (Diarized) ─┘     (Parallel Fan-out + Retry)
                                                                       │
                                           ┌───────────────────────────┴───────────────────────────┐
                                           ▼                                                       ▼
                            Write-Audit-Publish (PyIceberg)                         Hot RAG (pgvector HNSW)
                      (quant.papers_staging → audit → quant.papers)                 (sub-50ms cosine search)
                                           │                                                       │
                                           ▼                                                       │
                            DuckDB (iceberg_scan) + Polars                                         │
                         (Zero-ETL + Snapshot Time-Travel)                                         │
                                           └───────────────────────────┬───────────────────────────┘
                                                                       ▼
                                                        FastAPI Hybrid Analyst Q&A
```

## Project Structure

```text
macro-analyst-copilot/
├── pyproject.toml
├── .env.example
├── config.py
├── main.py                       # FastAPI app, APScheduler cron, REST endpoints
├── schemas/
│   ├── __init__.py
│   └── models.py                 # Strict Pydantic v2 schemas & validators
├── storage/
│   ├── __init__.py
│   ├── iceberg_catalog.py        # PyIceberg SqlCatalog, ZSTD Parquet, WAP staging/publish
│   └── vector_store.py           # PostgreSQL + pgvector HNSW setup & semantic search
├── ingestion/
│   ├── __init__.py
│   ├── arxiv_client.py           # arXiv + Semantic Scholar citation velocity + Docling
│   └── audio_client.py           # sounddevice live capture + Deepgram Nova-3 diarization
├── pipelines/
│   ├── __init__.py
│   ├── llm.py                    # PydanticAI structured extraction & synthesis agents
│   ├── paper_graph.py            # LangGraph state machine for quant papers
│   └── call_graph.py             # LangGraph state machine for macro/earnings calls
├── analytics/
│   ├── __init__.py
│   └── duckdb_queries.py         # DuckDB iceberg_scan + Polars joins & time travel
└── tests/
    ├── test_schemas.py
    └── test_pipelines_logic.py
```

## Setup & Installation

1. **Create a Python 3.11+ virtual environment and install dependencies:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

2. **Start PostgreSQL with `pgvector` (Docker example):**

```bash
docker run -d --name macro-pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=macro_copilot \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

3. **Configure environment variables:**

```bash
cp .env.example .env
# Populate OPENAI_API_KEY / ANTHROPIC_API_KEY, DEEPGRAM_API_KEY, and POSTGRES_DSN
```

## Running the Service

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

## Core API Endpoints

- `GET /health` — Service health and APScheduler cron job status.
- `POST /ingest/papers` — Manually trigger the arXiv + Semantic Scholar + Docling + LangGraph WAP pipeline.
- `POST /ingest/calls/upload` — Upload an earnings/FOMC audio file for Deepgram Nova-3 diarization and extraction.
- `POST /ingest/calls/record` — Capture live system/mic audio via `sounddevice` and process it.
- `POST /ingest/calls/transcript` — Ingest a pre-transcribed call directly through the LangGraph pipeline.
- `POST /briefings/query` — Hybrid Q&A combining `pgvector` HNSW semantic search, DuckDB/Polars Iceberg aggregates, and PydanticAI synthesis (supports `as_of_date` and `snapshot_id` for bias-free analysis).
- `GET /lakehouse/snapshots` — Inspect Iceberg snapshot lineage and WAP commit metadata.
- `GET /lakehouse/time-travel` — Query historical paper/call records pinned to a specific Iceberg `snapshot_id` or `as_of_date`.
- `GET /analytics/summary` — Partitioned DuckDB + Polars summary by `asset_class` and `publication_month`.

## Running Tests

```bash
pytest
```
# macro-analyst-copilot
