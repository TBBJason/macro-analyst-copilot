# Autonomous Quant & Macro Analyst Copilot — Agent Context Guide

## Project Overview

**Autonomous Quant & Macro Analyst Copilot** is an AI-orchestrated quantitative research and macro analyst system. It automates two ingestion workflows—scheduled arXiv quantitative finance paper ingestion and live/recorded financial call transcription—and persists outputs in a hybrid Hot (`PostgreSQL` + `pgvector`) / Cold (`PyIceberg` + ZSTD `Parquet`) lakehouse for sub-50ms semantic RAG and look-ahead-free historical analytics via `DuckDB` and `Polars`.

**Current Status:** Core project scaffolding, schemas, storage layers, LangGraph/PydanticAI pipelines, DuckDB/Polars analytics, and FastAPI endpoints are implemented. Schema and config unit tests pass; full end-to-end integration requires installing Python 3.11+ dependencies (`pip install -e ".[dev]"`), running PostgreSQL with `pgvector`, and supplying API keys in `.env`.

---

## Tech Stack & Layout

### Backend & API (Python 3.11+)
- **Framework:** FastAPI + Uvicorn (`main:app`)
- **Scheduling:** `APScheduler` (`AsyncIOScheduler` + `CronTrigger`)
- **Config:** `pydantic-settings` (`config.py`) reading `.env`
- **Testing:** `pytest` + `pytest-asyncio` in `tests/`

**Key files:**
- `main.py` — FastAPI app lifespan, APScheduler cron registration, and REST endpoints
- `config.py` — `Settings` model and local data directory initialization
- `schemas/models.py` — Strict Pydantic v2 models (`PaperSummary`, `CallSummary`, `BriefingQueryResponse`, `WAPAuditResult`, `SnapshotInfo`)

### AI Orchestration & Ingestion
- **Orchestration:** `LangGraph` (`StateGraph` with conditional screening/routing, parallel fan-out extraction, and retry edges)
- **Structured Extraction:** `PydanticAI` (`CopilotAgentRegistry` in `pipelines/llm.py`)
- **Research Ingest:** `arxiv`, `httpx` (Semantic Scholar citation velocity), `docling` (PDF → LaTeX-preserving Markdown)
- **Audio Ingest:** `sounddevice` + `soundfile` (live WAV capture), `deepgram-sdk` (Nova-3 diarization + financial keyword boosting)

**Key files:**
- `ingestion/arxiv_client.py` — `ArxivResearchClient`, `compute_citation_velocity`, `parse_pdf_to_markdown`
- `ingestion/audio_client.py` — `AudioCallClient`, `record_live_audio`
- `pipelines/paper_graph.py` — `PaperGraphPipeline` and `validate_paper_summary`
- `pipelines/call_graph.py` — `CallGraphPipeline` and `validate_call_summary`

### Storage & Analytical Lakehouse
- **Hot Vector Layer:** `PostgreSQL` + `pgvector` (`psycopg` async/sync) with HNSW cosine index on `document_chunks`
- **Cold Lakehouse Layer:** `PyIceberg` (`SqlCatalog` over local SQLite) + ZSTD-compressed `Apache Parquet` (`quant.papers`, `quant.calls`, and `_staging` tables) with hidden partitioning (`MonthTransform` on timestamp + `IdentityTransform` on `asset_class`) and Write-Audit-Publish (WAP)
- **Zero-ETL Analytics:** `DuckDB` (`iceberg` extension `iceberg_scan`) + `Polars` vectorized joins and snapshot time-travel

**Key files:**
- `storage/iceberg_catalog.py` — `IcebergLakehouse`, `WAPAuditError`, WAP staging/audit/publish helpers
- `storage/vector_store.py` — `HybridVectorStore`, `EmbeddingClient`, `chunk_text`
- `analytics/duckdb_queries.py` — `LakehouseAnalytics` (partitioned scans, time-travel, cross-asset joins)

---

## Environment Variables

Read by `config.py` from `.env` (template in `.env.example`):
- **LLM & Embeddings:** `LLM_MODEL`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `EMBEDDING_API_BASE`
- **Ingestion:** `DEEPGRAM_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY` (optional), `ARXIV_QUERY`, `ARXIV_MAX_RESULTS`, `MIN_CITATION_VELOCITY`, `PAPER_CRON_EXPRESSION`
- **Audio:** `AUDIO_SAMPLE_RATE`, `AUDIO_CHANNELS`, `AUDIO_DEFAULT_RECORD_SECONDS`
- **Storage:** `POSTGRES_DSN`, `PGVECTOR_HNSW_M`, `PGVECTOR_HNSW_EF_CONSTRUCTION`, `PGVECTOR_HNSW_EF_SEARCH`, `ICEBERG_CATALOG_NAME`, `ICEBERG_NAMESPACE`, `ICEBERG_CATALOG_URI`, `ICEBERG_WAREHOUSE_URI`, `DATA_DIR`

---

## Running Locally

### Setup (Python 3.11+ & pgvector)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# Populate API keys and POSTGRES_DSN

docker run -d --name macro-pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=macro_copilot \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### API Server
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Tests
```bash
pytest -v
```

---

## Critical Gotchas & WIP

- **Python 3.11+ required:** `pyproject.toml` targets `>=3.11`. Host global `python3` may be older (`3.10.11`) and lack optional packages (`langgraph`, `pydantic-ai`, `pgvector`, `pyiceberg`, `duckdb`, `polars`), causing `pytest.importorskip` tests to skip until run inside the `.venv`.
- **PostgreSQL unavailability on startup:** `main.py` logs a warning and continues if `pgvector` schema initialization fails during lifespan startup, so `/briefings/query` and vector indexing will fail until Postgres is running.
- **Deterministic embedding fallback:** If `OPENAI_API_KEY` is unset or left as the `sk-your-...` placeholder, `EmbeddingClient` falls back to a deterministic SHA-256 token-hash vector—useful for offline smoke tests, not real semantic retrieval.
- **DuckDB `iceberg` extension fallback:** `LakehouseAnalytics._read_polars` uses DuckDB `iceberg_scan` (with `unsafe_enable_version_guessing = true`) and falls back to `IcebergLakehouse.scan_to_arrow` if the DuckDB `iceberg` extension cannot load offline.
- **Live audio hardware:** `POST /ingest/calls/record` requires a working audio input device accessible to `sounddevice` / PortAudio.

---

## How I Work

1. **I ask clarifying questions** when requirements are ambiguous or incomplete
2. **I propose approaches** when there are trade-offs; you decide the direction
3. **I write code directly** for straightforward tasks; scaffolding for complex ones
4. **I verify by default** — run tests, check the app works, and report exact pass/skip/fail scope
5. **I keep things focused** — do what was asked, avoid premature abstraction
6. **I keep context & decisions current** — update `AGENTS.md` when architecture, gotchas, or commands change, and log significant choices in `DECISIONS.md`

---

## Architectural Decision Log

Significant decisions (architecture, database/storage design, algorithm/model choices, API contracts, deployment) go in `DECISIONS.md` using the ADR format below. Never overwrite past entries; supersede them with new ADRs if requirements change.

**To create an ADR:**
```markdown
## ADR-XXX: <Short Title>
- **Date:** YYYY-MM-DD
- **Status:** Accepted | Superseded by ADR-YYY
- **Area:** Architecture | Backend | Frontend | Database | Storage | Algorithm | AI/Pipelines | API | Infra/Deployment
- **Concept Tags:** `tag_one`, `tag_two`
- **Context & Problem:** What constraint or requirement forced this choice?
- **Decision:** What was chosen?
- **Alternatives Considered & Why Rejected:**
  - *Option A:* Why rejected.
  - *Option B:* Why rejected.
- **Trade-offs & Failure Modes:** What breaks if ignored, and what maintenance burden does this introduce?
```
