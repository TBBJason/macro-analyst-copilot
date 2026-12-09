# Architectural Decisions

This log records significant architectural choices for the Autonomous Quant & Macro Analyst Copilot. New ADRs append to the bottom; existing entries are never rewritten — they are superseded by newer ADRs if requirements change.

---

## ADR-001: Hybrid Hot (pgvector) + Cold (Iceberg) Storage Split
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** Architecture / Storage
- **Concept Tags:** `storage`, `rag`, `lakehouse`, `latency`
- **Context & Problem:** The copilot has two conflicting access patterns: sub-50ms semantic RAG against chunked text for live analyst Q&A, and look-ahead-free historical/cross-asset analytics against immutable, point-in-time snapshots. No single store does both well.
- **Decision:** Split persistence into a Hot Layer (`PostgreSQL` + `pgvector` HNSW cosine, [storage/vector_store.py](storage/vector_store.py)) that holds chunked embeddings for retrieval, and a Cold Layer (`PyIceberg` with ZSTD Parquet, [storage/iceberg_catalog.py](storage/iceberg_catalog.py)) that holds the canonical structured record plus full source text. The LangGraph pipelines write to Iceberg first (WAP, see ADR-002) and then index into pgvector, so the vector store is a derived projection — Iceberg is the source of truth.
- **Alternatives Considered & Why Rejected:**
  - *Single Postgres with pgvector + JSONB:* Rejected — no native snapshot time-travel, no columnar scan performance, and partition pruning on `asset_class` + month would need hand-rolled indexing.
  - *Single lakehouse (Iceberg only), query-time vector search:* Rejected — DuckDB vector search is fine for batch, but not for the sub-50ms latency budget on `/briefings/query`.
- **Trade-offs & Failure Modes:** Two stores means two schemas to evolve in lockstep. If a WAP commit succeeds but vector indexing fails, the system is temporarily inconsistent — the pipeline currently surfaces the failure via `status: "failed"` but does not retry the index step. A reindex routine from Iceberg → pgvector is a known follow-up.

---

## ADR-002: Write-Audit-Publish (WAP) via Iceberg Staging Tables
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** Storage / AI Pipelines
- **Concept Tags:** `data_quality`, `iceberg`, `wap`, `llm_hallucination`
- **Context & Problem:** LLM-extracted quantitative fields (Sharpe, drawdown, sentiment scores, basis points) can be plausible-looking but wrong — the classic zero-cost Sharpe > 6 hallucination is the canonical failure. Once a bad row is committed to the main table, every downstream Polars/DuckDB aggregate and every pgvector-indexed chunk inherits the poison, and Iceberg snapshots only let you revert — not selectively surgically delete.
- **Decision:** Publish via the Iceberg WAP pattern with explicit staging tables (`quant.papers_staging`, `quant.calls_staging`). The pipeline writes staged Arrow into the staging table, runs `audit_paper_records` / `audit_call_records` ([storage/iceberg_catalog.py:226](storage/iceberg_catalog.py:226)) to enforce range bounds, NaN/Inf checks, and domain heuristics (zero-cost Sharpe > 6 without cost disclosure), and only appends to the production table on pass. On fail, a `WAPAuditError` short-circuits the commit; the staged snapshot is retained for forensic review.
- **Alternatives Considered & Why Rejected:**
  - *Validate in-memory before the first write:* Rejected — audit would still happen, but any failure loses the batch and its ingestion context. The staging snapshot gives you a replayable artifact.
  - *Post-commit DQ checks + revert:* Rejected — Iceberg revert is snapshot-granular, so a single bad row in a mixed batch forces you to drop the whole snapshot.
- **Trade-offs & Failure Modes:** Each publish writes the batch twice (staging + main), doubling local I/O and roughly doubling snapshot count. The staging tables need their own retention/expiration policy, which is not yet implemented — they will grow unbounded until someone wires up snapshot expiration.

---

## ADR-003: LangGraph `StateGraph` with Parallel Fan-out and Bounded Retry
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** AI/Pipelines
- **Concept Tags:** `orchestration`, `langgraph`, `latency`, `retry`
- **Context & Problem:** Each paper and each call requires at least two independent structured extractions (methodology vs empirical; macro/guidance vs metrics/actions). Running them sequentially doubles LLM latency and spend; running them without a shared retry semantic means any single validation miss restarts everything.
- **Decision:** Model each pipeline as a `langgraph.StateGraph` ([pipelines/paper_graph.py](pipelines/paper_graph.py), [pipelines/call_graph.py](pipelines/call_graph.py)) with explicit parallel edges from a fan-out node into the two PydanticAI extractors, a deterministic `merge_and_validate` fan-in that produces the canonical `PaperSummary` / `CallSummary`, and a conditional retry edge that loops back to the extractors with `validation_errors` in the prompt. Retry is bounded at 2 attempts; a third failure routes to `fail_paper` / `fail_call` and ends the graph.
- **Alternatives Considered & Why Rejected:**
  - *`asyncio.gather` directly from a FastAPI handler:* Rejected — no durable state, no built-in retry, no conditional routing, and awkward to add a validation step between branches.
  - *Linear LangGraph without fan-out:* Rejected — doubles wall-clock on every paper/call and leaves LLM capacity on the table.
  - *Temporal / Dagster / Prefect:* Rejected for this phase — heavyweight infra for a single-node copilot. Reconsider if we horizontally scale ingestion.
- **Trade-offs & Failure Modes:** Both parallel branches share the same `validation_errors` payload on retry, so one branch's error prompts a re-run of both. Retries double LLM spend on flaky papers. The `retry_prepare → extract_*` edges fan back into `merge_and_validate` with two inbound edges, which LangGraph collapses correctly but warrants a dedicated test (see roadmap).

---

## ADR-004: PydanticAI for Structured LLM Extraction
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** AI/Pipelines
- **Concept Tags:** `structured_output`, `pydantic`, `type_safety`
- **Context & Problem:** Every LLM call in this system must return a schema that downstream code can assume is well-typed — Iceberg Arrow schemas, pgvector metadata, FastAPI response models, and deterministic validators all key off strict Pydantic v2 models. Loose JSON prompting with post-hoc parsing couples hallucination risk to parse-error-recovery code.
- **Decision:** Wire every extraction through PydanticAI `Agent[None, T]` ([pipelines/llm.py](pipelines/llm.py)) with `output_type` bound to a Pydantic v2 model that has `model_config = ConfigDict(extra="forbid")`. Keep provider agnostic via the `LLM_MODEL` string (`openai:gpt-4o`, `anthropic:claude-...`), set `retries=2` on the agent itself (orthogonal to the graph-level retry), and propagate API keys via `configure_provider_env`.
- **Alternatives Considered & Why Rejected:**
  - *Raw OpenAI JSON-mode + `pydantic.TypeAdapter`:* Rejected — loses provider abstraction and requires re-implementing retry + validation glue.
  - *Instructor:* Rejected mainly for cohesion with the LangGraph node signature; PydanticAI's `Agent.run()` integrates cleanly as an awaitable.
- **Trade-offs & Failure Modes:** PydanticAI is young — API churn risk is real, and we're pinned to `>=0.2.0`. If the provider abstraction breaks, we fall back to per-provider glue. Schemas with `extra="forbid"` are strict by design: when the paper mentions a new empirical metric we care about, we must add it to the schema, not let it leak through.

---

## ADR-005: Iceberg Partitioning on `MonthTransform(timestamp) + IdentityTransform(asset_class)`
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** Storage
- **Concept Tags:** `partitioning`, `query_performance`, `iceberg`
- **Context & Problem:** Analytical queries are almost always scoped by month (publication_month filter, cross-asset month-over-month comparisons) and by asset class (equities-only, rates-only). Full-scan every `/analytics/summary` call is wasteful.
- **Decision:** Use hidden partitioning ([storage/iceberg_catalog.py:66](storage/iceberg_catalog.py:66)) on `MonthTransform(published_at)` + `IdentityTransform(asset_class)` for papers, and the equivalent on `call_timestamp` for calls. Both the DuckDB `iceberg_scan` path and the PyIceberg Arrow fallback benefit automatically — query-time filters on `publication_month` or `asset_class` prune files via Iceberg's manifest statistics.
- **Alternatives Considered & Why Rejected:**
  - *Day-granularity partitions:* Rejected — too many small files for a small-batch ingestion cadence (a few papers/day).
  - *Asset-class-only:* Rejected — monthly cohort queries are the dominant analyst pattern.
  - *Hive-style user-managed partition columns:* Rejected — Iceberg's hidden partitioning is the whole point; schema-evolve-safe and query-expression-free.
- **Trade-offs & Failure Modes:** Partition count grows with months × asset classes (~12 × 9 ≈ 108/year max). Fine locally; if we migrate to object storage, that's still well under any practical per-prefix throttle. If `publication_month` extraction ever disagrees with `MonthTransform(published_at)`, the partition and the derived column drift silently.

---

## ADR-006: DuckDB `iceberg_scan` with PyIceberg Arrow Fallback
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** Algorithm / Analytics
- **Concept Tags:** `duckdb`, `iceberg`, `offline`, `fallback`
- **Context & Problem:** `/analytics/summary` and `/lakehouse/time-travel` need zero-ETL analytical reads over the Iceberg Parquet layer. DuckDB's `iceberg` extension gives us snapshot-aware column pruning in a single process, but it requires network access to install on first run, which breaks offline dev environments and CI.
- **Decision:** `LakehouseAnalytics._read_polars` ([analytics/duckdb_queries.py:44](analytics/duckdb_queries.py:44)) first tries `iceberg_scan('<metadata_or_location>', version=<snapshot_id>)` with `unsafe_enable_version_guessing = true`, and catches `duckdb.Error` to fall back to `IcebergLakehouse.scan_to_arrow()` → Polars. The fallback reapplies `as_of_date`, `asset_class`, and `publication_month` filters in Polars so semantics match.
- **Alternatives Considered & Why Rejected:**
  - *Require DuckDB extension at startup:* Rejected — makes offline dev painful and CI brittle.
  - *PyIceberg + Polars only:* Rejected — loses DuckDB's SQL ergonomics and partition pruning.
- **Trade-offs & Failure Modes:** The fallback does a full Arrow scan then filters in Polars, so partition pruning benefits are lost. For current volumes this is acceptable; if Iceberg data grows, offline analytics will degrade quietly. The `unsafe_enable_version_guessing` flag is a sharp edge — if someone commits concurrently from a non-Python writer, version resolution could race.

---

## ADR-007: Deterministic SHA-256 Embedding Fallback
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** AI/Pipelines
- **Concept Tags:** `embeddings`, `offline`, `testing`
- **Context & Problem:** Tests, local smoke runs, and CI often lack a valid `OPENAI_API_KEY`. Without a fallback, every call that touches the embedder dies at startup, making the system impossible to exercise without burning real API spend.
- **Decision:** `EmbeddingClient._deterministic_hash_embedding` ([storage/vector_store.py:69](storage/vector_store.py:69)) returns a normalized `embedding_dim`-length vector derived from SHA-256 of the lowercased tokens. Activated when `openai_api_key` is empty or still the `sk-your-...` placeholder. The value is deterministic across runs, so tests are reproducible.
- **Alternatives Considered & Why Rejected:**
  - *Hard-fail without a key:* Rejected — too hostile to contributor DX.
  - *Random noise vectors:* Rejected — non-reproducible tests.
  - *Local sentence-transformers:* Rejected for this phase to keep the dependency surface tight and model-dim configurable.
- **Trade-offs & Failure Modes:** Retrieval quality on fallback vectors is effectively keyword-overlap at best. Any end-to-end test that asserts semantic ranking must either stub the embedder or require a real key. The fallback is a dev crutch, not a product.

---

## ADR-008: APScheduler In-Process Cron for arXiv Polling
- **Date:** 2026-12-09
- **Status:** Accepted
- **Area:** Infra/Deployment
- **Concept Tags:** `scheduling`, `apscheduler`, `single_node`
- **Context & Problem:** The arXiv ingestion workflow needs to run on a recurring schedule (default `0 6 * * *` UTC). The copilot is currently a single-node FastAPI app, so adding a separate scheduler (Airflow, cron on the host, systemd timer) is more operational surface than the problem demands.
- **Decision:** Register a single `CronTrigger.from_crontab(settings.paper_cron_expression)` on `AsyncIOScheduler` inside the FastAPI lifespan ([main.py:199](main.py:199)) and run `run_scheduled_paper_ingestion` directly against the shared `AppContainer`. Shutdown is tied to the lifespan's `finally` branch.
- **Alternatives Considered & Why Rejected:**
  - *Host cron + HTTP POST to `/ingest/papers`:* Rejected — introduces an external moving part and auth handling for what is already an internal invocation.
  - *Celery/Dramatiq worker + beat:* Rejected — a message broker is premature.
- **Trade-offs & Failure Modes:** Running in-process couples ingestion liveness to API liveness: a restarted API drops any mid-flight job (no persistence store configured for APScheduler). If we scale to multiple API replicas, the cron will fire N times unless migrated to a shared job store. Both are acceptable at current scale and called out so they're not surprises later.
