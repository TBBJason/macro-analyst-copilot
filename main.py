from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from analytics.duckdb_queries import LakehouseAnalytics
from config import Settings, get_settings
from ingestion.arxiv_client import ArxivResearchClient
from ingestion.audio_client import AudioCallClient
from pipelines.call_graph import CallGraphPipeline
from pipelines.llm import CopilotAgentRegistry, run_structured_agent
from pipelines.paper_graph import PaperGraphPipeline
from schemas.models import (
    AnalyticalMetricRow,
    AssetClass,
    BriefingQueryRequest,
    BriefingQueryResponse,
    IngestionTriggerResponse,
    SnapshotInfo,
)
from storage.iceberg_catalog import IcebergLakehouse
from storage.vector_store import HybridVectorStore

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """Dependency container wired during FastAPI lifespan."""

    settings: Settings
    lakehouse: IcebergLakehouse
    vector_store: HybridVectorStore
    analytics: LakehouseAnalytics
    arxiv_client: ArxivResearchClient
    audio_client: AudioCallClient
    agents: CopilotAgentRegistry
    paper_pipeline: PaperGraphPipeline
    call_pipeline: CallGraphPipeline
    scheduler: AsyncIOScheduler


class PaperIngestRequest(BaseModel):
    """Optional parameters for triggering the quantitative paper pipeline."""

    query: str | None = None
    max_results: int | None = Field(default=None, ge=1, le=50)
    min_citation_velocity: float | None = Field(default=None, ge=0.0)


class LiveCallRecordRequest(BaseModel):
    """Trigger live sounddevice capture + Deepgram Nova-3 + LangGraph pipeline."""

    title: str = Field(min_length=3, max_length=300)
    duration_seconds: int = Field(default=30, ge=5, le=3600)
    extra_keywords: list[str] = Field(default_factory=list)


class TranscriptIngestRequest(BaseModel):
    """Ingest a pre-transcribed briefing or earnings transcript directly."""

    title: str = Field(min_length=3, max_length=300)
    raw_transcript: str = Field(min_length=20)
    call_timestamp: datetime | None = None


async def run_scheduled_paper_ingestion(
    container: AppContainer,
    *,
    query: str | None = None,
    max_results: int | None = None,
    min_citation_velocity: float | None = None,
) -> IngestionTriggerResponse:
    """Poll arXiv + Semantic Scholar and execute PaperGraphPipeline per paper."""
    candidates = await container.arxiv_client.poll_and_filter(
        query=query,
        max_results=max_results,
        min_citation_velocity=min_citation_velocity,
    )

    published_count = 0
    skipped_count = 0
    failed_count = 0
    snapshot_ids: list[int] = []
    details: list[dict[str, Any]] = []

    for candidate in candidates:
        try:
            final_state = await container.paper_pipeline.run_paper(candidate)
            status = final_state.get("status", "failed")
            if status == "published":
                published_count += 1
                if final_state.get("snapshot_id") is not None:
                    snapshot_ids.append(int(final_state["snapshot_id"]))
            elif status == "skipped":
                skipped_count += 1
            else:
                failed_count += 1
            details.append(
                {
                    "arxiv_id": candidate.arxiv_id,
                    "title": candidate.title,
                    "citation_velocity": candidate.citation_velocity,
                    "status": status,
                    "snapshot_id": final_state.get("snapshot_id"),
                    "chunks_indexed": final_state.get("chunks_indexed", 0),
                    "error": final_state.get("error_message"),
                }
            )
        except Exception as exc:
            logger.exception("Paper pipeline failed for %s", candidate.arxiv_id)
            failed_count += 1
            details.append(
                {
                    "arxiv_id": candidate.arxiv_id,
                    "title": candidate.title,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    overall_status: Literal["completed", "partial", "skipped", "failed"] = "completed"
    if failed_count > 0 and published_count > 0:
        overall_status = "partial"
    elif failed_count > 0 and published_count == 0:
        overall_status = "failed"
    elif published_count == 0 and skipped_count > 0:
        overall_status = "skipped"

    return IngestionTriggerResponse(
        workflow="papers",
        status=overall_status,
        processed_count=len(candidates),
        published_count=published_count,
        skipped_count=skipped_count,
        failed_count=failed_count,
        snapshot_ids=snapshot_ids,
        details=details,
    )


def build_container(settings: Settings | None = None) -> AppContainer:
    """Construct all storage, ingestion, analytics, and LangGraph components."""
    cfg = settings or get_settings()
    lakehouse = IcebergLakehouse(cfg)
    vector_store = HybridVectorStore(cfg)
    analytics = LakehouseAnalytics(lakehouse)
    arxiv_client = ArxivResearchClient(cfg)
    audio_client = AudioCallClient(cfg)
    agents = CopilotAgentRegistry(cfg)
    paper_pipeline = PaperGraphPipeline(
        cfg, arxiv_client, lakehouse, vector_store, agents
    )
    call_pipeline = CallGraphPipeline(
        cfg, audio_client, lakehouse, vector_store, agents
    )
    scheduler = AsyncIOScheduler(timezone="UTC")
    return AppContainer(
        settings=cfg,
        lakehouse=lakehouse,
        vector_store=vector_store,
        analytics=analytics,
        arxiv_client=arxiv_client,
        audio_client=audio_client,
        agents=agents,
        paper_pipeline=paper_pipeline,
        call_pipeline=call_pipeline,
        scheduler=scheduler,
    )


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create and configure the FastAPI application and APScheduler cron job."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_container = container or build_container()
        app.state.container = active_container

        active_container.lakehouse.initialize_tables()
        try:
            active_container.vector_store.initialize_schema()
        except Exception as exc:
            logger.warning(
                "PostgreSQL/pgvector schema init deferred (DB unavailable?): %s",
                exc,
            )

        trigger = CronTrigger.from_crontab(
            active_container.settings.paper_cron_expression, timezone="UTC"
        )
        active_container.scheduler.add_job(
            run_scheduled_paper_ingestion,
            trigger=trigger,
            args=[active_container],
            id="arxiv_research_cron",
            replace_existing=True,
        )
        active_container.scheduler.start()
        logger.info(
            "APScheduler started with paper cron '%s'",
            active_container.settings.paper_cron_expression,
        )
        try:
            yield
        finally:
            active_container.scheduler.shutdown(wait=False)

    app = FastAPI(
        title="Autonomous Quant & Macro Analyst Copilot",
        version="0.1.0",
        description=(
            "End-to-end quant research & macro call copilot backed by LangGraph, "
            "PydanticAI, pgvector HNSW, PyIceberg WAP, DuckDB, and Polars."
        ),
        lifespan=lifespan,
    )

    def get_container() -> AppContainer:
        return app.state.container

    @app.get("/health")
    async def health(ctx: AppContainer = Depends(get_container)) -> dict[str, Any]:
        jobs = [j.id for j in ctx.scheduler.get_jobs()]
        return {
            "status": "ok",
            "environment": ctx.settings.app_env,
            "scheduler_running": ctx.scheduler.running,
            "scheduled_jobs": jobs,
        }

    @app.post("/ingest/papers", response_model=IngestionTriggerResponse)
    async def trigger_paper_ingestion(
        payload: PaperIngestRequest | None = None,
        ctx: AppContainer = Depends(get_container),
    ) -> IngestionTriggerResponse:
        req = payload or PaperIngestRequest()
        return await run_scheduled_paper_ingestion(
            ctx,
            query=req.query,
            max_results=req.max_results,
            min_citation_velocity=req.min_citation_velocity,
        )

    @app.post("/ingest/calls/upload", response_model=IngestionTriggerResponse)
    async def upload_call_audio(
        title: str = Form(...),
        extra_keywords: str = Form(default=""),
        file: UploadFile = File(...),
        ctx: AppContainer = Depends(get_container),
    ) -> IngestionTriggerResponse:
        call_id = f"call-{uuid.uuid4().hex[:12]}"
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        dest = ctx.settings.data_dir / "audio" / f"{call_id}{suffix}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(await file.read())

        kw_list = [k.strip() for k in extra_keywords.split(",") if k.strip()]
        final_state = await ctx.call_pipeline.run_call(
            call_id=call_id,
            title=title,
            audio_path=dest,
            extra_keywords=kw_list,
        )
        return _call_state_to_response(call_id, final_state)

    @app.post("/ingest/calls/record", response_model=IngestionTriggerResponse)
    async def record_live_call(
        payload: LiveCallRecordRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> IngestionTriggerResponse:
        call_id = f"live-{uuid.uuid4().hex[:12]}"
        audio_path = await ctx.audio_client.capture_live_call(
            call_id=call_id,
            duration_seconds=payload.duration_seconds,
        )
        final_state = await ctx.call_pipeline.run_call(
            call_id=call_id,
            title=payload.title,
            audio_path=audio_path,
            extra_keywords=payload.extra_keywords,
        )
        return _call_state_to_response(call_id, final_state)

    @app.post("/ingest/calls/transcript", response_model=IngestionTriggerResponse)
    async def ingest_call_transcript(
        payload: TranscriptIngestRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> IngestionTriggerResponse:
        call_id = f"tx-{uuid.uuid4().hex[:12]}"
        final_state = await ctx.call_pipeline.run_call(
            call_id=call_id,
            title=payload.title,
            call_timestamp=payload.call_timestamp or datetime.now(timezone.utc),
            raw_transcript=payload.raw_transcript,
        )
        return _call_state_to_response(call_id, final_state)

    @app.post("/briefings/query", response_model=BriefingQueryResponse)
    async def query_briefing(
        payload: BriefingQueryRequest,
        ctx: AppContainer = Depends(get_container),
    ) -> BriefingQueryResponse:
        citations, retrieval_ms = await ctx.vector_store.semantic_search(
            query=payload.query,
            top_k=payload.top_k,
            asset_class=payload.asset_class,
            doc_type=payload.doc_type,
            as_of_date=payload.as_of_date,
        )

        analytical_rows, analytics_ms = ctx.analytics.query_partitioned_summary(
            asset_class=payload.asset_class,
            papers_snapshot_id=payload.snapshot_id,
            calls_snapshot_id=payload.snapshot_id,
            as_of_date=payload.as_of_date,
        )

        citation_context = "\n\n".join(
            f"[{c.doc_type.upper()}:{c.doc_id} | {c.title} | sim={c.similarity:.3f} | {c.published_at.date()}]\n{c.excerpt}"
            for c in citations
        ) or "No matching semantic vector citations found."

        analytics_context = "\n".join(
            f"- {r.publication_month} | {r.asset_class}: papers={r.paper_count}, "
            f"avg_sharpe={r.avg_sharpe_ratio}, calls={r.call_count}, "
            f"avg_macro_sentiment={r.avg_macro_sentiment}"
            for r in analytical_rows[:20]
        ) or "No Iceberg analytical aggregates available."

        prompt = (
            f"Analyst Question:\n{payload.query}\n\n"
            f"Semantic RAG Citations (pgvector HNSW):\n{citation_context}\n\n"
            f"Lakehouse Quantitative Aggregates (DuckDB + Polars over Iceberg):\n{analytics_context}"
        )
        synthesis = await run_structured_agent(ctx.agents.briefing_synthesizer, prompt)

        return BriefingQueryResponse(
            query=payload.query,
            executive_answer=synthesis.executive_answer,
            quantitative_takeaways=synthesis.quantitative_takeaways,
            risk_considerations=synthesis.risk_considerations,
            confidence_level=synthesis.confidence_level,
            retrieval_latency_ms=retrieval_ms,
            analytics_latency_ms=analytics_ms,
            citations=citations,
            analytical_breakdown=analytical_rows,
            snapshot_context={
                "snapshot_id": payload.snapshot_id,
                "as_of_date": payload.as_of_date.isoformat()
                if payload.as_of_date
                else None,
            },
        )

    @app.get("/lakehouse/snapshots", response_model=list[SnapshotInfo])
    async def get_snapshots(
        table: Literal["papers", "calls", "papers_staging", "calls_staging"] = Query(
            default="papers"
        ),
        ctx: AppContainer = Depends(get_container),
    ) -> list[SnapshotInfo]:
        return ctx.lakehouse.list_snapshots(table)

    @app.get("/lakehouse/time-travel")
    async def time_travel_query(
        table: Literal["papers", "calls"] = Query(default="papers"),
        snapshot_id: int | None = Query(default=None),
        as_of_date: datetime | None = Query(default=None),
        asset_class: AssetClass | None = Query(default=None),
        publication_month: str | None = Query(default=None),
        ctx: AppContainer = Depends(get_container),
    ) -> dict[str, Any]:
        if snapshot_id is not None:
            known_ids = {s.snapshot_id for s in ctx.lakehouse.list_snapshots(table)}
            if snapshot_id not in known_ids:
                raise HTTPException(
                    status_code=404,
                    detail=f"Snapshot {snapshot_id} not found on table '{table}'.",
                )
        if table == "papers":
            rows = ctx.analytics.time_travel_papers(
                snapshot_id=snapshot_id,
                as_of_date=as_of_date,
                asset_class=asset_class,
                publication_month=publication_month,
            )
        else:
            rows = ctx.analytics.time_travel_calls(
                snapshot_id=snapshot_id,
                as_of_date=as_of_date,
                asset_class=asset_class,
                publication_month=publication_month,
            )
        return {
            "table": table,
            "snapshot_id": snapshot_id,
            "as_of_date": as_of_date.isoformat() if as_of_date else None,
            "row_count": len(rows),
            "rows": rows,
        }

    @app.get("/analytics/summary", response_model=list[AnalyticalMetricRow])
    async def analytics_summary(
        asset_class: AssetClass | None = Query(default=None),
        publication_month: str | None = Query(default=None),
        as_of_date: datetime | None = Query(default=None),
        ctx: AppContainer = Depends(get_container),
    ) -> list[AnalyticalMetricRow]:
        rows, _ = ctx.analytics.query_partitioned_summary(
            asset_class=asset_class,
            publication_month=publication_month,
            as_of_date=as_of_date,
        )
        return rows

    return app


def _call_state_to_response(
    call_id: str, final_state: dict[str, Any]
) -> IngestionTriggerResponse:
    status = final_state.get("status", "failed")
    snap_id = final_state.get("snapshot_id")
    return IngestionTriggerResponse(
        workflow="calls",
        status="completed" if status == "published" else status,
        processed_count=1,
        published_count=1 if status == "published" else 0,
        skipped_count=1 if status == "skipped" else 0,
        failed_count=1 if status == "failed" else 0,
        snapshot_ids=[int(snap_id)] if snap_id is not None else [],
        details=[
            {
                "call_id": call_id,
                "status": status,
                "snapshot_id": snap_id,
                "chunks_indexed": final_state.get("chunks_indexed", 0),
                "error": final_state.get("error_message"),
            }
        ],
    )


app = create_app()

if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "main:app",
        host=cfg.app_host,
        port=cfg.app_port,
        reload=cfg.app_env == "development",
    )
