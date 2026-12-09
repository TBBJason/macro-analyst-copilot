from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from config import Settings
from ingestion.audio_client import AudioCallClient
from pipelines.llm import CopilotAgentRegistry, run_structured_agent
from schemas.models import (
    CallClassificationResult,
    CallMacroGuidanceExtraction,
    CallMetricsActionsExtraction,
    CallRecord,
    CallSummary,
    SpeakerTurn,
    WAPAuditResult,
)
from storage.iceberg_catalog import IcebergLakehouse
from storage.vector_store import HybridVectorStore

logger = logging.getLogger(__name__)


class CallGraphState(TypedDict, total=False):
    """LangGraph state for call transcription, parallel extraction, and WAP publishing."""

    call_id: str
    title: str
    call_timestamp: datetime
    audio_path: Path | None
    extra_keywords: list[str]
    speaker_turns: list[SpeakerTurn]
    raw_transcript: str
    classification: CallClassificationResult | None
    macro_guidance: CallMacroGuidanceExtraction | None
    metrics_actions: CallMetricsActionsExtraction | None
    summary: CallSummary | None
    validation_errors: list[str]
    retry_count: int
    max_retries: int
    status: Literal["pending", "skipped", "validated", "published", "failed"]
    snapshot_id: int | None
    audit_result: WAPAuditResult | None
    chunks_indexed: int
    error_message: str | None


def validate_call_summary(summary: CallSummary) -> list[str]:
    """Deterministic checks on sentiment bounds and numerical financial metrics."""
    errors: list[str] = []
    if not (-1.0 <= summary.macro_sentiment_score <= 1.0) or math.isnan(
        summary.macro_sentiment_score
    ):
        errors.append("macro_sentiment_score must be within [-1.0, 1.0].")

    if not (-1.0 <= summary.executive_vs_analyst_divergence <= 1.0) or math.isnan(
        summary.executive_vs_analyst_divergence
    ):
        errors.append("executive_vs_analyst_divergence must be within [-1.0, 1.0].")

    for metric in summary.key_financial_metrics:
        if math.isnan(metric.value) or math.isinf(metric.value):
            errors.append(
                f"Financial metric '{metric.metric_name}' has non-finite value."
            )

    if not summary.action_items:
        errors.append("At least one desk action item is required.")

    return errors


class CallGraphPipeline:
    """LangGraph + PydanticAI pipeline for financial call transcription and extraction."""

    def __init__(
        self,
        settings: Settings,
        audio_client: AudioCallClient,
        lakehouse: IcebergLakehouse,
        vector_store: HybridVectorStore,
        agents: CopilotAgentRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.audio_client = audio_client
        self.lakehouse = lakehouse
        self.vector_store = vector_store
        self.agents = agents or CopilotAgentRegistry(settings)
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(CallGraphState)

        builder.add_node("transcribe_audio", self._transcribe_audio)
        builder.add_node("classify_call", self._classify_call)
        builder.add_node("skip_call", self._skip_call)
        builder.add_node("fanout_dispatch", self._fanout_dispatch)
        builder.add_node("extract_macro_guidance", self._extract_macro_guidance)
        builder.add_node("extract_metrics_actions", self._extract_metrics_actions)
        builder.add_node("merge_and_validate", self._merge_and_validate)
        builder.add_node("retry_prepare", self._retry_prepare)
        builder.add_node("fail_call", self._fail_call)
        builder.add_node("wap_publish", self._wap_publish)
        builder.add_node("index_vector_store", self._index_vector_store)

        builder.add_edge(START, "transcribe_audio")
        builder.add_edge("transcribe_audio", "classify_call")
        builder.add_conditional_edges(
            "classify_call",
            self._route_after_classification,
            {
                "skip": "skip_call",
                "proceed": "fanout_dispatch",
            },
        )
        builder.add_edge("skip_call", END)

        # Parallel fan-out
        builder.add_edge("fanout_dispatch", "extract_macro_guidance")
        builder.add_edge("fanout_dispatch", "extract_metrics_actions")

        # Fan-in
        builder.add_edge("extract_macro_guidance", "merge_and_validate")
        builder.add_edge("extract_metrics_actions", "merge_and_validate")

        builder.add_conditional_edges(
            "merge_and_validate",
            self._route_after_validation,
            {
                "retry": "retry_prepare",
                "fail": "fail_call",
                "publish": "wap_publish",
            },
        )
        builder.add_edge("retry_prepare", "extract_macro_guidance")
        builder.add_edge("retry_prepare", "extract_metrics_actions")
        builder.add_edge("fail_call", END)
        builder.add_edge("wap_publish", "index_vector_store")
        builder.add_edge("index_vector_store", END)

        return builder.compile()

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    async def _transcribe_audio(self, state: CallGraphState) -> dict[str, Any]:
        if state.get("raw_transcript"):
            return {
                "raw_transcript": state["raw_transcript"],
                "speaker_turns": state.get("speaker_turns") or [],
            }
        audio_path = state.get("audio_path")
        if audio_path is None:
            raise ValueError("Either raw_transcript or audio_path must be provided.")
        turns, transcript = await self.audio_client.transcribe_file(
            audio_path, extra_keywords=state.get("extra_keywords")
        )
        return {"speaker_turns": turns, "raw_transcript": transcript}

    async def _classify_call(self, state: CallGraphState) -> dict[str, Any]:
        transcript_head = state["raw_transcript"][:8000]
        prompt = f"Call Title: {state['title']}\n\nTranscript Preview:\n{transcript_head}"
        classification = await run_structured_agent(
            self.agents.call_classifier, prompt
        )
        return {"classification": classification}

    @staticmethod
    def _route_after_classification(state: CallGraphState) -> str:
        cls = state.get("classification")
        if cls and cls.is_relevant_financial_call:
            return "proceed"
        return "skip"

    async def _skip_call(self, state: CallGraphState) -> dict[str, Any]:
        cls = state.get("classification")
        reason = cls.rationale if cls else "Non-financial audio content."
        logger.info("Skipping call %s: %s", state["call_id"], reason)
        return {"status": "skipped", "error_message": reason}

    async def _fanout_dispatch(self, state: CallGraphState) -> dict[str, Any]:
        return {}

    async def _extract_macro_guidance(self, state: CallGraphState) -> dict[str, Any]:
        retry_notes = ""
        if state.get("validation_errors"):
            retry_notes = (
                "\nValidation errors to correct:\n- "
                + "\n- ".join(state["validation_errors"])
            )
        prompt = (
            f"Title: {state['title']}\n"
            f"Call Type: {state['classification'].call_type.value}\n"  # type: ignore[union-attr]
            f"{retry_notes}\n\n"
            f"Diarized Transcript:\n{state['raw_transcript'][:30000]}"
        )
        macro_guidance = await run_structured_agent(
            self.agents.call_macro_guidance, prompt
        )
        return {"macro_guidance": macro_guidance}

    async def _extract_metrics_actions(self, state: CallGraphState) -> dict[str, Any]:
        retry_notes = ""
        if state.get("validation_errors"):
            retry_notes = (
                "\nValidation errors to correct:\n- "
                + "\n- ".join(state["validation_errors"])
            )
        prompt = (
            f"Title: {state['title']}\n"
            f"Call Type: {state['classification'].call_type.value}\n"  # type: ignore[union-attr]
            f"{retry_notes}\n\n"
            f"Diarized Transcript:\n{state['raw_transcript'][:30000]}"
        )
        metrics_actions = await run_structured_agent(
            self.agents.call_metrics_actions, prompt
        )
        return {"metrics_actions": metrics_actions}

    async def _merge_and_validate(self, state: CallGraphState) -> dict[str, Any]:
        cls = state.get("classification")
        mg = state.get("macro_guidance")
        ma = state.get("metrics_actions")
        if cls is None or mg is None or ma is None:
            return {
                "validation_errors": ["Missing parallel call extraction output."]
            }

        ts = state["call_timestamp"]
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        summary = CallSummary(
            call_id=state["call_id"],
            title=state["title"],
            call_type=cls.call_type,
            asset_class=cls.asset_class,
            call_timestamp=ts,
            publication_month=ts.strftime("%Y-%m"),
            macro_sentiment_score=mg.macro_sentiment_score,
            executive_vs_analyst_divergence=mg.executive_vs_analyst_divergence,
            executive_summary=mg.executive_summary,
            guidance_shifts=mg.guidance_shifts,
            key_financial_metrics=ma.key_financial_metrics,
            tickers_mentioned=ma.tickers_mentioned,
            action_items=ma.action_items,
        )
        errors = validate_call_summary(summary)
        return {
            "summary": summary,
            "validation_errors": errors,
            "status": "validated" if not errors else "pending",
        }

    @staticmethod
    def _route_after_validation(state: CallGraphState) -> str:
        errors = state.get("validation_errors") or []
        if not errors:
            return "publish"
        if state.get("retry_count", 0) < state.get("max_retries", 2):
            return "retry"
        return "fail"

    async def _retry_prepare(self, state: CallGraphState) -> dict[str, Any]:
        return {"retry_count": state.get("retry_count", 0) + 1}

    async def _fail_call(self, state: CallGraphState) -> dict[str, Any]:
        errs = "; ".join(state.get("validation_errors") or ["Unknown failure"])
        return {"status": "failed", "error_message": errs}

    async def _wap_publish(self, state: CallGraphState) -> dict[str, Any]:
        summary = state["summary"]
        assert summary is not None
        record = CallRecord(
            call_id=summary.call_id,
            summary=summary,
            speaker_turns=state.get("speaker_turns") or [],
            raw_transcript=state["raw_transcript"],
            audio_uri=str(state["audio_path"]) if state.get("audio_path") else None,
        )
        snapshot_id, audit_result = self.lakehouse.wap_publish_calls([record])
        return {
            "snapshot_id": snapshot_id,
            "audit_result": audit_result,
            "status": "published",
        }

    async def _index_vector_store(self, state: CallGraphState) -> dict[str, Any]:
        summary = state["summary"]
        assert summary is not None
        doc_text = (
            f"# {summary.title} ({summary.call_type.value})\n\n"
            f"## Executive Summary\n{summary.executive_summary}\n\n"
            f"## Action Items\n" + "\n".join(f"- {a}" for a in summary.action_items) + "\n\n"
            f"## Transcript\n{state['raw_transcript']}"
        )
        chunks_indexed = await self.vector_store.upsert_document(
            doc_id=f"call:{summary.call_id}",
            doc_type="call",
            title=summary.title,
            asset_class=summary.asset_class,
            published_at=summary.call_timestamp,
            full_text=doc_text,
            metadata={
                "call_type": summary.call_type.value,
                "macro_sentiment_score": summary.macro_sentiment_score,
                "snapshot_id": state.get("snapshot_id"),
            },
        )
        return {"chunks_indexed": chunks_indexed}

    # ------------------------------------------------------------------
    # Public Execution Entrypoint
    # ------------------------------------------------------------------

    async def run_call(
        self,
        *,
        call_id: str,
        title: str,
        call_timestamp: datetime | None = None,
        audio_path: Path | None = None,
        raw_transcript: str = "",
        speaker_turns: list[SpeakerTurn] | None = None,
        extra_keywords: list[str] | None = None,
        max_retries: int = 2,
    ) -> CallGraphState:
        """Execute the LangGraph pipeline for an audio recording or transcript."""
        initial_state: CallGraphState = {
            "call_id": call_id,
            "title": title,
            "call_timestamp": call_timestamp or datetime.now(timezone.utc),
            "audio_path": audio_path,
            "extra_keywords": extra_keywords or [],
            "speaker_turns": speaker_turns or [],
            "raw_transcript": raw_transcript,
            "classification": None,
            "macro_guidance": None,
            "metrics_actions": None,
            "summary": None,
            "validation_errors": [],
            "retry_count": 0,
            "max_retries": max_retries,
            "status": "pending",
            "snapshot_id": None,
            "audit_result": None,
            "chunks_indexed": 0,
            "error_message": None,
        }
        return await self.graph.ainvoke(initial_state)
