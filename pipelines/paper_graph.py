from __future__ import annotations

import logging
import math
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from config import Settings
from ingestion.arxiv_client import ArxivCandidate, ArxivResearchClient
from pipelines.llm import CopilotAgentRegistry, run_structured_agent
from schemas.models import (
    PaperEmpiricalExtraction,
    PaperMethodologyExtraction,
    PaperRecord,
    PaperScreeningResult,
    PaperSummary,
    WAPAuditResult,
)
from storage.iceberg_catalog import IcebergLakehouse
from storage.vector_store import HybridVectorStore

logger = logging.getLogger(__name__)


class PaperGraphState(TypedDict, total=False):
    """LangGraph state for screening, parsing, parallel extraction, and WAP publishing."""

    candidate: ArxivCandidate
    markdown_content: str
    screening: PaperScreeningResult | None
    methodology: PaperMethodologyExtraction | None
    empirical: PaperEmpiricalExtraction | None
    summary: PaperSummary | None
    validation_errors: list[str]
    retry_count: int
    max_retries: int
    status: Literal["pending", "skipped", "validated", "published", "failed"]
    snapshot_id: int | None
    audit_result: WAPAuditResult | None
    chunks_indexed: int
    error_message: str | None


def validate_paper_summary(summary: PaperSummary) -> list[str]:
    """Run deterministic numerical and domain sanity checks against LLM hallucinations."""
    errors: list[str] = []
    bm = summary.backtest_metrics

    for name, val in (
        ("sharpe_ratio", bm.sharpe_ratio),
        ("annualized_return_pct", bm.annualized_return_pct),
        ("max_drawdown_pct", bm.max_drawdown_pct),
        ("annualized_alpha_pct", bm.annualized_alpha_pct),
        ("t_statistic", bm.t_statistic),
    ):
        if val is not None and (math.isnan(val) or math.isinf(val)):
            errors.append(f"{name} must be a finite number.")

    if bm.max_drawdown_pct is not None and bm.max_drawdown_pct > 0.0:
        errors.append("max_drawdown_pct must be <= 0.0.")

    if (
        bm.sharpe_ratio is not None
        and bm.sharpe_ratio > 6.0
        and bm.transaction_cost_bps in (None, 0.0)
    ):
        errors.append(
            f"Suspicious Sharpe ratio ({bm.sharpe_ratio}) without transaction_cost_bps."
        )

    if (
        bm.sharpe_ratio is not None
        and bm.t_statistic is not None
        and bm.sharpe_ratio != 0
        and (bm.sharpe_ratio * bm.t_statistic < 0)
    ):
        errors.append(
            "Sign mismatch between sharpe_ratio and t_statistic; re-verify extraction."
        )

    return errors


class PaperGraphPipeline:
    """LangGraph + PydanticAI pipeline for autonomous arXiv quant research ingestion."""

    def __init__(
        self,
        settings: Settings,
        arxiv_client: ArxivResearchClient,
        lakehouse: IcebergLakehouse,
        vector_store: HybridVectorStore,
        agents: CopilotAgentRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.arxiv_client = arxiv_client
        self.lakehouse = lakehouse
        self.vector_store = vector_store
        self.agents = agents or CopilotAgentRegistry(settings)
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(PaperGraphState)

        builder.add_node("screen_relevance", self._screen_relevance)
        builder.add_node("skip_paper", self._skip_paper)
        builder.add_node("parse_pdf", self._parse_pdf)
        builder.add_node("extract_methodology", self._extract_methodology)
        builder.add_node("extract_empirical_risk", self._extract_empirical_risk)
        builder.add_node("merge_and_validate", self._merge_and_validate)
        builder.add_node("retry_prepare", self._retry_prepare)
        builder.add_node("fail_paper", self._fail_paper)
        builder.add_node("wap_publish", self._wap_publish)
        builder.add_node("index_vector_store", self._index_vector_store)

        builder.add_edge(START, "screen_relevance")
        builder.add_conditional_edges(
            "screen_relevance",
            self._route_after_screening,
            {
                "skip": "skip_paper",
                "proceed": "parse_pdf",
            },
        )
        builder.add_edge("skip_paper", END)

        # Parallel fan-out from Docling markdown parsing to two PydanticAI extractors
        builder.add_edge("parse_pdf", "extract_methodology")
        builder.add_edge("parse_pdf", "extract_empirical_risk")

        # Fan-in to deterministic validation gate
        builder.add_edge("extract_methodology", "merge_and_validate")
        builder.add_edge("extract_empirical_risk", "merge_and_validate")

        builder.add_conditional_edges(
            "merge_and_validate",
            self._route_after_validation,
            {
                "retry": "retry_prepare",
                "fail": "fail_paper",
                "publish": "wap_publish",
            },
        )
        builder.add_edge("retry_prepare", "extract_methodology")
        builder.add_edge("retry_prepare", "extract_empirical_risk")
        builder.add_edge("fail_paper", END)
        builder.add_edge("wap_publish", "index_vector_store")
        builder.add_edge("index_vector_store", END)

        return builder.compile()

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    async def _screen_relevance(self, state: PaperGraphState) -> dict[str, Any]:
        c = state["candidate"]
        prompt = (
            f"Title: {c.title}\n"
            f"Categories: {', '.join(c.categories)}\n"
            f"Citations: {c.citation_count} (velocity={c.citation_velocity}/yr)\n"
            f"Abstract:\n{c.abstract}"
        )
        screening = await run_structured_agent(self.agents.paper_screener, prompt)
        return {"screening": screening}

    @staticmethod
    def _route_after_screening(state: PaperGraphState) -> str:
        screening = state.get("screening")
        if screening and screening.is_relevant and screening.is_empirical:
            return "proceed"
        return "skip"

    async def _skip_paper(self, state: PaperGraphState) -> dict[str, Any]:
        screening = state.get("screening")
        reason = screening.rationale if screening else "Filtered by relevance gate."
        logger.info("Skipping paper %s: %s", state["candidate"].arxiv_id, reason)
        return {"status": "skipped", "error_message": reason}

    async def _parse_pdf(self, state: PaperGraphState) -> dict[str, Any]:
        if state.get("markdown_content"):
            return {"markdown_content": state["markdown_content"]}
        markdown = await self.arxiv_client.download_and_parse_pdf(state["candidate"])
        return {"markdown_content": markdown}

    async def _extract_methodology(self, state: PaperGraphState) -> dict[str, Any]:
        c = state["candidate"]
        md = state["markdown_content"][:28000]
        retry_notes = ""
        if state.get("validation_errors"):
            retry_notes = (
                "\nPrevious validation errors to fix:\n- "
                + "\n- ".join(state["validation_errors"])
            )
        prompt = (
            f"Title: {c.title}\n"
            f"Abstract: {c.abstract}\n"
            f"{retry_notes}\n\n"
            f"Paper Markdown (Docling):\n{md}"
        )
        methodology = await run_structured_agent(
            self.agents.paper_methodology, prompt
        )
        return {"methodology": methodology}

    async def _extract_empirical_risk(self, state: PaperGraphState) -> dict[str, Any]:
        c = state["candidate"]
        md = state["markdown_content"][:28000]
        retry_notes = ""
        if state.get("validation_errors"):
            retry_notes = (
                "\nPrevious validation errors to fix:\n- "
                + "\n- ".join(state["validation_errors"])
            )
        prompt = (
            f"Title: {c.title}\n"
            f"Abstract: {c.abstract}\n"
            f"{retry_notes}\n\n"
            f"Paper Markdown (Docling):\n{md}"
        )
        empirical = await run_structured_agent(self.agents.paper_empirical, prompt)
        return {"empirical": empirical}

    async def _merge_and_validate(self, state: PaperGraphState) -> dict[str, Any]:
        c = state["candidate"]
        meth = state.get("methodology")
        emp = state.get("empirical")
        if meth is None or emp is None:
            return {
                "validation_errors": ["Missing parallel extraction branch output."],
            }

        summary = PaperSummary(
            arxiv_id=c.arxiv_id,
            title=c.title,
            authors=c.authors,
            published_at=c.published_at,
            publication_month=c.published_at.strftime("%Y-%m"),
            asset_class=meth.asset_class,
            citation_count=c.citation_count,
            citation_velocity=c.citation_velocity,
            core_hypothesis=meth.core_hypothesis,
            mathematical_assumptions=meth.mathematical_assumptions,
            backtest_metrics=emp.backtest_metrics,
            dataset_details=meth.dataset_details,
            tail_risk_flags=emp.tail_risk_flags,
            key_tickers_or_factors=meth.key_tickers_or_factors,
            alpha_decay_or_capacity_notes=emp.alpha_decay_or_capacity_notes,
        )
        errors = validate_paper_summary(summary)
        return {
            "summary": summary,
            "validation_errors": errors,
            "status": "validated" if not errors else "pending",
        }

    @staticmethod
    def _route_after_validation(state: PaperGraphState) -> str:
        errors = state.get("validation_errors") or []
        if not errors:
            return "publish"
        if state.get("retry_count", 0) < state.get("max_retries", 2):
            return "retry"
        return "fail"

    async def _retry_prepare(self, state: PaperGraphState) -> dict[str, Any]:
        return {"retry_count": state.get("retry_count", 0) + 1}

    async def _fail_paper(self, state: PaperGraphState) -> dict[str, Any]:
        errs = "; ".join(state.get("validation_errors") or ["Unknown failure"])
        return {"status": "failed", "error_message": errs}

    async def _wap_publish(self, state: PaperGraphState) -> dict[str, Any]:
        summary = state["summary"]
        assert summary is not None
        candidate = state["candidate"]
        record = PaperRecord(
            paper_id=f"arxiv:{summary.arxiv_id}",
            summary=summary,
            markdown_content=state["markdown_content"],
            pdf_uri=str(candidate.local_pdf_path) if candidate.local_pdf_path else candidate.pdf_url,
        )
        snapshot_id, audit_result = self.lakehouse.wap_publish_papers([record])
        return {
            "snapshot_id": snapshot_id,
            "audit_result": audit_result,
            "status": "published",
        }

    async def _index_vector_store(self, state: PaperGraphState) -> dict[str, Any]:
        summary = state["summary"]
        assert summary is not None
        doc_text = (
            f"# {summary.title}\n\n"
            f"## Core Hypothesis\n{summary.core_hypothesis}\n\n"
            f"## Assumptions\n" + "\n".join(f"- {a}" for a in summary.mathematical_assumptions) + "\n\n"
            f"## Full Paper Markdown\n{state['markdown_content']}"
        )
        chunks_indexed = await self.vector_store.upsert_document(
            doc_id=f"arxiv:{summary.arxiv_id}",
            doc_type="paper",
            title=summary.title,
            asset_class=summary.asset_class,
            published_at=summary.published_at,
            full_text=doc_text,
            metadata={
                "arxiv_id": summary.arxiv_id,
                "sharpe_ratio": summary.backtest_metrics.sharpe_ratio,
                "snapshot_id": state.get("snapshot_id"),
            },
        )
        return {"chunks_indexed": chunks_indexed}

    # ------------------------------------------------------------------
    # Public Execution Entrypoint
    # ------------------------------------------------------------------

    async def run_paper(
        self,
        candidate: ArxivCandidate,
        *,
        markdown_content: str = "",
        max_retries: int = 2,
    ) -> PaperGraphState:
        """Execute the LangGraph pipeline for a single arXiv paper."""
        initial_state: PaperGraphState = {
            "candidate": candidate,
            "markdown_content": markdown_content,
            "screening": None,
            "methodology": None,
            "empirical": None,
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
