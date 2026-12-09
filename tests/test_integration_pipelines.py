"""Integration tests for LangGraph paper and call pipelines.

Covers ADR-003: parallel fan-out, bounded retry (max 2), skip routing, and
end-to-end WAP + vector indexing orchestration. PydanticAI agents, the arXiv
client, and the vector store are all stubbed — the graph itself is real.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("pydantic_ai")
pytest.importorskip("pyiceberg")

from ingestion.arxiv_client import ArxivCandidate
from pipelines import call_graph as call_graph_module
from pipelines import paper_graph as paper_graph_module
from pipelines.call_graph import CallGraphPipeline
from pipelines.paper_graph import PaperGraphPipeline
from schemas.models import (
    AssetClass,
    BacktestMetrics,
    CallClassificationResult,
    CallMacroGuidanceExtraction,
    CallMetricsActionsExtraction,
    CallType,
    DatasetDetails,
    PaperEmpiricalExtraction,
    PaperMethodologyExtraction,
    PaperScreeningResult,
)
from storage.iceberg_catalog import IcebergLakehouse


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


@dataclass
class _ScriptedCall:
    """One scripted return value for a named agent slot."""

    value: Any


class StubAgentRegistry:
    """Duck-typed stand-in for CopilotAgentRegistry; attribute == agent key."""

    def __init__(self) -> None:
        self.paper_screener = "paper_screener"
        self.paper_methodology = "paper_methodology"
        self.paper_empirical = "paper_empirical"
        self.call_classifier = "call_classifier"
        self.call_macro_guidance = "call_macro_guidance"
        self.call_metrics_actions = "call_metrics_actions"
        self.briefing_synthesizer = "briefing_synthesizer"


class ScriptedRunner:
    """Pops the next scripted response for each agent key as the graph calls it."""

    def __init__(self, scripts: dict[str, list[Any]]) -> None:
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls: dict[str, int] = {k: 0 for k in scripts}

    async def __call__(self, agent_key: str, prompt: str) -> Any:
        self.calls[agent_key] = self.calls.get(agent_key, 0) + 1
        queue = self.scripts.get(agent_key)
        if not queue:
            raise AssertionError(
                f"No scripted response for agent '{agent_key}' "
                f"(call #{self.calls[agent_key]})"
            )
        return queue.pop(0)


class StubArxivClient:
    """Returns a canned markdown body without touching the network or Docling."""

    def __init__(self, markdown: str = "# Paper body\n\nContent.") -> None:
        self.markdown = markdown
        self.calls = 0

    async def download_and_parse_pdf(self, candidate: ArxivCandidate) -> str:
        self.calls += 1
        return self.markdown


class StubVectorStore:
    """Captures upsert_document invocations; no Postgres required."""

    def __init__(self) -> None:
        self.upserts: list[dict[str, Any]] = []

    async def upsert_document(
        self,
        *,
        doc_id: str,
        doc_type: str,
        title: str,
        asset_class: AssetClass,
        published_at: datetime,
        full_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        self.upserts.append(
            {
                "doc_id": doc_id,
                "doc_type": doc_type,
                "title": title,
                "asset_class": asset_class,
                "published_at": published_at,
                "chunks": max(1, len(full_text) // 1000),
                "metadata": metadata or {},
            }
        )
        return self.upserts[-1]["chunks"]


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _candidate() -> ArxivCandidate:
    return ArxivCandidate(
        arxiv_id="2503.01234",
        title="Regime-Switching Momentum Alpha",
        abstract="Studies conditional momentum under volatility regimes.",
        authors=["Jane Doe", "Jamie Roe"],
        published_at=datetime(2025, 3, 10, tzinfo=timezone.utc),
        pdf_url="https://arxiv.org/pdf/2503.01234.pdf",
        categories=["q-fin.PM"],
        citation_count=10,
        citation_velocity=10.0,
    )


def _good_methodology() -> PaperMethodologyExtraction:
    return PaperMethodologyExtraction(
        asset_class=AssetClass.EQUITIES,
        core_hypothesis="Momentum signals strengthen in low-volatility regimes.",
        mathematical_assumptions=["Returns follow a 2-state Markov switching model."],
        dataset_details=DatasetDetails(
            universe="CRSP US Equities 1990-2024",
            frequency="daily",
            sample_start_year=1990,
            sample_end_year=2024,
        ),
        key_tickers_or_factors=["MOM", "VOL"],
    )


def _good_empirical() -> PaperEmpiricalExtraction:
    return PaperEmpiricalExtraction(
        backtest_metrics=BacktestMetrics(
            sharpe_ratio=1.4,
            annualized_return_pct=12.0,
            max_drawdown_pct=-15.0,
            t_statistic=3.2,
            transaction_cost_bps=5.0,
        ),
        tail_risk_flags=[],
        alpha_decay_or_capacity_notes="Capacity estimated under $500M per side.",
    )


def _bad_empirical() -> PaperEmpiricalExtraction:
    """Trips the sign-mismatch rule between Sharpe and t-statistic."""
    return PaperEmpiricalExtraction(
        backtest_metrics=BacktestMetrics(
            sharpe_ratio=1.4,
            t_statistic=-2.0,
            transaction_cost_bps=5.0,
        ),
    )


def _build_paper_pipeline(
    isolated_settings,
    *,
    scripts: dict[str, list[Any]],
) -> tuple[PaperGraphPipeline, StubVectorStore, ScriptedRunner]:
    lake = IcebergLakehouse(isolated_settings)
    vector = StubVectorStore()
    arxiv = StubArxivClient()
    agents = StubAgentRegistry()
    runner = ScriptedRunner(scripts)
    pipeline = PaperGraphPipeline(
        isolated_settings, arxiv, lake, vector, agents  # type: ignore[arg-type]
    )
    paper_graph_module.run_structured_agent = runner  # type: ignore[assignment]
    return pipeline, vector, runner


# ---------------------------------------------------------------------------
# Paper pipeline tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_paper_pipeline_happy_path_publishes_and_indexes(
    isolated_settings, monkeypatch
) -> None:
    monkeypatch.setattr(paper_graph_module, "run_structured_agent", None)
    pipeline, vector, runner = _build_paper_pipeline(
        isolated_settings,
        scripts={
            "paper_screener": [
                PaperScreeningResult(
                    is_relevant=True,
                    is_empirical=True,
                    asset_class=AssetClass.EQUITIES,
                    rationale="Empirical momentum study with explicit backtest.",
                )
            ],
            "paper_methodology": [_good_methodology()],
            "paper_empirical": [_good_empirical()],
        },
    )

    final_state = await pipeline.run_paper(_candidate())

    assert final_state["status"] == "published"
    assert final_state["snapshot_id"] is not None
    assert final_state["validation_errors"] == []
    assert final_state["chunks_indexed"] >= 1
    assert len(vector.upserts) == 1
    assert vector.upserts[0]["doc_type"] == "paper"
    assert runner.calls == {
        "paper_screener": 1,
        "paper_methodology": 1,
        "paper_empirical": 1,
    }


@pytest.mark.asyncio
async def test_paper_pipeline_skip_when_screener_rejects(
    isolated_settings, monkeypatch
) -> None:
    monkeypatch.setattr(paper_graph_module, "run_structured_agent", None)
    pipeline, vector, runner = _build_paper_pipeline(
        isolated_settings,
        scripts={
            "paper_screener": [
                PaperScreeningResult(
                    is_relevant=False,
                    is_empirical=False,
                    asset_class=AssetClass.MULTI_ASSET,
                    rationale="Purely theoretical, no empirical dataset.",
                )
            ],
        },
    )

    final_state = await pipeline.run_paper(_candidate())

    assert final_state["status"] == "skipped"
    assert "theoretical" in (final_state.get("error_message") or "")
    assert vector.upserts == []
    # Extractors must not run after a skip.
    assert runner.calls.get("paper_methodology", 0) == 0
    assert runner.calls.get("paper_empirical", 0) == 0


@pytest.mark.asyncio
async def test_paper_pipeline_retries_on_validation_error_then_publishes(
    isolated_settings, monkeypatch
) -> None:
    monkeypatch.setattr(paper_graph_module, "run_structured_agent", None)
    pipeline, vector, runner = _build_paper_pipeline(
        isolated_settings,
        scripts={
            "paper_screener": [
                PaperScreeningResult(
                    is_relevant=True,
                    is_empirical=True,
                    asset_class=AssetClass.EQUITIES,
                    rationale="Empirical with backtests.",
                )
            ],
            # Both branches are re-invoked on retry; script two of each.
            "paper_methodology": [_good_methodology(), _good_methodology()],
            "paper_empirical": [_bad_empirical(), _good_empirical()],
        },
    )

    final_state = await pipeline.run_paper(_candidate())

    assert final_state["status"] == "published", final_state.get("error_message")
    assert final_state["retry_count"] == 1
    assert runner.calls["paper_methodology"] == 2
    assert runner.calls["paper_empirical"] == 2
    assert len(vector.upserts) == 1


@pytest.mark.asyncio
async def test_paper_pipeline_fails_after_max_retries(
    isolated_settings, monkeypatch
) -> None:
    monkeypatch.setattr(paper_graph_module, "run_structured_agent", None)
    pipeline, vector, runner = _build_paper_pipeline(
        isolated_settings,
        scripts={
            "paper_screener": [
                PaperScreeningResult(
                    is_relevant=True,
                    is_empirical=True,
                    asset_class=AssetClass.EQUITIES,
                    rationale="Empirical with backtests.",
                )
            ],
            # 1 initial attempt + 2 retries = 3 calls per branch.
            "paper_methodology": [_good_methodology()] * 3,
            "paper_empirical": [_bad_empirical()] * 3,
        },
    )

    final_state = await pipeline.run_paper(_candidate(), max_retries=2)

    assert final_state["status"] == "failed"
    assert "Sign mismatch" in (final_state.get("error_message") or "")
    assert final_state["retry_count"] == 2
    assert runner.calls["paper_methodology"] == 3
    assert runner.calls["paper_empirical"] == 3
    assert vector.upserts == []


# ---------------------------------------------------------------------------
# Call pipeline tests
# ---------------------------------------------------------------------------


def _build_call_pipeline(
    isolated_settings,
    *,
    scripts: dict[str, list[Any]],
) -> tuple[CallGraphPipeline, StubVectorStore, ScriptedRunner]:
    lake = IcebergLakehouse(isolated_settings)
    vector = StubVectorStore()
    agents = StubAgentRegistry()
    runner = ScriptedRunner(scripts)
    pipeline = CallGraphPipeline(
        isolated_settings, audio_client=None, lakehouse=lake,  # type: ignore[arg-type]
        vector_store=vector, agents=agents,  # type: ignore[arg-type]
    )
    call_graph_module.run_structured_agent = runner  # type: ignore[assignment]
    return pipeline, vector, runner


@pytest.mark.asyncio
async def test_call_pipeline_transcript_path_publishes(
    isolated_settings, monkeypatch
) -> None:
    monkeypatch.setattr(call_graph_module, "run_structured_agent", None)
    pipeline, vector, runner = _build_call_pipeline(
        isolated_settings,
        scripts={
            "call_classifier": [
                CallClassificationResult(
                    is_relevant_financial_call=True,
                    call_type=CallType.EARNINGS_CALL,
                    asset_class=AssetClass.EQUITIES,
                    rationale="Standard quarterly earnings commentary.",
                )
            ],
            "call_macro_guidance": [
                CallMacroGuidanceExtraction(
                    macro_sentiment_score=0.35,
                    executive_vs_analyst_divergence=0.1,
                    executive_summary="Management raised datacenter revenue guidance above consensus.",
                )
            ],
            "call_metrics_actions": [
                CallMetricsActionsExtraction(
                    action_items=["Re-weight semiconductor momentum exposure."],
                )
            ],
        },
    )

    final_state = await pipeline.run_call(
        call_id="nvda-q4-2025",
        title="NVDA Q4 Earnings Call",
        call_timestamp=datetime(2025, 2, 26, 22, 0, tzinfo=timezone.utc),
        raw_transcript="Operator: Welcome. CEO: Record quarter.",
    )

    assert final_state["status"] == "published", final_state.get("error_message")
    assert final_state["snapshot_id"] is not None
    assert len(vector.upserts) == 1
    assert vector.upserts[0]["doc_type"] == "call"
    assert vector.upserts[0]["doc_id"] == "call:nvda-q4-2025"


@pytest.mark.asyncio
async def test_call_pipeline_skips_non_financial_audio(
    isolated_settings, monkeypatch
) -> None:
    monkeypatch.setattr(call_graph_module, "run_structured_agent", None)
    pipeline, vector, runner = _build_call_pipeline(
        isolated_settings,
        scripts={
            "call_classifier": [
                CallClassificationResult(
                    is_relevant_financial_call=False,
                    call_type=CallType.OTHER,
                    asset_class=AssetClass.MULTI_ASSET,
                    rationale="Appears to be a marketing podcast, not a desk-relevant call.",
                )
            ],
        },
    )

    final_state = await pipeline.run_call(
        call_id="podcast-xyz",
        title="Marketing Podcast Episode 42",
        raw_transcript="Welcome to the marketing podcast where we discuss brand loyalty.",
    )

    assert final_state["status"] == "skipped"
    assert vector.upserts == []
    assert runner.calls.get("call_macro_guidance", 0) == 0
    assert runner.calls.get("call_metrics_actions", 0) == 0
