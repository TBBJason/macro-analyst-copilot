from __future__ import annotations

from datetime import datetime, timezone

import pytest

from config import Settings
from schemas.models import (
    AssetClass,
    BacktestMetrics,
    CallSummary,
    CallType,
    DatasetDetails,
    PaperSummary,
)


def test_settings_defaults_and_directories(tmp_path) -> None:
    cfg = Settings(data_dir=tmp_path / "data")
    cfg.ensure_directories()
    assert (tmp_path / "data" / "pdfs").is_dir()
    assert (tmp_path / "data" / "audio").is_dir()
    assert (tmp_path / "data" / "iceberg" / "warehouse").is_dir()


def test_validate_paper_summary_flags_hallucinated_sharpe() -> None:
    pytest.importorskip("langgraph")
    pytest.importorskip("pydantic_ai")
    from pipelines.paper_graph import validate_paper_summary

    summary = PaperSummary(
        arxiv_id="2502.00001",
        title="Implausible Zero-Cost Alpha",
        authors=["Quant Researcher"],
        published_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
        publication_month="2025-02",
        asset_class=AssetClass.EQUITIES,
        core_hypothesis="High-frequency order-book imbalance predicts 1-minute returns.",
        mathematical_assumptions=["Zero market impact assumed."],
        backtest_metrics=BacktestMetrics(
            sharpe_ratio=9.5,
            t_statistic=-2.0,
            transaction_cost_bps=0.0,
        ),
        dataset_details=DatasetDetails(universe="NASDAQ ITCH", frequency="tick"),
    )
    errors = validate_paper_summary(summary)
    assert any("Sharpe ratio" in err for err in errors)
    assert any("Sign mismatch" in err for err in errors)


def test_validate_call_summary_passes_valid_record() -> None:
    pytest.importorskip("langgraph")
    pytest.importorskip("pydantic_ai")
    from pipelines.call_graph import validate_call_summary

    summary = CallSummary(
        call_id="nvda-q4",
        title="NVDA Q4 Earnings Call",
        call_type=CallType.EARNINGS_CALL,
        asset_class=AssetClass.EQUITIES,
        call_timestamp=datetime(2025, 2, 26, 22, 0, tzinfo=timezone.utc),
        publication_month="2025-02",
        macro_sentiment_score=0.72,
        executive_vs_analyst_divergence=0.1,
        executive_summary="Management raised Q1 datacenter revenue guidance above consensus.",
        action_items=["Re-weight semiconductor momentum factor exposure."],
    )
    assert validate_call_summary(summary) == []


def test_chunk_text_overlapping() -> None:
    pytest.importorskip("pgvector")
    from storage.vector_store import chunk_text

    text = "alpha " * 400
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
