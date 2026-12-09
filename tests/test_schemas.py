from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from schemas.models import (
    AssetClass,
    BacktestMetrics,
    CallSummary,
    CallType,
    DatasetDetails,
    FinancialMetricMention,
    PaperSummary,
    SpeakerTurn,
)


def test_backtest_metrics_normalizes_positive_drawdown() -> None:
    metrics = BacktestMetrics(
        sharpe_ratio=1.85,
        annualized_return_pct=14.2,
        max_drawdown_pct=12.4,
        t_statistic=3.1,
    )
    assert metrics.max_drawdown_pct == -12.4


def test_backtest_metrics_rejects_out_of_bounds_sharpe() -> None:
    with pytest.raises(ValidationError):
        BacktestMetrics(sharpe_ratio=42.0)


def test_dataset_details_rejects_inverted_years() -> None:
    with pytest.raises(ValidationError):
        DatasetDetails(
            universe="CRSP US Equities",
            frequency="daily",
            sample_start_year=2024,
            sample_end_year=2015,
        )


def test_paper_summary_enforces_utc_and_month_format() -> None:
    summary = PaperSummary(
        arxiv_id="2501.01234",
        title="Cross-Asset Momentum Under Regime Switching",
        authors=["Jane Doe"],
        published_at=datetime(2025, 1, 15, 12, 0),
        publication_month="2025-01",
        asset_class=AssetClass.MULTI_ASSET,
        citation_count=12,
        citation_velocity=12.0,
        core_hypothesis="Trend-following alpha improves when conditioned on volatility regimes.",
        mathematical_assumptions=["Returns follow a 2-state Markov switching process."],
        backtest_metrics=BacktestMetrics(sharpe_ratio=1.4, max_drawdown_pct=-11.5),
        dataset_details=DatasetDetails(universe="Global Futures", frequency="daily"),
    )
    assert summary.published_at.tzinfo == timezone.utc

    with pytest.raises(ValidationError):
        PaperSummary(
            arxiv_id="2501.01234",
            title="Invalid Month Format",
            authors=["Jane Doe"],
            published_at=datetime(2025, 1, 15, tzinfo=timezone.utc),
            publication_month="2025/01",
            asset_class=AssetClass.EQUITIES,
            core_hypothesis="Hypothesis longer than fifteen chars.",
            mathematical_assumptions=["Assumption 1"],
            backtest_metrics=BacktestMetrics(),
            dataset_details=DatasetDetails(universe="S&P 500", frequency="daily"),
        )


def test_speaker_turn_timestamp_validation() -> None:
    with pytest.raises(ValidationError):
        SpeakerTurn(
            speaker_id=0,
            start_sec=12.0,
            end_sec=9.0,
            transcript="Invalid timestamps",
        )


def test_call_summary_bounds() -> None:
    summary = CallSummary(
        call_id="fomc-2025-03",
        title="FOMC Press Conference",
        call_type=CallType.FOMC_SPEECH,
        asset_class=AssetClass.RATES,
        call_timestamp=datetime(2025, 3, 19, 18, 30, tzinfo=timezone.utc),
        publication_month="2025-03",
        macro_sentiment_score=-0.35,
        executive_vs_analyst_divergence=0.2,
        executive_summary="Chair emphasized patience on rate cuts amid sticky services inflation.",
        key_financial_metrics=[
            FinancialMetricMention(metric_name="Fed Funds Target", value=450, unit="bps")
        ],
        action_items=["Monitor 2s10s steepener sensitivity before next CPI print."],
    )
    assert summary.macro_sentiment_score == -0.35
