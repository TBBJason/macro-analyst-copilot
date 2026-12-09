"""Integration tests for the Iceberg WAP round-trip and DuckDB/Polars analytics.

Covers ADR-002 (WAP staging → audit → publish) and ADR-005 (hidden partitioning)
end-to-end against a tmp SQLite Iceberg catalog.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

pytest.importorskip("pyiceberg")
pytest.importorskip("duckdb")
pytest.importorskip("polars")

from analytics.duckdb_queries import LakehouseAnalytics
from schemas.models import (
    AssetClass,
    BacktestMetrics,
    CallRecord,
    CallSummary,
    CallType,
    DatasetDetails,
    PaperRecord,
    PaperSummary,
)
from storage.iceberg_catalog import IcebergLakehouse, WAPAuditError


def _make_paper_record(
    *,
    arxiv_id: str = "2502.00042",
    asset_class: AssetClass = AssetClass.EQUITIES,
    published_at: datetime | None = None,
    sharpe_ratio: float | None = 1.6,
    transaction_cost_bps: float | None = 8.0,
) -> PaperRecord:
    pub = published_at or datetime(2025, 2, 14, tzinfo=timezone.utc)
    summary = PaperSummary(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["Jane Doe"],
        published_at=pub,
        publication_month=pub.strftime("%Y-%m"),
        asset_class=asset_class,
        citation_count=5,
        citation_velocity=5.0,
        core_hypothesis="Momentum signals persist conditional on volatility regimes.",
        mathematical_assumptions=["Returns follow a 2-state Markov switching process."],
        backtest_metrics=BacktestMetrics(
            sharpe_ratio=sharpe_ratio,
            annualized_return_pct=12.0,
            max_drawdown_pct=-18.0,
            t_statistic=3.0,
            transaction_cost_bps=transaction_cost_bps,
        ),
        dataset_details=DatasetDetails(
            universe="CRSP US Equities 1990-2024",
            frequency="daily",
            sample_start_year=1990,
            sample_end_year=2024,
            survivorship_bias_controlled=True,
        ),
    )
    return PaperRecord(
        paper_id=f"arxiv:{arxiv_id}",
        summary=summary,
        markdown_content=f"# {summary.title}\n\nBody content for {arxiv_id}.",
        pdf_uri=f"file:///tmp/{arxiv_id}.pdf",
    )


def _make_call_record(
    *,
    call_id: str = "nvda-q4-2025",
    asset_class: AssetClass = AssetClass.EQUITIES,
    call_timestamp: datetime | None = None,
    sentiment: float = 0.42,
) -> CallRecord:
    ts = call_timestamp or datetime(2025, 2, 26, 22, 0, tzinfo=timezone.utc)
    summary = CallSummary(
        call_id=call_id,
        title="NVDA Q4 Earnings Call",
        call_type=CallType.EARNINGS_CALL,
        asset_class=asset_class,
        call_timestamp=ts,
        publication_month=ts.strftime("%Y-%m"),
        macro_sentiment_score=sentiment,
        executive_vs_analyst_divergence=0.1,
        executive_summary="Management raised datacenter revenue guidance above consensus.",
        action_items=["Re-weight semiconductor momentum exposure."],
    )
    return CallRecord(
        call_id=call_id,
        summary=summary,
        raw_transcript="Operator: Welcome. CEO: Record quarter.",
    )


def test_wap_publish_papers_round_trip(isolated_settings) -> None:
    lake = IcebergLakehouse(isolated_settings)
    record = _make_paper_record(arxiv_id="2502.00001")

    snapshot_id, audit = lake.wap_publish_papers([record])

    assert audit.passed is True
    assert audit.record_count == 1
    assert audit.violations == []
    assert isinstance(snapshot_id, int)

    snapshots = lake.list_snapshots("papers")
    assert any(s.snapshot_id == snapshot_id for s in snapshots)

    staging_snapshots = lake.list_snapshots("papers_staging")
    assert len(staging_snapshots) >= 1, "staging snapshot should be retained for audit"

    arrow = lake.scan_to_arrow("papers")
    rows = arrow.to_pylist()
    assert len(rows) == 1
    assert rows[0]["arxiv_id"] == "2502.00001"
    assert rows[0]["asset_class"] == "equities"
    assert rows[0]["wap_batch_id"].startswith("wap-papers-")


def test_wap_audit_rejects_zero_cost_implausible_sharpe(isolated_settings) -> None:
    lake = IcebergLakehouse(isolated_settings)
    bad = _make_paper_record(
        arxiv_id="2502.09999",
        sharpe_ratio=9.5,
        transaction_cost_bps=0.0,
    )

    with pytest.raises(WAPAuditError) as excinfo:
        lake.wap_publish_papers([bad])

    violations = excinfo.value.audit_result.violations
    assert any("implausible zero-cost Sharpe" in v for v in violations)

    # Main table must NOT have received the bad batch.
    main_rows = lake.scan_to_arrow("papers").to_pylist()
    assert all(r["arxiv_id"] != "2502.09999" for r in main_rows)


def test_wap_publish_calls_round_trip(isolated_settings) -> None:
    lake = IcebergLakehouse(isolated_settings)
    record = _make_call_record(call_id="fomc-2025-03")

    snapshot_id, audit = lake.wap_publish_calls([record])

    assert audit.passed is True
    assert isinstance(snapshot_id, int)

    rows = lake.scan_to_arrow("calls").to_pylist()
    assert len(rows) == 1
    assert rows[0]["call_id"] == "fomc-2025-03"
    assert rows[0]["asset_class"] == "equities"


def test_analytics_summary_joins_papers_and_calls(isolated_settings) -> None:
    lake = IcebergLakehouse(isolated_settings)
    lake.wap_publish_papers(
        [
            _make_paper_record(arxiv_id="2502.00010", sharpe_ratio=1.2),
            _make_paper_record(arxiv_id="2502.00011", sharpe_ratio=1.8),
        ]
    )
    lake.wap_publish_calls(
        [_make_call_record(call_id="eq-call-1", sentiment=0.3)]
    )

    analytics = LakehouseAnalytics(lake)
    rows, elapsed_ms = analytics.query_partitioned_summary(
        asset_class=AssetClass.EQUITIES
    )

    assert elapsed_ms >= 0.0
    assert len(rows) == 1
    row = rows[0]
    assert row.asset_class == "equities"
    assert row.publication_month == "2025-02"
    assert row.paper_count == 2
    assert row.call_count == 1
    assert row.avg_sharpe_ratio == pytest.approx(1.5, abs=1e-6)
    assert row.avg_macro_sentiment == pytest.approx(0.3, abs=1e-6)


def test_time_travel_papers_pins_to_historical_snapshot(isolated_settings) -> None:
    lake = IcebergLakehouse(isolated_settings)
    snap1, _ = lake.wap_publish_papers([_make_paper_record(arxiv_id="2502.00020")])
    snap2, _ = lake.wap_publish_papers([_make_paper_record(arxiv_id="2502.00021")])
    assert snap1 != snap2

    analytics = LakehouseAnalytics(lake)
    historical = analytics.time_travel_papers(snapshot_id=snap1)
    current = analytics.time_travel_papers()

    historical_ids = {r["arxiv_id"] for r in historical}
    current_ids = {r["arxiv_id"] for r in current}
    assert historical_ids == {"2502.00020"}
    assert current_ids == {"2502.00020", "2502.00021"}
