from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import Table
from pyiceberg.transforms import IdentityTransform, MonthTransform
from pyiceberg.types import (
    DoubleType,
    LongType,
    NestedField,
    StringType,
    TimestamptzType,
)

from config import Settings
from schemas.models import CallRecord, PaperRecord, SnapshotInfo, WAPAuditResult


class WAPAuditError(RuntimeError):
    """Raised when a staged Write-Audit-Publish batch fails integrity checks."""

    def __init__(self, audit_result: WAPAuditResult) -> None:
        self.audit_result = audit_result
        summary = "; ".join(audit_result.violations)
        super().__init__(
            f"WAP audit failed for {audit_result.table_name} "
            f"(batch={audit_result.batch_id}): {summary}"
        )


PAPERS_SCHEMA = Schema(
    NestedField(1, "paper_id", StringType(), required=True),
    NestedField(2, "arxiv_id", StringType(), required=True),
    NestedField(3, "title", StringType(), required=True),
    NestedField(4, "authors_json", StringType(), required=True),
    NestedField(5, "published_at", TimestamptzType(), required=True),
    NestedField(6, "asset_class", StringType(), required=True),
    NestedField(7, "citation_count", LongType(), required=True),
    NestedField(8, "citation_velocity", DoubleType(), required=True),
    NestedField(9, "core_hypothesis", StringType(), required=True),
    NestedField(10, "mathematical_assumptions_json", StringType(), required=True),
    NestedField(11, "sharpe_ratio", DoubleType(), required=False),
    NestedField(12, "annualized_return_pct", DoubleType(), required=False),
    NestedField(13, "max_drawdown_pct", DoubleType(), required=False),
    NestedField(14, "annualized_alpha_pct", DoubleType(), required=False),
    NestedField(15, "t_statistic", DoubleType(), required=False),
    NestedField(16, "backtest_metrics_json", StringType(), required=True),
    NestedField(17, "dataset_details_json", StringType(), required=True),
    NestedField(18, "tail_risk_flags_json", StringType(), required=True),
    NestedField(19, "key_tickers_or_factors_json", StringType(), required=True),
    NestedField(20, "markdown_content", StringType(), required=True),
    NestedField(21, "pdf_uri", StringType(), required=False),
    NestedField(22, "ingested_at", TimestamptzType(), required=True),
    NestedField(23, "wap_batch_id", StringType(), required=True),
)

PAPERS_PARTITION_SPEC = PartitionSpec(
    PartitionField(
        source_id=5,
        field_id=1000,
        transform=MonthTransform(),
        name="publication_month",
    ),
    PartitionField(
        source_id=6,
        field_id=1001,
        transform=IdentityTransform(),
        name="asset_class",
    ),
)

PAPERS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("paper_id", pa.string(), nullable=False),
        pa.field("arxiv_id", pa.string(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("authors_json", pa.string(), nullable=False),
        pa.field("published_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("asset_class", pa.string(), nullable=False),
        pa.field("citation_count", pa.int64(), nullable=False),
        pa.field("citation_velocity", pa.float64(), nullable=False),
        pa.field("core_hypothesis", pa.string(), nullable=False),
        pa.field("mathematical_assumptions_json", pa.string(), nullable=False),
        pa.field("sharpe_ratio", pa.float64(), nullable=True),
        pa.field("annualized_return_pct", pa.float64(), nullable=True),
        pa.field("max_drawdown_pct", pa.float64(), nullable=True),
        pa.field("annualized_alpha_pct", pa.float64(), nullable=True),
        pa.field("t_statistic", pa.float64(), nullable=True),
        pa.field("backtest_metrics_json", pa.string(), nullable=False),
        pa.field("dataset_details_json", pa.string(), nullable=False),
        pa.field("tail_risk_flags_json", pa.string(), nullable=False),
        pa.field("key_tickers_or_factors_json", pa.string(), nullable=False),
        pa.field("markdown_content", pa.string(), nullable=False),
        pa.field("pdf_uri", pa.string(), nullable=True),
        pa.field("ingested_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("wap_batch_id", pa.string(), nullable=False),
    ]
)


CALLS_SCHEMA = Schema(
    NestedField(1, "call_id", StringType(), required=True),
    NestedField(2, "title", StringType(), required=True),
    NestedField(3, "call_type", StringType(), required=True),
    NestedField(4, "call_timestamp", TimestamptzType(), required=True),
    NestedField(5, "asset_class", StringType(), required=True),
    NestedField(6, "macro_sentiment_score", DoubleType(), required=True),
    NestedField(7, "executive_vs_analyst_divergence", DoubleType(), required=True),
    NestedField(8, "executive_summary", StringType(), required=True),
    NestedField(9, "guidance_shifts_json", StringType(), required=True),
    NestedField(10, "key_financial_metrics_json", StringType(), required=True),
    NestedField(11, "tickers_mentioned_json", StringType(), required=True),
    NestedField(12, "action_items_json", StringType(), required=True),
    NestedField(13, "speaker_turns_json", StringType(), required=True),
    NestedField(14, "raw_transcript", StringType(), required=True),
    NestedField(15, "audio_uri", StringType(), required=False),
    NestedField(16, "ingested_at", TimestamptzType(), required=True),
    NestedField(17, "wap_batch_id", StringType(), required=True),
)

CALLS_PARTITION_SPEC = PartitionSpec(
    PartitionField(
        source_id=4,
        field_id=1000,
        transform=MonthTransform(),
        name="publication_month",
    ),
    PartitionField(
        source_id=5,
        field_id=1001,
        transform=IdentityTransform(),
        name="asset_class",
    ),
)

CALLS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("call_id", pa.string(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("call_type", pa.string(), nullable=False),
        pa.field("call_timestamp", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("asset_class", pa.string(), nullable=False),
        pa.field("macro_sentiment_score", pa.float64(), nullable=False),
        pa.field("executive_vs_analyst_divergence", pa.float64(), nullable=False),
        pa.field("executive_summary", pa.string(), nullable=False),
        pa.field("guidance_shifts_json", pa.string(), nullable=False),
        pa.field("key_financial_metrics_json", pa.string(), nullable=False),
        pa.field("tickers_mentioned_json", pa.string(), nullable=False),
        pa.field("action_items_json", pa.string(), nullable=False),
        pa.field("speaker_turns_json", pa.string(), nullable=False),
        pa.field("raw_transcript", pa.string(), nullable=False),
        pa.field("audio_uri", pa.string(), nullable=True),
        pa.field("ingested_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("wap_batch_id", pa.string(), nullable=False),
    ]
)


TABLE_PROPERTIES = {
    "write.parquet.compression-codec": "zstd",
    "write.parquet.compression-level": "3",
    "write.wap.enabled": "true",
    "format-version": "2",
}


class IcebergLakehouse:
    """Manages local SQLite Iceberg catalog, ZSTD Parquet storage, and WAP commits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.namespace = settings.iceberg_namespace
        self._ensure_sqlite_parent(settings.iceberg_catalog_uri)
        self.catalog = SqlCatalog(
            settings.iceberg_catalog_name,
            **{
                "uri": settings.iceberg_catalog_uri,
                "warehouse": settings.iceberg_warehouse_uri,
            },
        )

    @staticmethod
    def _ensure_sqlite_parent(catalog_uri: str) -> None:
        if catalog_uri.startswith("sqlite:///"):
            db_path = Path(catalog_uri.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)

    def initialize_tables(self) -> None:
        """Create namespace and main + staging Iceberg tables with hidden partitioning."""
        self.catalog.create_namespace_if_not_exists(self.namespace)

        for suffix in ("papers", "papers_staging"):
            self.catalog.create_table_if_not_exists(
                identifier=f"{self.namespace}.{suffix}",
                schema=PAPERS_SCHEMA,
                partition_spec=PAPERS_PARTITION_SPEC,
                properties=TABLE_PROPERTIES,
            )

        for suffix in ("calls", "calls_staging"):
            self.catalog.create_table_if_not_exists(
                identifier=f"{self.namespace}.{suffix}",
                schema=CALLS_SCHEMA,
                partition_spec=CALLS_PARTITION_SPEC,
                properties=TABLE_PROPERTIES,
            )

    def load_table(self, short_name: str) -> Table:
        """Load an Iceberg table within the configured namespace."""
        return self.catalog.load_table(f"{self.namespace}.{short_name}")

    # ------------------------------------------------------------------
    # Write-Audit-Publish (WAP) for Research Papers
    # ------------------------------------------------------------------

    @staticmethod
    def audit_paper_records(
        records: list[PaperRecord], batch_id: str
    ) -> WAPAuditResult:
        """Validate paper records for schema completeness and numerical hallucinations."""
        violations: list[str] = []
        if not records:
            violations.append("Batch contains zero paper records.")

        for idx, rec in enumerate(records):
            s = rec.summary
            bm = s.backtest_metrics
            if not rec.markdown_content.strip():
                violations.append(f"Row {idx} ({s.arxiv_id}): empty markdown_content.")
            if not s.core_hypothesis.strip():
                violations.append(f"Row {idx} ({s.arxiv_id}): empty core_hypothesis.")

            for field_name, val, lo, hi in (
                ("sharpe_ratio", bm.sharpe_ratio, -10.0, 15.0),
                ("annualized_return_pct", bm.annualized_return_pct, -100.0, 500.0),
                ("max_drawdown_pct", bm.max_drawdown_pct, -100.0, 0.0),
                ("annualized_alpha_pct", bm.annualized_alpha_pct, -100.0, 200.0),
                ("t_statistic", bm.t_statistic, -50.0, 50.0),
                ("citation_velocity", s.citation_velocity, 0.0, 1_000_000.0),
            ):
                if val is not None:
                    if math.isnan(val) or math.isinf(val):
                        violations.append(
                            f"Row {idx} ({s.arxiv_id}): {field_name} is NaN/Inf."
                        )
                    elif not (lo <= val <= hi):
                        violations.append(
                            f"Row {idx} ({s.arxiv_id}): {field_name}={val} outside [{lo}, {hi}]."
                        )

            if (
                bm.sharpe_ratio is not None
                and bm.sharpe_ratio > 6.0
                and bm.transaction_cost_bps in (None, 0.0)
            ):
                violations.append(
                    f"Row {idx} ({s.arxiv_id}): implausible zero-cost Sharpe={bm.sharpe_ratio} (>6.0) without cost disclosure."
                )

        return WAPAuditResult(
            batch_id=batch_id,
            table_name="papers",
            passed=len(violations) == 0,
            record_count=len(records),
            violations=violations,
        )

    @staticmethod
    def _papers_to_arrow(records: list[PaperRecord], batch_id: str) -> pa.Table:
        rows: list[dict[str, Any]] = []
        for rec in records:
            s = rec.summary
            bm = s.backtest_metrics
            rows.append(
                {
                    "paper_id": rec.paper_id,
                    "arxiv_id": s.arxiv_id,
                    "title": s.title,
                    "authors_json": json.dumps(s.authors),
                    "published_at": s.published_at.astimezone(timezone.utc),
                    "asset_class": s.asset_class.value,
                    "citation_count": s.citation_count,
                    "citation_velocity": float(s.citation_velocity),
                    "core_hypothesis": s.core_hypothesis,
                    "mathematical_assumptions_json": json.dumps(
                        s.mathematical_assumptions
                    ),
                    "sharpe_ratio": bm.sharpe_ratio,
                    "annualized_return_pct": bm.annualized_return_pct,
                    "max_drawdown_pct": bm.max_drawdown_pct,
                    "annualized_alpha_pct": bm.annualized_alpha_pct,
                    "t_statistic": bm.t_statistic,
                    "backtest_metrics_json": bm.model_dump_json(),
                    "dataset_details_json": s.dataset_details.model_dump_json(),
                    "tail_risk_flags_json": json.dumps(
                        [f.model_dump() for f in s.tail_risk_flags]
                    ),
                    "key_tickers_or_factors_json": json.dumps(
                        s.key_tickers_or_factors
                    ),
                    "markdown_content": rec.markdown_content,
                    "pdf_uri": rec.pdf_uri,
                    "ingested_at": rec.ingested_at.astimezone(timezone.utc),
                    "wap_batch_id": batch_id,
                }
            )
        return pa.Table.from_pylist(rows, schema=PAPERS_ARROW_SCHEMA)

    def wap_publish_papers(
        self, records: list[PaperRecord]
    ) -> tuple[int, WAPAuditResult]:
        """Execute Write -> Audit -> Atomic Publish on `quant.papers`."""
        self.initialize_tables()
        batch_id = f"wap-papers-{uuid.uuid4().hex[:12]}"
        arrow_table = self._papers_to_arrow(records, batch_id)

        # 1. WRITE to staging Iceberg table
        staging_table = self.load_table("papers_staging")
        staging_table.append(
            arrow_table,
            snapshot_properties={"wap.batch_id": batch_id, "wap.stage": "staged"},
        )
        staging_snap = staging_table.current_snapshot()
        staging_snap_id = str(staging_snap.snapshot_id) if staging_snap else "unknown"

        # 2. AUDIT staged batch
        audit_result = self.audit_paper_records(records, batch_id)
        if not audit_result.passed:
            raise WAPAuditError(audit_result)

        # 3. PUBLISH atomically to production Iceberg table
        main_table = self.load_table("papers")
        main_table.append(
            arrow_table,
            snapshot_properties={
                "wap.batch_id": batch_id,
                "wap.audit": "passed",
                "wap.staging_snapshot_id": staging_snap_id,
            },
        )
        current_snap = main_table.current_snapshot()
        assert current_snap is not None
        return current_snap.snapshot_id, audit_result

    # ------------------------------------------------------------------
    # Write-Audit-Publish (WAP) for Calls / Briefings
    # ------------------------------------------------------------------

    @staticmethod
    def audit_call_records(
        records: list[CallRecord], batch_id: str
    ) -> WAPAuditResult:
        """Validate transcribed call records before committing to `quant.calls`."""
        violations: list[str] = []
        if not records:
            violations.append("Batch contains zero call records.")

        for idx, rec in enumerate(records):
            s = rec.summary
            if not rec.raw_transcript.strip():
                violations.append(f"Row {idx} ({s.call_id}): empty raw_transcript.")
            if not s.action_items:
                violations.append(f"Row {idx} ({s.call_id}): missing action_items.")

            for field_name, val, lo, hi in (
                ("macro_sentiment_score", s.macro_sentiment_score, -1.0, 1.0),
                (
                    "executive_vs_analyst_divergence",
                    s.executive_vs_analyst_divergence,
                    -1.0,
                    1.0,
                ),
            ):
                if math.isnan(val) or math.isinf(val) or not (lo <= val <= hi):
                    violations.append(
                        f"Row {idx} ({s.call_id}): {field_name}={val} invalid."
                    )

            for metric in s.key_financial_metrics:
                if math.isnan(metric.value) or math.isinf(metric.value):
                    violations.append(
                        f"Row {idx} ({s.call_id}): metric {metric.metric_name} has NaN/Inf value."
                    )

        return WAPAuditResult(
            batch_id=batch_id,
            table_name="calls",
            passed=len(violations) == 0,
            record_count=len(records),
            violations=violations,
        )

    @staticmethod
    def _calls_to_arrow(records: list[CallRecord], batch_id: str) -> pa.Table:
        rows: list[dict[str, Any]] = []
        for rec in records:
            s = rec.summary
            rows.append(
                {
                    "call_id": rec.call_id,
                    "title": s.title,
                    "call_type": s.call_type.value,
                    "call_timestamp": s.call_timestamp.astimezone(timezone.utc),
                    "asset_class": s.asset_class.value,
                    "macro_sentiment_score": float(s.macro_sentiment_score),
                    "executive_vs_analyst_divergence": float(
                        s.executive_vs_analyst_divergence
                    ),
                    "executive_summary": s.executive_summary,
                    "guidance_shifts_json": json.dumps(
                        [g.model_dump(mode="json") for g in s.guidance_shifts]
                    ),
                    "key_financial_metrics_json": json.dumps(
                        [m.model_dump(mode="json") for m in s.key_financial_metrics]
                    ),
                    "tickers_mentioned_json": json.dumps(s.tickers_mentioned),
                    "action_items_json": json.dumps(s.action_items),
                    "speaker_turns_json": json.dumps(
                        [t.model_dump(mode="json") for t in rec.speaker_turns]
                    ),
                    "raw_transcript": rec.raw_transcript,
                    "audio_uri": rec.audio_uri,
                    "ingested_at": rec.ingested_at.astimezone(timezone.utc),
                    "wap_batch_id": batch_id,
                }
            )
        return pa.Table.from_pylist(rows, schema=CALLS_ARROW_SCHEMA)

    def wap_publish_calls(
        self, records: list[CallRecord]
    ) -> tuple[int, WAPAuditResult]:
        """Execute Write -> Audit -> Atomic Publish on `quant.calls`."""
        self.initialize_tables()
        batch_id = f"wap-calls-{uuid.uuid4().hex[:12]}"
        arrow_table = self._calls_to_arrow(records, batch_id)

        staging_table = self.load_table("calls_staging")
        staging_table.append(
            arrow_table,
            snapshot_properties={"wap.batch_id": batch_id, "wap.stage": "staged"},
        )
        staging_snap = staging_table.current_snapshot()
        staging_snap_id = str(staging_snap.snapshot_id) if staging_snap else "unknown"

        audit_result = self.audit_call_records(records, batch_id)
        if not audit_result.passed:
            raise WAPAuditError(audit_result)

        main_table = self.load_table("calls")
        main_table.append(
            arrow_table,
            snapshot_properties={
                "wap.batch_id": batch_id,
                "wap.audit": "passed",
                "wap.staging_snapshot_id": staging_snap_id,
            },
        )
        current_snap = main_table.current_snapshot()
        assert current_snap is not None
        return current_snap.snapshot_id, audit_result

    # ------------------------------------------------------------------
    # Snapshot Lineage & Time-Travel Helpers
    # ------------------------------------------------------------------

    def list_snapshots(self, short_name: str) -> list[SnapshotInfo]:
        """Return chronological Iceberg snapshots for a table."""
        self.initialize_tables()
        table = self.load_table(short_name)
        snapshots: list[SnapshotInfo] = []
        for snap in table.snapshots():
            summary_dict = (
                dict(snap.summary.additional_properties)
                if snap.summary and snap.summary.additional_properties
                else {}
            )
            operation = (
                snap.summary.operation.value
                if snap.summary and snap.summary.operation
                else None
            )
            snapshots.append(
                SnapshotInfo(
                    table_name=f"{self.namespace}.{short_name}",
                    snapshot_id=snap.snapshot_id,
                    parent_snapshot_id=snap.parent_snapshot_id,
                    committed_at=datetime.fromtimestamp(
                        snap.timestamp_ms / 1000.0, tz=timezone.utc
                    ),
                    operation=operation,
                    summary=summary_dict,
                )
            )
        snapshots.sort(key=lambda s: s.committed_at)
        return snapshots

    def scan_to_arrow(
        self, short_name: str, snapshot_id: int | None = None
    ) -> pa.Table:
        """Scan an Iceberg table (optionally pinned to a historical snapshot_id)."""
        self.initialize_tables()
        table = self.load_table(short_name)
        if table.current_snapshot() is None:
            return (
                PAPERS_ARROW_SCHEMA.empty_table()
                if "paper" in short_name
                else CALLS_ARROW_SCHEMA.empty_table()
            )
        scan = table.scan(snapshot_id=snapshot_id) if snapshot_id else table.scan()
        return scan.to_arrow()
