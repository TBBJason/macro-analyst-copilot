from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import duckdb
import polars as pl

from schemas.models import AnalyticalMetricRow, AssetClass
from storage.iceberg_catalog import IcebergLakehouse

logger = logging.getLogger(__name__)


class LakehouseAnalytics:
    """Zero-ETL DuckDB + Polars analytical engine over PyIceberg Parquet tables."""

    def __init__(self, lakehouse: IcebergLakehouse) -> None:
        self.lakehouse = lakehouse

    def _connect_duckdb_iceberg(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        try:
            con.execute("INSTALL iceberg;")
        except duckdb.Error:
            pass
        con.execute("LOAD iceberg;")
        con.execute("SET unsafe_enable_version_guessing = true;")
        return con

    def _table_scan_sql(
        self, short_name: str, snapshot_id: int | None = None
    ) -> str:
        """Build a DuckDB `iceberg_scan(...)` expression supporting snapshot time-travel."""
        table = self.lakehouse.load_table(short_name)
        table_location = table.location().removeprefix("file://")
        if snapshot_id is not None:
            return f"iceberg_scan('{table_location}', version = '{snapshot_id}')"
        metadata_path = table.metadata_location.removeprefix("file://")
        return f"iceberg_scan('{metadata_path}')"

    def _read_polars(
        self,
        short_name: str,
        *,
        snapshot_id: int | None = None,
        as_of_date: datetime | None = None,
        asset_class: AssetClass | None = None,
        publication_month: str | None = None,
    ) -> pl.DataFrame:
        """Execute partitioned + time-travel DuckDB Iceberg scan into a Polars DataFrame."""
        self.lakehouse.initialize_tables()
        table = self.lakehouse.load_table(short_name)
        if table.current_snapshot() is None:
            return pl.DataFrame()

        ts_col = "published_at" if short_name == "papers" else "call_timestamp"
        scan_expr = self._table_scan_sql(short_name, snapshot_id=snapshot_id)

        where_clauses = ["TRUE"]
        params: list[Any] = []
        if asset_class is not None:
            where_clauses.append("asset_class = ?")
            params.append(asset_class.value)
        if publication_month is not None:
            where_clauses.append(f"strftime({ts_col}, '%Y-%m') = ?")
            params.append(publication_month)
        if as_of_date is not None:
            cutoff = (
                as_of_date.replace(tzinfo=timezone.utc)
                if as_of_date.tzinfo is None
                else as_of_date.astimezone(timezone.utc)
            )
            where_clauses.append(f"{ts_col} <= ?")
            params.append(cutoff)

        sql = f"""
        SELECT *, strftime({ts_col}, '%Y-%m') AS publication_month
        FROM {scan_expr}
        WHERE {' AND '.join(where_clauses)}
        """

        try:
            con = self._connect_duckdb_iceberg()
            arrow_tbl = con.execute(sql, params).fetch_arrow_table()
            con.close()
            return pl.from_arrow(arrow_tbl)
        except duckdb.Error as exc:
            logger.warning(
                "DuckDB iceberg_scan fell back to PyIceberg Arrow scan (%s)", exc
            )
            arrow_tbl = self.lakehouse.scan_to_arrow(
                short_name, snapshot_id=snapshot_id
            )
            df = pl.from_arrow(arrow_tbl)
            if df.is_empty():
                return df
            df = df.with_columns(
                pl.col(ts_col).dt.strftime("%Y-%m").alias("publication_month")
            )
            if asset_class is not None:
                df = df.filter(pl.col("asset_class") == asset_class.value)
            if publication_month is not None:
                df = df.filter(pl.col("publication_month") == publication_month)
            if as_of_date is not None:
                cutoff = (
                    as_of_date.replace(tzinfo=timezone.utc)
                    if as_of_date.tzinfo is None
                    else as_of_date.astimezone(timezone.utc)
                )
                df = df.filter(pl.col(ts_col) <= cutoff)
            return df

    def time_travel_papers(
        self,
        *,
        snapshot_id: int | None = None,
        as_of_date: datetime | None = None,
        asset_class: AssetClass | None = None,
        publication_month: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query historical research papers at an Iceberg snapshot without look-ahead bias."""
        df = self._read_polars(
            "papers",
            snapshot_id=snapshot_id,
            as_of_date=as_of_date,
            asset_class=asset_class,
            publication_month=publication_month,
        )
        if df.is_empty():
            return []
        cols = [
            "paper_id",
            "arxiv_id",
            "title",
            "published_at",
            "publication_month",
            "asset_class",
            "citation_count",
            "citation_velocity",
            "sharpe_ratio",
            "annualized_return_pct",
            "max_drawdown_pct",
            "core_hypothesis",
            "wap_batch_id",
        ]
        present = [c for c in cols if c in df.columns]
        return df.select(present).sort("published_at", descending=True).to_dicts()

    def time_travel_calls(
        self,
        *,
        snapshot_id: int | None = None,
        as_of_date: datetime | None = None,
        asset_class: AssetClass | None = None,
        publication_month: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query historical call records at an Iceberg snapshot without look-ahead bias."""
        df = self._read_polars(
            "calls",
            snapshot_id=snapshot_id,
            as_of_date=as_of_date,
            asset_class=asset_class,
            publication_month=publication_month,
        )
        if df.is_empty():
            return []
        cols = [
            "call_id",
            "title",
            "call_type",
            "call_timestamp",
            "publication_month",
            "asset_class",
            "macro_sentiment_score",
            "executive_vs_analyst_divergence",
            "executive_summary",
            "wap_batch_id",
        ]
        present = [c for c in cols if c in df.columns]
        return df.select(present).sort("call_timestamp", descending=True).to_dicts()

    def query_partitioned_summary(
        self,
        *,
        asset_class: AssetClass | None = None,
        publication_month: str | None = None,
        papers_snapshot_id: int | None = None,
        calls_snapshot_id: int | None = None,
        as_of_date: datetime | None = None,
    ) -> tuple[list[AnalyticalMetricRow], float]:
        """Join paper backtest metrics with call macro sentiment via Polars + DuckDB."""
        t0 = time.perf_counter()

        papers_df = self._read_polars(
            "papers",
            snapshot_id=papers_snapshot_id,
            as_of_date=as_of_date,
            asset_class=asset_class,
            publication_month=publication_month,
        )
        calls_df = self._read_polars(
            "calls",
            snapshot_id=calls_snapshot_id,
            as_of_date=as_of_date,
            asset_class=asset_class,
            publication_month=publication_month,
        )

        papers_agg = (
            papers_df.group_by(["asset_class", "publication_month"]).agg(
                pl.len().alias("paper_count"),
                pl.col("sharpe_ratio").mean().alias("avg_sharpe_ratio"),
            )
            if not papers_df.is_empty()
            else pl.DataFrame(
                schema={
                    "asset_class": pl.String,
                    "publication_month": pl.String,
                    "paper_count": pl.UInt32,
                    "avg_sharpe_ratio": pl.Float64,
                }
            )
        )

        calls_agg = (
            calls_df.group_by(["asset_class", "publication_month"]).agg(
                pl.len().alias("call_count"),
                pl.col("macro_sentiment_score").mean().alias("avg_macro_sentiment"),
            )
            if not calls_df.is_empty()
            else pl.DataFrame(
                schema={
                    "asset_class": pl.String,
                    "publication_month": pl.String,
                    "call_count": pl.UInt32,
                    "avg_macro_sentiment": pl.Float64,
                }
            )
        )

        if papers_agg.is_empty() and calls_agg.is_empty():
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return [], elapsed_ms

        joined = papers_agg.join(
            calls_agg,
            on=["asset_class", "publication_month"],
            how="full",
            coalesce=True,
        ).with_columns(
            pl.col("paper_count").fill_null(0),
            pl.col("call_count").fill_null(0),
        ).sort(["publication_month", "asset_class"], descending=[True, False])

        rows = [
            AnalyticalMetricRow(
                asset_class=str(r["asset_class"]),
                publication_month=str(r["publication_month"]),
                paper_count=int(r["paper_count"]),
                avg_sharpe_ratio=(
                    round(float(r["avg_sharpe_ratio"]), 3)
                    if r["avg_sharpe_ratio"] is not None
                    else None
                ),
                call_count=int(r["call_count"]),
                avg_macro_sentiment=(
                    round(float(r["avg_macro_sentiment"]), 3)
                    if r["avg_macro_sentiment"] is not None
                    else None
                ),
            )
            for r in joined.to_dicts()
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return rows, elapsed_ms
