from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AssetClass(str, Enum):
    """Supported asset classes for Iceberg partitioning and cross-asset analytics."""

    EQUITIES = "equities"
    RATES = "rates"
    FX = "fx"
    CREDIT = "credit"
    COMMODITIES = "commodities"
    CRYPTO = "crypto"
    VOLATILITY = "volatility"
    MULTI_ASSET = "multi_asset"
    MACRO = "macro"


class CallType(str, Enum):
    """Supported call/audio source categories."""

    EARNINGS_CALL = "earnings_call"
    FOMC_SPEECH = "fomc_speech"
    DESK_BRIEFING = "desk_briefing"
    CONFERENCE_PANEL = "conference_panel"
    OTHER = "other"


class SpeakerRole(str, Enum):
    """Speaker role derived from diarization and conversational cues."""

    EXECUTIVE = "executive"
    ANALYST = "analyst"
    CENTRAL_BANKER = "central_banker"
    MODERATOR = "moderator"
    UNKNOWN = "unknown"


class GuidanceDirection(str, Enum):
    """Directional shift in forward guidance or policy stance."""

    RAISED = "raised"
    LOWERED = "lowered"
    REAFFIRMED = "reaffirmed"
    HAWKISH_SHIFT = "hawkish_shift"
    DOVISH_SHIFT = "dovish_shift"
    MIXED = "mixed"
    NONE = "none"


# ==============================================================================
# Quantitative Research Paper Schemas
# ==============================================================================


class PaperScreeningResult(BaseModel):
    """Stage-1 screening decision to avoid deep LLM extraction on low-signal papers."""

    model_config = ConfigDict(extra="forbid")

    is_relevant: bool = Field(
        description="True if paper applies to systematic trading, asset pricing, macro, or quantitative risk."
    )
    is_empirical: bool = Field(
        description="True if paper contains empirical data, backtests, or testable statistical models."
    )
    asset_class: AssetClass = Field(
        default=AssetClass.MULTI_ASSET,
        description="Primary asset class addressed by the paper.",
    )
    rationale: str = Field(
        min_length=5,
        max_length=1000,
        description="Concise justification for screening decision.",
    )


class BacktestMetrics(BaseModel):
    """Extracted empirical strategy/model performance metrics with strict sanity bounds."""

    model_config = ConfigDict(extra="forbid")

    sharpe_ratio: float | None = Field(
        default=None,
        ge=-10.0,
        le=15.0,
        description="Annualized Sharpe ratio reported out-of-sample or net of costs.",
    )
    annualized_return_pct: float | None = Field(
        default=None,
        ge=-100.0,
        le=500.0,
        description="Annualized return / CAGR in percentage points (e.g. 14.5 for 14.5%).",
    )
    max_drawdown_pct: float | None = Field(
        default=None,
        ge=-100.0,
        le=0.0,
        description="Maximum drawdown in percentage points (negative or zero, e.g. -18.2).",
    )
    annualized_alpha_pct: float | None = Field(
        default=None,
        ge=-100.0,
        le=200.0,
        description="Factor-adjusted annualized alpha in percentage points.",
    )
    t_statistic: float | None = Field(
        default=None,
        ge=-50.0,
        le=50.0,
        description="t-statistic of the primary strategy or factor return.",
    )
    turnover_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=10000.0,
        description="Annualized portfolio turnover in percent.",
    )
    transaction_cost_bps: float | None = Field(
        default=None,
        ge=0.0,
        le=1000.0,
        description="Assumed one-way or round-trip transaction costs in basis points.",
    )
    out_of_sample_period: str | None = Field(
        default=None,
        max_length=120,
        description="Explicit out-of-sample evaluation window (e.g. '2015-01 to 2024-12').",
    )

    @field_validator("max_drawdown_pct", mode="before")
    @classmethod
    def normalize_drawdown_sign(cls, value: float | None) -> float | None:
        """Normalize positive drawdown magnitudes (e.g. 15.2) to negative (-15.2)."""
        if value is not None and value > 0:
            return -abs(value)
        return value


class DatasetDetails(BaseModel):
    """Details of empirical datasets used in the research paper."""

    model_config = ConfigDict(extra="forbid")

    universe: str = Field(
        min_length=2,
        max_length=300,
        description="Tradable universe or macro series (e.g., 'CRSP US Equities, 1990-2023').",
    )
    frequency: str = Field(
        min_length=2,
        max_length=80,
        description="Sampling frequency (e.g., 'tick', 'daily', 'monthly', 'quarterly').",
    )
    sample_start_year: int | None = Field(default=None, ge=1800, le=2100)
    sample_end_year: int | None = Field(default=None, ge=1800, le=2100)
    survivorship_bias_controlled: bool = Field(
        default=False,
        description="Whether delisted assets / point-in-time vintages were explicitly handled.",
    )

    @model_validator(mode="after")
    def validate_sample_years(self) -> DatasetDetails:
        if (
            self.sample_start_year is not None
            and self.sample_end_year is not None
            and self.sample_start_year > self.sample_end_year
        ):
            raise ValueError(
                f"sample_start_year ({self.sample_start_year}) cannot exceed "
                f"sample_end_year ({self.sample_end_year})."
            )
        return self


class TailRiskFlag(BaseModel):
    """Structured tail-risk or methodological caveat extracted from the paper."""

    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "look_ahead_bias",
        "regime_dependency",
        "liquidity_capacity",
        "overfitting_multiple_testing",
        "leverage_convexity",
        "data_snooping",
        "other",
    ]
    severity: Literal["low", "medium", "high"]
    description: str = Field(min_length=5, max_length=600)


class PaperMethodologyExtraction(BaseModel):
    """Parallel fan-out branch 1: methodology, hypothesis, and dataset structure."""

    model_config = ConfigDict(extra="forbid")

    asset_class: AssetClass
    core_hypothesis: str = Field(min_length=15, max_length=2000)
    mathematical_assumptions: list[str] = Field(min_length=1, max_length=20)
    dataset_details: DatasetDetails
    key_tickers_or_factors: list[str] = Field(default_factory=list, max_length=30)


class PaperEmpiricalExtraction(BaseModel):
    """Parallel fan-out branch 2: backtest metrics and tail-risk flags."""

    model_config = ConfigDict(extra="forbid")

    backtest_metrics: BacktestMetrics
    tail_risk_flags: list[TailRiskFlag] = Field(default_factory=list, max_length=15)
    alpha_decay_or_capacity_notes: str | None = Field(default=None, max_length=1000)


class PaperSummary(BaseModel):
    """Canonical structured extraction for an arXiv quantitative finance paper."""

    model_config = ConfigDict(extra="forbid")

    arxiv_id: str = Field(min_length=3, max_length=64)
    title: str = Field(min_length=3, max_length=500)
    authors: list[str] = Field(min_length=1)
    published_at: datetime
    publication_month: str = Field(pattern=r"^\d{4}-\d{2}$")
    asset_class: AssetClass
    citation_count: int = Field(default=0, ge=0)
    citation_velocity: float = Field(default=0.0, ge=0.0)
    core_hypothesis: str = Field(min_length=15, max_length=2000)
    mathematical_assumptions: list[str] = Field(min_length=1)
    backtest_metrics: BacktestMetrics
    dataset_details: DatasetDetails
    tail_risk_flags: list[TailRiskFlag] = Field(default_factory=list)
    key_tickers_or_factors: list[str] = Field(default_factory=list)
    alpha_decay_or_capacity_notes: str | None = None

    @field_validator("published_at", mode="before")
    @classmethod
    def ensure_utc(cls, value: datetime | str) -> datetime:
        dt = datetime.fromisoformat(value) if isinstance(value, str) else value
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)


class PaperRecord(BaseModel):
    """Full Cold Lakehouse + Hot Store persistence envelope for a processed paper."""

    model_config = ConfigDict(extra="forbid")

    paper_id: str
    summary: PaperSummary
    markdown_content: str = Field(min_length=1)
    pdf_uri: str | None = None
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    wap_batch_id: str | None = None


# ==============================================================================
# Call Recording, Diarization & Extraction Schemas
# ==============================================================================


class SpeakerTurn(BaseModel):
    """Single diarized utterance from Deepgram Nova-3 transcription."""

    model_config = ConfigDict(extra="forbid")

    speaker_id: int = Field(ge=0)
    speaker_role: SpeakerRole = SpeakerRole.UNKNOWN
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    transcript: str = Field(min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_timestamps(self) -> SpeakerTurn:
        if self.end_sec < self.start_sec:
            raise ValueError("end_sec cannot be less than start_sec.")
        return self


class GuidanceShift(BaseModel):
    """Detected change in management guidance or central bank policy forward path."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=2, max_length=200)
    direction: GuidanceDirection
    prior_stance: str | None = Field(default=None, max_length=500)
    new_stance: str = Field(min_length=5, max_length=500)
    speaker_role: SpeakerRole = SpeakerRole.EXECUTIVE


class FinancialMetricMention(BaseModel):
    """Quantitative metric or basis-point move cited on the call."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(min_length=1, max_length=120)
    value: float
    unit: str = Field(min_length=1, max_length=40, description="e.g., 'USD_M', 'bps', '%', 'x'")
    period: str | None = Field(default=None, max_length=80)
    ticker_or_entity: str | None = Field(default=None, max_length=32)


class CallClassificationResult(BaseModel):
    """Initial call relevance and routing classification."""

    model_config = ConfigDict(extra="forbid")

    is_relevant_financial_call: bool
    call_type: CallType
    asset_class: AssetClass
    primary_entities: list[str] = Field(default_factory=list, max_length=20)
    rationale: str = Field(min_length=5, max_length=600)


class CallMacroGuidanceExtraction(BaseModel):
    """Parallel fan-out branch 1: macro sentiment, guidance shifts, and tone."""

    model_config = ConfigDict(extra="forbid")

    macro_sentiment_score: float = Field(
        ge=-1.0,
        le=1.0,
        description="Normalized macro/risk sentiment from -1.0 (strongly bearish/hawkish stress) to +1.0 (bullish/accommodative).",
    )
    executive_vs_analyst_divergence: float = Field(
        ge=-1.0,
        le=1.0,
        description="Tone gap between management/central bankers and Q&A analysts (-1.0 to +1.0).",
    )
    executive_summary: str = Field(min_length=20, max_length=2500)
    guidance_shifts: list[GuidanceShift] = Field(default_factory=list, max_length=20)


class CallMetricsActionsExtraction(BaseModel):
    """Parallel fan-out branch 2: hard metrics, tickers, and analyst action items."""

    model_config = ConfigDict(extra="forbid")

    key_financial_metrics: list[FinancialMetricMention] = Field(default_factory=list, max_length=30)
    tickers_mentioned: list[str] = Field(default_factory=list, max_length=30)
    action_items: list[str] = Field(min_length=1, max_length=20)


class CallSummary(BaseModel):
    """Canonical structured extraction for earnings calls, FOMC speeches, and desk briefings."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=3, max_length=64)
    title: str = Field(min_length=3, max_length=300)
    call_type: CallType
    asset_class: AssetClass
    call_timestamp: datetime
    publication_month: str = Field(pattern=r"^\d{4}-\d{2}$")
    macro_sentiment_score: float = Field(ge=-1.0, le=1.0)
    executive_vs_analyst_divergence: float = Field(ge=-1.0, le=1.0)
    executive_summary: str = Field(min_length=20, max_length=2500)
    guidance_shifts: list[GuidanceShift] = Field(default_factory=list)
    key_financial_metrics: list[FinancialMetricMention] = Field(default_factory=list)
    tickers_mentioned: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(min_length=1)

    @field_validator("call_timestamp", mode="before")
    @classmethod
    def ensure_utc(cls, value: datetime | str) -> datetime:
        dt = datetime.fromisoformat(value) if isinstance(value, str) else value
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)


class CallRecord(BaseModel):
    """Full persistence envelope for a transcribed and extracted call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    summary: CallSummary
    speaker_turns: list[SpeakerTurn] = Field(default_factory=list)
    raw_transcript: str = Field(min_length=1)
    audio_uri: str | None = None
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    wap_batch_id: str | None = None


# ==============================================================================
# Write-Audit-Publish (WAP) & Lakehouse Metadata Schemas
# ==============================================================================


class WAPAuditResult(BaseModel):
    """Outcome of the Write-Audit-Publish validation gate before main Iceberg commit."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str
    table_name: str
    passed: bool
    record_count: int = Field(ge=0)
    violations: list[str] = Field(default_factory=list)
    audited_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SnapshotInfo(BaseModel):
    """Iceberg snapshot descriptor for lineage and look-ahead-free time travel."""

    model_config = ConfigDict(extra="forbid")

    table_name: str
    snapshot_id: int
    parent_snapshot_id: int | None = None
    committed_at: datetime
    operation: str | None = None
    summary: dict[str, str] = Field(default_factory=dict)


# ==============================================================================
# Hybrid Analyst API Request & Response Schemas
# ==============================================================================


class BriefingQueryRequest(BaseModel):
    """Request payload for hybrid pgvector + DuckDB analyst Q&A."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, max_length=2000)
    asset_class: AssetClass | None = None
    doc_type: Literal["paper", "call"] | None = None
    top_k: int = Field(default=6, ge=1, le=25)
    as_of_date: datetime | None = Field(
        default=None,
        description="Optional point-in-time cutoff to prevent look-ahead bias.",
    )
    snapshot_id: int | None = Field(
        default=None,
        description="Optional Iceberg snapshot ID for time-travel analytical queries.",
    )


class BriefingCitation(BaseModel):
    """Semantic vector match returned from pgvector HNSW retrieval."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    doc_type: Literal["paper", "call"]
    title: str
    asset_class: AssetClass
    published_at: datetime
    similarity: float = Field(ge=-1.0, le=1.0)
    excerpt: str


class AnalyticalMetricRow(BaseModel):
    """Structured aggregation row computed by DuckDB + Polars over Iceberg Parquet."""

    model_config = ConfigDict(extra="forbid")

    asset_class: str
    publication_month: str
    paper_count: int = 0
    avg_sharpe_ratio: float | None = None
    call_count: int = 0
    avg_macro_sentiment: float | None = None


class BriefingSynthesis(BaseModel):
    """Structured LLM synthesis produced by PydanticAI for analyst briefings."""

    model_config = ConfigDict(extra="forbid")

    executive_answer: str = Field(min_length=10)
    quantitative_takeaways: list[str] = Field(default_factory=list)
    risk_considerations: list[str] = Field(default_factory=list)
    confidence_level: Literal["low", "medium", "high"]


class BriefingQueryResponse(BaseModel):
    """End-to-end hybrid briefing response combining semantic RAG and DuckDB analytics."""

    model_config = ConfigDict(extra="forbid")

    query: str
    executive_answer: str
    quantitative_takeaways: list[str]
    risk_considerations: list[str]
    confidence_level: Literal["low", "medium", "high"]
    retrieval_latency_ms: float = Field(ge=0.0)
    analytics_latency_ms: float = Field(ge=0.0)
    citations: list[BriefingCitation]
    analytical_breakdown: list[AnalyticalMetricRow]
    snapshot_context: dict[str, Any] = Field(default_factory=dict)


class IngestionTriggerResponse(BaseModel):
    """Response returned after manual or scheduled ingestion execution."""

    model_config = ConfigDict(extra="forbid")

    workflow: Literal["papers", "calls"]
    status: Literal["completed", "partial", "skipped", "failed"]
    processed_count: int = Field(ge=0)
    published_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    snapshot_ids: list[int] = Field(default_factory=list)
    details: list[dict[str, Any]] = Field(default_factory=list)
