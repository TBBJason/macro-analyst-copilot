from __future__ import annotations

import os
from typing import TypeVar

from pydantic import BaseModel
from pydantic_ai import Agent

from config import Settings
from schemas.models import (
    BriefingSynthesis,
    CallClassificationResult,
    CallMacroGuidanceExtraction,
    CallMetricsActionsExtraction,
    PaperEmpiricalExtraction,
    PaperMethodologyExtraction,
    PaperScreeningResult,
)

T = TypeVar("T", bound=BaseModel)


def configure_provider_env(settings: Settings) -> None:
    """Propagate API keys from Settings so PydanticAI model providers resolve them."""
    if settings.openai_api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key
    if settings.anthropic_api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key


def build_structured_agent(
    *,
    model: str,
    output_type: type[T],
    instructions: str,
) -> Agent[None, T]:
    """Create a strict PydanticAI Agent bound to a Pydantic v2 output model."""
    return Agent(
        model=model,
        output_type=output_type,
        instructions=instructions,
        retries=2,
    )


async def run_structured_agent(agent: Agent[None, T], prompt: str) -> T:
    """Execute a PydanticAI agent and return its validated structured output."""
    result = await agent.run(prompt)
    return result.output


class CopilotAgentRegistry:
    """Factory and registry of PydanticAI extraction and synthesis agents."""

    def __init__(self, settings: Settings) -> None:
        configure_provider_env(settings)
        self.model = settings.llm_model

        self.paper_screener = build_structured_agent(
            model=self.model,
            output_type=PaperScreeningResult,
            instructions=(
                "You are a senior quantitative portfolio researcher. Screen arXiv papers "
                "for empirical relevance to systematic trading, asset pricing, macroeconomics, "
                "or financial risk management. Reject purely theoretical math/CS papers with "
                "no financial datasets or empirical backtests."
            ),
        )

        self.paper_methodology = build_structured_agent(
            model=self.model,
            output_type=PaperMethodologyExtraction,
            instructions=(
                "Extract the paper's core economic/quantitative hypothesis, explicit mathematical "
                "and statistical assumptions, primary asset class, and dataset details. Preserve "
                "LaTeX formulas concisely when stating assumptions. Do not invent sample years."
            ),
        )

        self.paper_empirical = build_structured_agent(
            model=self.model,
            output_type=PaperEmpiricalExtraction,
            instructions=(
                "Extract empirical backtest metrics (Sharpe ratio, annualized return %, max drawdown %, "
                "alpha %, t-statistic, turnover %, transaction cost assumptions in bps, out-of-sample window) "
                "and flag methodological tail risks (look-ahead bias, regime dependency, liquidity capacity, "
                "multiple testing/overfitting). Only report metrics explicitly present in the paper; use null if absent."
            ),
        )

        self.call_classifier = build_structured_agent(
            model=self.model,
            output_type=CallClassificationResult,
            instructions=(
                "Classify whether the transcript is a relevant financial, earnings, central bank (FOMC), "
                "or macro trading desk call, and identify its call type and primary asset class."
            ),
        )

        self.call_macro_guidance = build_structured_agent(
            model=self.model,
            output_type=CallMacroGuidanceExtraction,
            instructions=(
                "Analyze a speaker-diarized financial call transcript. Compute macro_sentiment_score in [-1.0, 1.0], "
                "measure executive_vs_analyst_divergence in [-1.0, 1.0], write a crisp executive summary, and "
                "extract all forward guidance or policy stance shifts."
            ),
        )

        self.call_metrics_actions = build_structured_agent(
            model=self.model,
            output_type=CallMetricsActionsExtraction,
            instructions=(
                "Extract every concrete numerical financial metric mentioned (EBITDA, margin, bps, Sharpe, guidance ranges), "
                "tickers/entities referenced, and actionable follow-up items for a macro/quant trading desk."
            ),
        )

        self.briefing_synthesizer = build_structured_agent(
            model=self.model,
            output_type=BriefingSynthesis,
            instructions=(
                "You are an autonomous Quant & Macro Analyst Copilot. Synthesize semantic document citations "
                "and DuckDB Iceberg lakehouse metrics into a concise, institutional-grade briefing. "
                "Never extrapolate numbers not present in the provided context."
            ),
        )
