from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import arxiv
import httpx
from docling.document_converter import DocumentConverter

from config import Settings

logger = logging.getLogger(__name__)

SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1/paper"


@dataclass(slots=True)
class ArxivCandidate:
    """Metadata and signal metrics for a candidate arXiv research paper."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published_at: datetime
    pdf_url: str
    categories: list[str]
    citation_count: int = 0
    influential_citation_count: int = 0
    citation_velocity: float = 0.0
    local_pdf_path: Path | None = None


def clean_arxiv_id(raw_id: str) -> str:
    """Extract canonical arXiv identifier without version suffix (e.g. '2401.12345')."""
    tail = raw_id.rstrip("/").split("/")[-1]
    return re.sub(r"v\d+$", "", tail)


def compute_citation_velocity(
    citation_count: int,
    published_at: datetime,
    recent_citations_year: int | None = None,
    now: datetime | None = None,
) -> float:
    """Compute annualized citation velocity (citations/year), favoring recent velocity."""
    ref_now = now or datetime.now(timezone.utc)
    pub_utc = (
        published_at.replace(tzinfo=timezone.utc)
        if published_at.tzinfo is None
        else published_at.astimezone(timezone.utc)
    )
    age_years = max(0.25, (ref_now - pub_utc).total_seconds() / (365.25 * 86400.0))
    overall_rate = citation_count / age_years
    if recent_citations_year is not None and recent_citations_year > 0:
        return round(max(overall_rate, float(recent_citations_year)), 3)
    return round(overall_rate, 3)


def parse_pdf_to_markdown(pdf_path: Path) -> str:
    """Parse a PDF locally via Docling, preserving LaTeX equations and financial tables."""
    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    return result.document.export_to_markdown()


class ArxivResearchClient:
    """Polls arXiv, enriches with Semantic Scholar citation velocity, and parses PDFs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pdf_dir = settings.data_dir / "pdfs"
        self.pdf_dir.mkdir(parents=True, exist_ok=True)

    def fetch_arxiv_candidates(
        self,
        query: str | None = None,
        max_results: int | None = None,
    ) -> list[ArxivCandidate]:
        """Query the arXiv API synchronously (wrapped in threadpool by async callers)."""
        search_query = query or self.settings.arxiv_query
        limit = max_results or self.settings.arxiv_max_results

        client = arxiv.Client(page_size=min(limit, 50), delay_seconds=3.0, num_retries=3)
        search = arxiv.Search(
            query=search_query,
            max_results=limit,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        candidates: list[ArxivCandidate] = []
        for entry in client.results(search):
            cid = clean_arxiv_id(entry.entry_id)
            pub_dt = entry.published
            if pub_dt.tzinfo is None:
                pub_dt = pub_dt.replace(tzinfo=timezone.utc)
            candidates.append(
                ArxivCandidate(
                    arxiv_id=cid,
                    title=" ".join(entry.title.split()),
                    abstract=" ".join(entry.summary.split()),
                    authors=[a.name for a in entry.authors] or ["Unknown"],
                    published_at=pub_dt.astimezone(timezone.utc),
                    pdf_url=entry.pdf_url or f"https://arxiv.org/pdf/{cid}.pdf",
                    categories=list(entry.categories),
                )
            )
        return candidates

    async def enrich_with_semantic_scholar(
        self, candidate: ArxivCandidate
    ) -> ArxivCandidate:
        """Query Semantic Scholar Graph API for citation count and citation velocity."""
        headers: dict[str, str] = {}
        if self.settings.semantic_scholar_api_key:
            headers["x-api-key"] = self.settings.semantic_scholar_api_key

        url = f"{SEMANTIC_SCHOLAR_BASE}/ARXIV:{candidate.arxiv_id}"
        params = {
            "fields": "citationCount,influentialCitationCount,citations.year"
        }

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, params=params, headers=headers)
                if resp.status_code == 404:
                    return candidate
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            logger.warning(
                "Semantic Scholar enrichment failed for %s: %s",
                candidate.arxiv_id,
                exc,
            )
            return candidate

        citations_total = int(data.get("citationCount") or 0)
        influential = int(data.get("influentialCitationCount") or 0)
        current_year = datetime.now(timezone.utc).year
        recent_count = sum(
            1
            for c in (data.get("citations") or [])
            if isinstance(c, dict) and (c.get("year") or 0) >= current_year - 1
        )

        candidate.citation_count = citations_total
        candidate.influential_citation_count = influential
        candidate.citation_velocity = compute_citation_velocity(
            citation_count=citations_total,
            published_at=candidate.published_at,
            recent_citations_year=recent_count,
        )
        return candidate

    async def poll_and_filter(
        self,
        *,
        query: str | None = None,
        max_results: int | None = None,
        min_citation_velocity: float | None = None,
    ) -> list[ArxivCandidate]:
        """Poll arXiv, enrich with Semantic Scholar, and filter low-signal papers."""
        candidates = await asyncio.to_thread(
            self.fetch_arxiv_candidates, query, max_results
        )
        enriched = await asyncio.gather(
            *(self.enrich_with_semantic_scholar(c) for c in candidates)
        )
        threshold = (
            self.settings.min_citation_velocity
            if min_citation_velocity is None
            else min_citation_velocity
        )
        return [c for c in enriched if c.citation_velocity >= threshold]

    async def download_and_parse_pdf(self, candidate: ArxivCandidate) -> str:
        """Download arXiv PDF and convert to LaTeX-preserving Markdown with Docling."""
        safe_name = candidate.arxiv_id.replace("/", "_")
        pdf_path = self.pdf_dir / f"{safe_name}.pdf"

        if not pdf_path.exists():
            async with httpx.AsyncClient(
                timeout=60.0, follow_redirects=True
            ) as client:
                resp = await client.get(candidate.pdf_url)
                resp.raise_for_status()
                pdf_path.write_bytes(resp.content)

        candidate.local_pdf_path = pdf_path
        markdown = await asyncio.to_thread(parse_pdf_to_markdown, pdf_path)
        return markdown
