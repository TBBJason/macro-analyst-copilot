from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
import psycopg
from pgvector.psycopg import register_vector, register_vector_async

from config import Settings
from schemas.models import AssetClass, BriefingCitation


def chunk_text(
    text: str, chunk_size: int = 1200, chunk_overlap: int = 200
) -> list[str]:
    """Split Markdown or transcript text into overlapping character chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


class EmbeddingClient:
    """Generates dense embeddings via OpenAI-compatible REST API with deterministic fallback."""

    def __init__(self, settings: Settings) -> None:
        self.api_key = settings.openai_api_key
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.api_base = settings.embedding_api_base.rstrip("/")

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if not self.api_key or self.api_key.startswith("sk-your-"):
            return [self._deterministic_hash_embedding(t) for t in texts]

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.api_base}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            payload = resp.json()
            ordered = sorted(payload["data"], key=lambda item: item["index"])
            return [item["embedding"] for item in ordered]

    def _deterministic_hash_embedding(self, text: str) -> list[float]:
        """Normalized deterministic fallback vector for local tests without API keys."""
        vec = [0.0] * self.dim
        tokens = text.lower().split()
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class HybridVectorStore:
    """Hot Layer PostgreSQL + pgvector HNSW store for sub-50ms semantic RAG."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dsn = settings.postgres_dsn
        self.dim = settings.embedding_dim
        self.embedder = EmbeddingClient(settings)

    def initialize_schema(self) -> None:
        """Create `vector` extension, `document_chunks` table, and HNSW cosine index."""
        ddl = f"""
        CREATE EXTENSION IF NOT EXISTS vector;

        CREATE TABLE IF NOT EXISTS document_chunks (
            id BIGSERIAL PRIMARY KEY,
            doc_id TEXT NOT NULL,
            doc_type TEXT NOT NULL CHECK (doc_type IN ('paper', 'call')),
            title TEXT NOT NULL,
            asset_class TEXT NOT NULL,
            published_at TIMESTAMPTZ NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding vector({self.dim}) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (doc_id, chunk_index)
        );

        CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
            ON document_chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = {self.settings.pgvector_hnsw_m}, ef_construction = {self.settings.pgvector_hnsw_ef_construction});

        CREATE INDEX IF NOT EXISTS idx_document_chunks_filters
            ON document_chunks (doc_type, asset_class, published_at DESC);
        """
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute(ddl)
            register_vector(conn)

    async def upsert_document(
        self,
        *,
        doc_id: str,
        doc_type: Literal["paper", "call"],
        title: str,
        asset_class: AssetClass,
        published_at: datetime,
        full_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Chunk document text, embed batches, and upsert into pgvector HNSW table."""
        chunks = chunk_text(full_text)
        if not chunks:
            return 0

        embeddings = await self.embedder.embed_texts(chunks)
        meta_json = json.dumps(metadata or {})
        pub_utc = (
            published_at.replace(tzinfo=timezone.utc)
            if published_at.tzinfo is None
            else published_at.astimezone(timezone.utc)
        )

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            await register_vector_async(conn)
            async with conn.cursor() as cur:
                for idx, (chunk, vec) in enumerate(zip(chunks, embeddings)):
                    await cur.execute(
                        """
                        INSERT INTO document_chunks (
                            doc_id, doc_type, title, asset_class, published_at,
                            chunk_index, content, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                        ON CONFLICT (doc_id, chunk_index) DO UPDATE SET
                            title = EXCLUDED.title,
                            asset_class = EXCLUDED.asset_class,
                            published_at = EXCLUDED.published_at,
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            doc_id,
                            doc_type,
                            title,
                            asset_class.value,
                            pub_utc,
                            idx,
                            chunk,
                            meta_json,
                            vec,
                        ),
                    )
            await conn.commit()
        return len(chunks)

    async def semantic_search(
        self,
        *,
        query: str,
        top_k: int = 6,
        asset_class: AssetClass | None = None,
        doc_type: Literal["paper", "call"] | None = None,
        as_of_date: datetime | None = None,
    ) -> tuple[list[BriefingCitation], float]:
        """Run HNSW cosine similarity search with optional point-in-time filtering."""
        t0 = time.perf_counter()
        query_vec = (await self.embedder.embed_texts([query]))[0]

        clauses = ["TRUE"]
        params: list[Any] = [query_vec]
        if asset_class is not None:
            clauses.append("asset_class = %s")
            params.append(asset_class.value)
        if doc_type is not None:
            clauses.append("doc_type = %s")
            params.append(doc_type)
        if as_of_date is not None:
            cutoff = (
                as_of_date.replace(tzinfo=timezone.utc)
                if as_of_date.tzinfo is None
                else as_of_date.astimezone(timezone.utc)
            )
            clauses.append("published_at <= %s")
            params.append(cutoff)

        where_sql = " AND ".join(clauses)
        params.extend([query_vec, top_k])

        sql = f"""
        SELECT
            doc_id,
            doc_type,
            title,
            asset_class,
            published_at,
            1 - (embedding <=> %s::vector) AS similarity,
            content
        FROM document_chunks
        WHERE {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """

        citations: list[BriefingCitation] = []
        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            await register_vector_async(conn)
            async with conn.cursor() as cur:
                await cur.execute(
                    f"SET LOCAL hnsw.ef_search = {int(self.settings.pgvector_hnsw_ef_search)};"
                )
                await cur.execute(sql, params)
                rows = await cur.fetchall()

        for row in rows:
            citations.append(
                BriefingCitation(
                    doc_id=row[0],
                    doc_type=row[1],
                    title=row[2],
                    asset_class=AssetClass(row[3]),
                    published_at=row[4],
                    similarity=float(max(-1.0, min(1.0, row[5]))),
                    excerpt=row[6],
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return citations, elapsed_ms
