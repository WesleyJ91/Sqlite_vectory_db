from __future__ import annotations

import math
import re
import sqlite3
from typing import Any

import numpy as np

from .embed import EmbeddingProvider, normalize
from .finetune import TrainingPair

WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip().lower()


def _positive_matches_chunk(*, positive: str, chunk_text: str) -> bool:
    expected = _normalize_text(positive)
    candidate = _normalize_text(chunk_text)
    return expected in candidate or candidate in expected


def _load_chunks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT
            chunks.id AS chunk_id,
            chunks.document_id AS document_id,
            documents.title AS title,
            documents.source_path AS source_path,
            chunks.text AS text,
            chunks.heading AS heading,
            chunks.section_path AS section_path,
            chunks.page_number AS page_number
        FROM chunks
        JOIN documents ON documents.id = chunks.document_id
        ORDER BY chunks.id
        """
    ).fetchall()


def _rank_chunks_for_query(
    *,
    query: str,
    chunks: list[sqlite3.Row],
    embedder: EmbeddingProvider,
    limit: int,
) -> list[dict[str, Any]]:
    query_vector = normalize(embedder.embed(query))
    hits: list[dict[str, Any]] = []
    for row in chunks:
        chunk_vector = normalize(embedder.embed(row["text"]))
        if chunk_vector.size != query_vector.size:
            continue
        score = float(np.dot(query_vector, chunk_vector))
        if math.isnan(score):
            score = 0.0
        hits.append(
            {
                "chunk_id": int(row["chunk_id"]),
                "document_id": int(row["document_id"]),
                "title": row["title"],
                "source_path": row["source_path"],
                "heading": row["heading"],
                "section_path": row["section_path"],
                "page_number": row["page_number"],
                "text": row["text"],
                "score": score,
            }
        )

    hits.sort(key=lambda hit: (-float(hit["score"]), int(hit["chunk_id"])))
    for rank, hit in enumerate(hits, start=1):
        hit["rank"] = rank
    return hits[:limit]


def evaluate_retrieval(
    conn: sqlite3.Connection,
    pairs: list[TrainingPair],
    *,
    embedder: EmbeddingProvider,
    k_values: list[int] | tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Evaluate top-k vector retrieval by embedding chunks on the fly.

    This intentionally does not use stored database embeddings, so a tuned model
    can be measured against the current corpus before replacing the indexed
    model and rebuilding the database.
    """
    if not pairs:
        raise ValueError("at least one evaluation pair is required")
    normalized_k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not normalized_k_values:
        raise ValueError("at least one positive k value is required")

    chunks = _load_chunks(conn)
    max_k = max(normalized_k_values)
    query_summaries: list[dict[str, Any]] = []

    for pair in pairs:
        hits = _rank_chunks_for_query(query=pair.query, chunks=chunks, embedder=embedder, limit=max_k)
        found_rank = None
        for hit in hits:
            if _positive_matches_chunk(positive=pair.positive, chunk_text=str(hit["text"])):
                found_rank = int(hit["rank"])
                break
        query_summaries.append(
            {
                "query": pair.query,
                "positive": pair.positive,
                "found_rank": found_rank,
                "hits": hits,
            }
        )

    metrics: dict[str, float] = {}
    total = len(query_summaries)
    for k in normalized_k_values:
        found_within_k = [case for case in query_summaries if case["found_rank"] is not None and case["found_rank"] <= k]
        metrics[f"recall@{k}"] = len(found_within_k) / total
        metrics[f"mrr@{k}"] = sum(
            1.0 / int(case["found_rank"])
            for case in query_summaries
            if case["found_rank"] is not None and case["found_rank"] <= k
        ) / total

    return {
        "model": embedder.name,
        "embedding_dim": embedder.dim,
        "evaluated_queries": total,
        "chunk_count": len(chunks),
        "k_values": normalized_k_values,
        "metrics": metrics,
        "queries": query_summaries,
    }
