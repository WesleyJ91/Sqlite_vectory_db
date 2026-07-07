from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass

import numpy as np

from .embed import EmbeddingProvider, blob_to_vector, normalize


@dataclass(frozen=True)
class SearchResult:
    chunk_id: int
    document_id: int
    title: str
    source_path: str
    text: str
    heading: str | None
    section_path: str | None
    page_number: int | None
    score: float
    keyword_score: float = 0.0
    vector_score: float = 0.0
    embedding_model: str | None = None
    embedding_dim: int | None = None


def _row_to_result(row: sqlite3.Row, *, score: float, keyword_score: float = 0.0, vector_score: float = 0.0) -> SearchResult:
    return SearchResult(
        chunk_id=int(row["chunk_id"]),
        document_id=int(row["document_id"]),
        title=row["title"],
        source_path=row["source_path"],
        text=row["text"],
        heading=row["heading"],
        section_path=row["section_path"],
        page_number=row["page_number"],
        score=float(score),
        keyword_score=float(keyword_score),
        vector_score=float(vector_score),
        embedding_model=row["embedding_model"] if "embedding_model" in row.keys() else None,
        embedding_dim=int(row["embedding_dim"]) if "embedding_dim" in row.keys() and row["embedding_dim"] is not None else None,
    )


def keyword_search(conn: sqlite3.Connection, query: str, limit: int = 10) -> list[SearchResult]:
    rows = conn.execute(
        """
        SELECT
            chunks.id AS chunk_id,
            chunks.document_id AS document_id,
            documents.title AS title,
            documents.source_path AS source_path,
            chunks.text AS text,
            chunks.heading AS heading,
            chunks.section_path AS section_path,
            chunks.page_number AS page_number,
            chunks.embedding_model AS embedding_model,
            chunks.embedding_dim AS embedding_dim,
            bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks ON chunks.id = chunks_fts.rowid
        JOIN documents ON documents.id = chunks.document_id
        WHERE chunks_fts MATCH ?
        ORDER BY bm25_score
        LIMIT ?
        """,
        (query, limit),
    ).fetchall()

    results = []
    for row in rows:
        # SQLite FTS5 bm25 is lower-is-better and often negative. Convert to a
        # positive score for easier rank merging.
        keyword_score = 1.0 / (1.0 + max(0.0, float(row["bm25_score"])))
        if float(row["bm25_score"]) < 0:
            keyword_score = 1.0 + abs(float(row["bm25_score"]))
        results.append(_row_to_result(row, score=keyword_score, keyword_score=keyword_score))
    return results


def vector_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    embedder: EmbeddingProvider,
    limit: int = 10,
    candidate_ids: set[int] | None = None,
) -> list[SearchResult]:
    query_vector = normalize(embedder.embed(query))
    params: tuple[object, ...] = ()
    where = "WHERE chunks.embedding IS NOT NULL"
    if candidate_ids:
        placeholders = ",".join("?" for _ in candidate_ids)
        where += f" AND chunks.id IN ({placeholders})"
        params = tuple(candidate_ids)

    rows = conn.execute(
        f"""
        SELECT
            chunks.id AS chunk_id,
            chunks.document_id AS document_id,
            documents.title AS title,
            documents.source_path AS source_path,
            chunks.text AS text,
            chunks.heading AS heading,
            chunks.section_path AS section_path,
            chunks.page_number AS page_number,
            chunks.embedding_model AS embedding_model,
            chunks.embedding_dim AS embedding_dim,
            chunks.embedding AS embedding
        FROM chunks
        JOIN documents ON documents.id = chunks.document_id
        {where}
        """,
        params,
    ).fetchall()

    results = []
    for row in rows:
        vector = blob_to_vector(row["embedding"])
        if vector.size != query_vector.size:
            continue
        # Embeddings are already normalized; dot product is cosine similarity.
        vector_score = float(np.dot(query_vector, vector))
        if math.isnan(vector_score):
            vector_score = 0.0
        results.append(_row_to_result(row, score=vector_score, vector_score=vector_score))

    results.sort(key=lambda result: result.score, reverse=True)
    return results[:limit]


def _normalize_scores(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    min_score = min(scores.values())
    if max_score == min_score:
        return {key: 1.0 for key in scores}
    return {key: (value - min_score) / (max_score - min_score) for key, value in scores.items()}


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    embedder: EmbeddingProvider,
    limit: int = 10,
    keyword_weight: float = 0.60,
    vector_weight: float = 0.40,
) -> list[SearchResult]:
    keyword_results = keyword_search(conn, query, limit=max(limit * 5, 25))
    candidate_ids = {result.chunk_id for result in keyword_results} or None
    vector_results = vector_search(
        conn,
        query,
        embedder=embedder,
        limit=max(limit * 5, 25),
        candidate_ids=candidate_ids,
    )

    by_id: dict[int, SearchResult] = {}
    keyword_scores = {result.chunk_id: result.keyword_score for result in keyword_results}
    vector_scores = {result.chunk_id: result.vector_score for result in vector_results}
    keyword_norm = _normalize_scores(keyword_scores)
    vector_norm = _normalize_scores(vector_scores)

    for result in [*keyword_results, *vector_results]:
        by_id[result.chunk_id] = result

    merged = []
    for chunk_id, result in by_id.items():
        keyword_score = keyword_scores.get(chunk_id, 0.0)
        vector_score = vector_scores.get(chunk_id, 0.0)
        final_score = keyword_weight * keyword_norm.get(chunk_id, 0.0) + vector_weight * vector_norm.get(chunk_id, 0.0)
        merged.append(
            SearchResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                title=result.title,
                source_path=result.source_path,
                text=result.text,
                heading=result.heading,
                section_path=result.section_path,
                page_number=result.page_number,
                score=final_score,
                keyword_score=keyword_score,
                vector_score=vector_score,
                embedding_model=result.embedding_model,
                embedding_dim=result.embedding_dim,
            )
        )

    merged.sort(key=lambda result: result.score, reverse=True)
    return merged[:limit]
