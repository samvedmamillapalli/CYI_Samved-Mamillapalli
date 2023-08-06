"""
src/integration/vector_store.py

Persistent vector-table support for report chunk embeddings.

Design intent:
- FAISS remains the primary local ANN experiment/retrieval index.
- This module adds persistent vector-table storage (PostgreSQL + pgvector
  when available) and a fallback JSON representation for SQLite/local runs.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from config import logger, settings
from src.integration.database import (
    IS_POSTGRES,
    HAS_PGVECTOR,
    engine,
    ResearchReport,
    ReportChunkRecord,
    ReportEmbedding,
)
from src.nlp.report_parser import ReportChunk
from src.integration.data_contracts import validate_embedding_matrix


_insert = pg_insert if IS_POSTGRES else sqlite_insert


def _embedding_payload(vector: np.ndarray) -> Any:
    arr = np.asarray(vector, dtype=np.float32)
    if HAS_PGVECTOR:
        return arr.tolist()
    return json.dumps(arr.tolist())


def upsert_reports_and_chunks(chunks: list[ReportChunk]) -> dict[str, int]:
    if not chunks:
        return {"reports": 0, "chunks": 0}

    report_rows: dict[str, dict[str, Any]] = {}
    chunk_rows: list[dict[str, Any]] = []

    for c in chunks:
        meta = dict(c.metadata)
        report_rows[c.doc_id] = {
            "doc_id": c.doc_id,
            "title": meta.get("title"),
            "authors": meta.get("authors"),
            "year": meta.get("year"),
            "doi": meta.get("doi"),
            "source_path": meta.get("source_path"),
        }
        chunk_rows.append(
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "text": c.text,
            }
        )

    with engine.begin() as conn:
        report_stmt = _insert(ResearchReport).values(list(report_rows.values()))
        chunk_stmt = _insert(ReportChunkRecord).values(chunk_rows)

        if IS_POSTGRES:
            report_stmt = report_stmt.on_conflict_do_update(
                index_elements=["doc_id"],
                set_={
                    "title": report_stmt.excluded.title,
                    "authors": report_stmt.excluded.authors,
                    "year": report_stmt.excluded.year,
                    "doi": report_stmt.excluded.doi,
                    "source_path": report_stmt.excluded.source_path,
                },
            )
            chunk_stmt = chunk_stmt.on_conflict_do_update(
                index_elements=["doc_id", "chunk_id"],
                set_={"text": chunk_stmt.excluded.text},
            )
        else:
            report_stmt = report_stmt.prefix_with("OR REPLACE")
            chunk_stmt = chunk_stmt.prefix_with("OR REPLACE")

        reports_result = conn.execute(report_stmt)
        chunks_result = conn.execute(chunk_stmt)

    return {
        "reports": int(reports_result.rowcount or 0),
        "chunks": int(chunks_result.rowcount or 0),
    }


def upsert_embeddings(
    chunks: list[ReportChunk],
    embeddings: np.ndarray,
    embedding_model: str | None = None,
    source_backend: str = "faiss",
) -> int:
    if not chunks:
        return 0

    check = validate_embedding_matrix(embeddings, expected_dim=settings.EMBEDDING_DIM)
    if not check["valid"]:
        raise ValueError("Embedding validation failed: " + "; ".join(check["errors"]))

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk/embedding count mismatch: chunks={len(chunks)} embeddings={len(embeddings)}"
        )

    model_name = embedding_model or settings.EMBEDDING_MODEL_NAME
    rows: list[dict[str, Any]] = []

    for chunk, vector in zip(chunks, embeddings):
        rows.append(
            {
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "embedding_model": model_name,
                "embedding_dim": int(embeddings.shape[1]),
                "embedding": _embedding_payload(vector),
                "source_backend": source_backend,
                "chunk_metadata_json": dict(chunk.metadata),
            }
        )

    with engine.begin() as conn:
        stmt = _insert(ReportEmbedding).values(rows)
        if IS_POSTGRES:
            stmt = stmt.on_conflict_do_update(
                index_elements=["doc_id", "chunk_id", "embedding_model"],
                set_={
                    "embedding_dim": stmt.excluded.embedding_dim,
                    "embedding": stmt.excluded.embedding,
                    "source_backend": stmt.excluded.source_backend,
                    "chunk_metadata_json": stmt.excluded.chunk_metadata_json,
                },
            )
        else:
            stmt = stmt.prefix_with("OR REPLACE")

        result = conn.execute(stmt)
    return int(result.rowcount or 0)


def query_similar_chunks(
    query_embedding: np.ndarray,
    embedding_model: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    model_name = embedding_model or settings.EMBEDDING_MODEL_NAME
    vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)

    if vec.shape[0] != settings.EMBEDDING_DIM:
        raise ValueError(
            f"Query embedding dim mismatch: expected {settings.EMBEDDING_DIM}, got {vec.shape[0]}"
        )

    if IS_POSTGRES and HAS_PGVECTOR:
        vector_literal = "[" + ",".join(f"{float(x):.8f}" for x in vec.tolist()) + "]"
        sql = text(
            """
            SELECT
                e.doc_id,
                e.chunk_id,
                c.text,
                r.title,
                r.year,
                r.doi,
                1 - (e.embedding <=> CAST(:query_vec AS vector)) AS score
            FROM report_embeddings e
            JOIN report_chunks c ON c.doc_id = e.doc_id AND c.chunk_id = e.chunk_id
            JOIN research_reports r ON r.doc_id = e.doc_id
            WHERE e.embedding_model = :model_name
            ORDER BY e.embedding <=> CAST(:query_vec AS vector)
            LIMIT :top_k
            """
        )
        with engine.begin() as conn:
            rows = conn.execute(
                sql, {"query_vec": vector_literal, "model_name": model_name, "top_k": int(top_k)}
            ).mappings()
            return [dict(row) for row in rows]

    sql = text(
        """
        SELECT e.doc_id, e.chunk_id, e.embedding, c.text, r.title, r.year, r.doi
        FROM report_embeddings e
        JOIN report_chunks c ON c.doc_id = e.doc_id AND c.chunk_id = e.chunk_id
        JOIN research_reports r ON r.doc_id = e.doc_id
        WHERE e.embedding_model = :model_name
        """
    )

    with engine.begin() as conn:
        rows = [dict(row) for row in conn.execute(sql, {"model_name": model_name}).mappings()]

    if not rows:
        return []

    q = vec / (np.linalg.norm(vec) + 1e-12)
    scored: list[dict[str, Any]] = []
    for row in rows:
        emb = np.asarray(json.loads(row["embedding"]), dtype=np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        score = float(np.dot(q, emb))
        scored.append(
            {
                "doc_id": row["doc_id"],
                "chunk_id": row["chunk_id"],
                "text": row["text"],
                "title": row["title"],
                "year": row["year"],
                "doi": row["doi"],
                "score": score,
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[: max(1, int(top_k))]


def log_vector_backend_status() -> None:
    if IS_POSTGRES and HAS_PGVECTOR:
        logger.info("Vector backend: PostgreSQL + pgvector")
    elif IS_POSTGRES:
        logger.warning("Vector backend: PostgreSQL without pgvector (JSON fallback embeddings)")
    else:
        logger.info("Vector backend: SQLite JSON embedding fallback (FAISS remains primary retrieval index)")
