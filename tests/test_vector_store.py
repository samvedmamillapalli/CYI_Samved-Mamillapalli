from __future__ import annotations

import numpy as np
import pytest

from config import settings
from src.integration.vector_store import (
    query_similar_chunks,
    upsert_embeddings,
    upsert_reports_and_chunks,
)


def _simple_embeddings() -> np.ndarray:
    vectors = np.zeros((2, settings.EMBEDDING_DIM), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    return vectors


def test_sqlite_vector_fallback_upsert_and_query(
    isolated_sqlite_db,
    sample_report_chunks,
):
    report_counts = upsert_reports_and_chunks(sample_report_chunks)
    assert report_counts["reports"] >= 2
    assert report_counts["chunks"] >= 2

    embeddings = _simple_embeddings()
    inserted = upsert_embeddings(
        chunks=sample_report_chunks,
        embeddings=embeddings,
        source_backend="faiss",
    )
    assert inserted >= 2

    query = np.zeros(settings.EMBEDDING_DIM, dtype=np.float32)
    query[0] = 1.0
    results = query_similar_chunks(query_embedding=query, top_k=2)
    assert len(results) >= 1
    assert results[0]["doc_id"] == "irrigation_doc"
    assert "score" in results[0]


def test_upsert_embeddings_rejects_count_mismatch(sample_report_chunks):
    embeddings = np.zeros((1, settings.EMBEDDING_DIM), dtype=np.float32)
    with pytest.raises(ValueError):
        upsert_embeddings(
            chunks=sample_report_chunks,
            embeddings=embeddings,
            source_backend="faiss",
        )


def test_pgvector_payload_path_if_available():
    import src.integration.vector_store as vector_store

    if not (vector_store.IS_POSTGRES and vector_store.HAS_PGVECTOR):
        pytest.skip("pgvector backend is not enabled in this environment")

    vector = np.zeros(settings.EMBEDDING_DIM, dtype=np.float32)
    payload = vector_store._embedding_payload(vector)
    assert isinstance(payload, list)
    assert len(payload) == settings.EMBEDDING_DIM
