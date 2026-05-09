"""
src/api/routes/search.py

Endpoints for NLP-based semantic search over research reports.

POST /search/reports
  Input:  natural-language query
  Output: top-k most relevant research report chunks with metadata
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import logger, settings
from src.nlp.similarity_search import SimilaritySearcher
from src.nlp.embeddings import EmbeddingGenerator

router = APIRouter()

# ---- Lazy index loading ------------------------------------------- #

_searcher_cache: dict[str, Any] = {}

def _get_searcher() -> SimilaritySearcher:
    if "searcher" not in _searcher_cache:
        try:
            _searcher_cache["searcher"] = SimilaritySearcher.load("data/processed")
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="FAISS index not found. Run: python -m src.nlp.build_index",
            )
    return _searcher_cache["searcher"]


# ---- Request / Response schemas ----------------------------------- #

class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        example="effect of nitrogen fertilizer on corn yield",
    )
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResult(BaseModel):
    score: float
    doc_id: str
    chunk_id: int
    text: str
    title: str | None = None
    year: int | None = None
    doi: str | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


# ---- Endpoints ---------------------------------------------------- #

@router.post("/reports", response_model=SearchResponse)
def search_reports(request: SearchRequest):
    """
    Semantically search 1,500+ indexed agricultural research reports.

    Returns the most relevant excerpts ranked by embedding similarity.
    Powered by FAISS + sentence-transformers.
    """
    searcher = _get_searcher()
    raw_results = searcher.search(request.query, top_k=request.top_k)

    results = [
        SearchResult(
            score    = r["score"],
            doc_id   = r["doc_id"],
            chunk_id = r["chunk_id"],
            text     = r["text"],
            title    = r.get("title"),
            year     = r.get("year"),
            doi      = r.get("doi"),
        )
        for r in raw_results
    ]

    logger.info(f"Search: '{request.query[:60]}' → {len(results)} results")
    return SearchResponse(query=request.query, results=results)
