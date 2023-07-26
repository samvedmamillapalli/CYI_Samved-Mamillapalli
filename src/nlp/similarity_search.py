"""
src/nlp/similarity_search.py

FAISS-based semantic similarity search over agricultural research reports.

Workflow:
  1. Parse research reports → ReportChunk list
  2. Embed chunks → float32 numpy array
  3. Build FAISS index → saved to disk
  4. At query time: embed query → search index → return top-k chunks

Index type: IndexFlatIP (exact inner-product / cosine similarity on L2-normalized vectors)
For very large corpora (>1M chunks), swap to IndexIVFFlat with nlist tuning.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from config import logger, settings
from src.nlp.report_parser import ReportChunk
from src.nlp.embeddings import EmbeddingGenerator


# ------------------------------------------------------------------ #
# Index builder
# ------------------------------------------------------------------ #

class FAISSIndexBuilder:
    """
    Builds and saves a FAISS similarity index over report chunks.

    Usage
    -----
    builder = FAISSIndexBuilder()
    builder.build(chunks)          # embed + index
    builder.save("data/processed") # saves .bin + .meta.json
    """

    def __init__(self, embedding_generator: EmbeddingGenerator | None = None) -> None:
        self._embedder = embedding_generator or EmbeddingGenerator()
        self._index: faiss.Index | None = None
        self._chunks: list[ReportChunk] = []

    def build(self, chunks: list[ReportChunk]) -> "FAISSIndexBuilder":
        logger.info(f"Building FAISS index over {len(chunks)} chunks")
        self._chunks = chunks
        embeddings = self._embedder.embed_chunks(chunks)

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)   # inner product = cosine on L2-normed vecs
        self._index.add(embeddings)
        logger.info(f"FAISS index built | vectors={self._index.ntotal} | dim={dim}")
        return self

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self._index is None:
            raise RuntimeError("Cannot save FAISS index before build().")

        index_path = directory / "faiss_index.bin"
        meta_path  = directory / "faiss_index.meta.json"

        faiss.write_index(self._index, str(index_path))

        # Save chunk metadata alongside the index
        meta = [
            {"doc_id": c.doc_id, "chunk_id": c.chunk_id, "text": c.text, **c.metadata}
            for c in self._chunks
        ]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.info(f"FAISS index saved → {index_path}")
        logger.info(f"Chunk metadata saved → {meta_path}")


# ------------------------------------------------------------------ #
# Similarity searcher
# ------------------------------------------------------------------ #

class SimilaritySearcher:
    """
    Performs semantic similarity search against a pre-built FAISS index.

    Usage
    -----
    searcher = SimilaritySearcher.load("data/processed")
    results  = searcher.search("impact of irrigation on corn yield", top_k=5)
    """

    def __init__(
        self,
        index: faiss.Index,
        chunks_meta: list[dict],
        embedder: EmbeddingGenerator,
    ) -> None:
        self._index = index
        self._meta  = chunks_meta
        self._embedder = embedder

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: EmbeddingGenerator | None = None,
    ) -> "SimilaritySearcher":
        directory = Path(directory)
        index_path = directory / "faiss_index.bin"
        meta_path  = directory / "faiss_index.meta.json"

        index  = faiss.read_index(str(index_path))
        meta   = json.loads(meta_path.read_text(encoding="utf-8"))
        logger.info(f"FAISS index loaded ← {index_path} ({index.ntotal} vectors)")

        return cls(index=index, chunks_meta=meta, embedder=embedder or EmbeddingGenerator())

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Return the top-k most semantically similar chunks to the query.

        Returns
        -------
        List of dicts with keys: score, doc_id, chunk_id, text, + metadata fields
        Sorted by score descending (higher = more similar).
        """
        top_k = max(1, min(top_k, self._index.ntotal if self._index.ntotal > 0 else 1))
        query_vec = self._embedder.embed_query(query)
        scores, indices = self._index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            entry = {"score": float(score), **self._meta[idx]}
            results.append(entry)

        logger.debug(
            f"Query: '{query[:60]}...' | top-{top_k} scores: "
            + str([f"{r['score']:.3f}" for r in results])
        )
        return results


# ------------------------------------------------------------------ #
# Convenience script: build index from a report directory
# ------------------------------------------------------------------ #

def build_index(
    report_dir: str | Path = "data/external/research_reports",
    output_dir: str | Path = "data/processed",
) -> None:
    """
    Parse all reports in report_dir, embed them, and save a FAISS index.

    Run with: python -m src.nlp.build_index
    """
    from src.nlp.report_parser import PlainTextReportParser

    parser   = PlainTextReportParser(chunk_size=800, chunk_overlap=150)
    chunks   = parser.parse_directory(report_dir)

    if not chunks:
        logger.warning(
            f"No reports found in {report_dir}; falling back to docs/ and reports/paper for demo index."
        )
        fallback_chunks: list[ReportChunk] = []
        for fallback_dir in (Path("docs"), Path("reports/paper")):
            if fallback_dir.exists():
                fallback_chunks.extend(parser.parse_directory(fallback_dir))
        chunks = fallback_chunks

    if not chunks:
        raise RuntimeError(
            "No text reports found to index. Add .txt/.md reports to data/external/research_reports."
        )

    embedder = EmbeddingGenerator()
    builder  = FAISSIndexBuilder(embedding_generator=embedder)
    builder.build(chunks).save(output_dir)
    logger.info("Index build complete.")
