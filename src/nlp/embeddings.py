"""
src/nlp/embeddings.py

Generates dense vector embeddings for research report chunks using
sentence-transformers (HuggingFace). These embeddings power the
FAISS similarity search index.

Model default: "sentence-transformers/all-MiniLM-L6-v2"
  - 384-dimensional embeddings
  - Fast inference; strong semantic similarity performance
  - Can swap for a larger agricultural-domain fine-tuned model
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from config import logger, settings
from src.nlp.report_parser import ReportChunk

# Kept for test patching; imported lazily in __init__.
SentenceTransformer = None


class EmbeddingGenerator:
    """
    Wraps a SentenceTransformer model to batch-embed report chunks.

    Parameters
    ----------
    model_name  : HuggingFace model identifier
    batch_size  : number of texts per forward pass
    show_progress: display tqdm progress bar during encoding
    """

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.batch_size = batch_size
        self.show_progress = show_progress
        self._fallback = False
        self._fallback_vectorizer: HashingVectorizer | None = None

        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            global SentenceTransformer
            if SentenceTransformer is None:
                from sentence_transformers import SentenceTransformer as _SentenceTransformer
                SentenceTransformer = _SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self.embedding_dim: int = self._model.get_sentence_embedding_dimension()
            logger.info(f"Embedding dimension: {self.embedding_dim}")
        except Exception as exc:
            if not settings.DEMO_MODE:
                raise
            logger.warning(
                f"Embedding model load failed ({exc}); using HashingVectorizer fallback embeddings."
            )
            self._fallback = True
            self.embedding_dim = 384
            self._fallback_vectorizer = HashingVectorizer(
                n_features=self.embedding_dim,
                alternate_sign=False,
                norm="l2",
            )
            self._model = None

    def embed_chunks(self, chunks: list[ReportChunk]) -> np.ndarray:
        """
        Encode a list of ReportChunks.

        Returns
        -------
        np.ndarray of shape (n_chunks, embedding_dim), dtype float32
        """
        texts = [chunk.text for chunk in chunks]
        logger.info(f"Embedding {len(texts)} chunks (batch_size={self.batch_size})")

        if self._fallback and self._fallback_vectorizer is not None:
            embeddings = self._fallback_vectorizer.transform(texts).astype(np.float32).toarray()
            return embeddings

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress,
            normalize_embeddings=True,   # L2-normalize for cosine similarity via dot product
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string.

        Returns
        -------
        np.ndarray of shape (1, embedding_dim), dtype float32
        """
        if self._fallback and self._fallback_vectorizer is not None:
            return self._fallback_vectorizer.transform([query]).astype(np.float32).toarray()

        vec = self._model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)
