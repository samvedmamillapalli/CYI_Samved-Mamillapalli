"""
tests/test_nlp.py

Unit tests for the NLP and FAISS similarity search layer.
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.nlp.report_parser import PlainTextReportParser, ReportChunk


# ------------------------------------------------------------------ #
# PlainTextReportParser
# ------------------------------------------------------------------ #

class TestPlainTextReportParser:

    def _write_report(self, tmp_path: Path, content: str, name: str = "report.txt") -> Path:
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_parse_produces_chunks(self, tmp_path):
        content = "A" * 2000   # 2000 chars → should produce multiple 800-char chunks
        path = self._write_report(tmp_path, content)
        parser = PlainTextReportParser(chunk_size=800, chunk_overlap=100)
        chunks = parser.parse_file(path)
        assert len(chunks) > 1

    def test_chunk_has_required_fields(self, tmp_path):
        content = "Crop yield research paper. Year: 2022. DOI: 10.1000/test.123"
        path = self._write_report(tmp_path, content)
        parser = PlainTextReportParser(chunk_size=800, chunk_overlap=0)
        chunks = parser.parse_file(path)
        assert len(chunks) == 1
        chunk = chunks[0]
        assert isinstance(chunk, ReportChunk)
        assert chunk.doc_id == "report"
        assert chunk.chunk_id == 0
        assert len(chunk.text) > 0

    def test_metadata_year_extracted(self, tmp_path):
        content = "Published in 2021. Analysis of soil moisture in corn fields."
        path = self._write_report(tmp_path, content)
        parser = PlainTextReportParser()
        chunks = parser.parse_file(path)
        assert chunks[0].metadata.get("year") == 2021

    def test_metadata_doi_extracted(self, tmp_path):
        content = "DOI: 10.1234/agri.2022.001\nCorn yield prediction study."
        path = self._write_report(tmp_path, content)
        parser = PlainTextReportParser()
        chunks = parser.parse_file(path)
        assert "doi" in chunks[0].metadata
        assert "10.1234" in chunks[0].metadata["doi"]

    def test_parse_directory(self, tmp_path):
        for i in range(3):
            self._write_report(tmp_path, f"Report {i} " * 50, f"report_{i}.txt")
        parser = PlainTextReportParser(chunk_size=100, chunk_overlap=10)
        chunks = parser.parse_directory(tmp_path)
        assert len(chunks) > 3   # multiple chunks per document

    def test_parse_empty_directory(self, tmp_path):
        parser = PlainTextReportParser()
        chunks = parser.parse_directory(tmp_path)
        assert chunks == []


# ------------------------------------------------------------------ #
# EmbeddingGenerator (mocked to avoid loading HuggingFace model in CI)
# ------------------------------------------------------------------ #

class TestEmbeddingGenerator:

    @patch("src.nlp.embeddings.SentenceTransformer")
    def test_embed_chunks_shape(self, MockST):
        mock_model = MagicMock()
        mock_model.get_sentence_embedding_dimension.return_value = 384
        mock_model.encode.return_value = np.random.rand(3, 384).astype(np.float32)
        MockST.return_value = mock_model

        from src.nlp.embeddings import EmbeddingGenerator
        gen = EmbeddingGenerator(model_name="mock-model")
        chunks = [
            ReportChunk("d1", 0, "text one", {}),
            ReportChunk("d1", 1, "text two", {}),
            ReportChunk("d2", 0, "text three", {}),
        ]
        embeddings = gen.embed_chunks(chunks)
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
