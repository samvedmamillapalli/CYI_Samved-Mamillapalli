"""
src/nlp/report_parser.py

Parses unstructured agricultural research reports (PDF, DOCX, plain text)
into structured chunks suitable for embedding and FAISS indexing.

Each chunk has:
  doc_id    : source document identifier
  chunk_id  : sequential chunk index within document
  text      : raw chunk text
  metadata  : dict of extracted metadata (title, authors, year, doi, etc.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import logger


# ------------------------------------------------------------------ #
# Data models
# ------------------------------------------------------------------ #

@dataclass
class ReportChunk:
    doc_id:   str
    chunk_id: int
    text:     str
    metadata: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ #
# Plain-text / Markdown parser
# ------------------------------------------------------------------ #

class PlainTextReportParser:
    """
    Splits a plain-text or Markdown research report into overlapping chunks.

    Parameters
    ----------
    chunk_size    : target characters per chunk
    chunk_overlap : overlap between consecutive chunks (for context continuity)
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_file(self, path: str | Path) -> list[ReportChunk]:
        path = Path(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        result = self.parse_text(text=text, doc_id=path.stem)
        logger.info(f"Parsed '{path.name}' → {len(result)} chunks")
        return result

    def parse_text(self, text: str, doc_id: str) -> list[ReportChunk]:
        metadata = self._extract_metadata(text, doc_id)
        chunks = self._split_text(text)
        return [
            ReportChunk(doc_id=doc_id, chunk_id=i, text=chunk, metadata=metadata)
            for i, chunk in enumerate(chunks)
        ]

    def parse_directory(self, directory: str | Path) -> list[ReportChunk]:
        directory = Path(directory)
        all_chunks: list[ReportChunk] = []
        for ext in ("*.txt", "*.md"):
            for path in sorted(directory.glob(ext)):
                all_chunks.extend(self.parse_file(path))
        logger.info(f"Parsed {directory} → {len(all_chunks)} total chunks")
        return all_chunks

    # ---- internal ------------------------------------------------- #

    def _split_text(self, text: str) -> list[str]:
        """Sliding window chunking with overlap."""
        text = text.strip()
        chunks, start = [], 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += self.chunk_size - self.chunk_overlap
        return chunks

    @staticmethod
    def _extract_metadata(text: str, default_id: str) -> dict[str, Any]:
        """
        Heuristic metadata extraction from plain text.
        TODO: expand with more robust NLP-based extraction.
        """
        meta: dict[str, Any] = {"doc_id": default_id}

        # Year: look for 4-digit year in range 1980–2030
        year_match = re.search(r"\b(19[89]\d|20[012]\d)\b", text)
        if year_match:
            meta["year"] = int(year_match.group())

        # DOI
        doi_match = re.search(r"10\.\d{4,9}/[^\s]+", text)
        if doi_match:
            meta["doi"] = doi_match.group()

        # First non-empty line as title (heuristic)
        for line in text.splitlines():
            line = line.strip()
            if line:
                meta["title"] = line[:120]
                break

        return meta


# ------------------------------------------------------------------ #
# PDF parser (requires PyMuPDF — install: pip install pymupdf)
# ------------------------------------------------------------------ #

class PDFReportParser:
    """
    Extracts text from PDF research papers and splits into chunks.

    Requires: pip install pymupdf
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._text_parser = PlainTextReportParser(chunk_size, chunk_overlap)

    def parse_file(self, path: str | Path) -> list[ReportChunk]:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("Install PyMuPDF with: pip install pymupdf")

        path = Path(path)
        doc = fitz.open(str(path))
        full_text = "\n".join(page.get_text() for page in doc)
        doc.close()

        chunks = self._text_parser.parse_text(full_text, path.stem)
        logger.info(f"Parsed '{path.name}' → {len(chunks)} chunks")
        return chunks

    def parse_directory(self, directory: str | Path) -> list[ReportChunk]:
        directory = Path(directory)
        all_chunks: list[ReportChunk] = []
        for path in sorted(directory.glob("*.pdf")):
            all_chunks.extend(self.parse_file(path))
        return all_chunks
