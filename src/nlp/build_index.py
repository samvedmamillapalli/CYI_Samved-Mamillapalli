"""
Entry point for building the FAISS index from the command line.

Usage:
    python -m src.nlp.build_index
    python -m src.nlp.build_index --report-dir data/external/papers --output-dir data/processed
"""

import argparse
from src.nlp.similarity_search import build_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS similarity index from research reports")
    parser.add_argument("--report-dir", default="data/external/research_reports",
                        help="Directory containing .txt / .md / .pdf research reports")
    parser.add_argument("--output-dir", default="data/processed",
                        help="Output directory for FAISS index and metadata")
    args = parser.parse_args()
    build_index(report_dir=args.report_dir, output_dir=args.output_dir)
