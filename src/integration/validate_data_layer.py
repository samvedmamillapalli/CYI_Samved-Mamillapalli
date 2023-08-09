"""
src/integration/validate_data_layer.py

Validation checks for synthetic/demo or real-source compatible data assets.
Checks:
- required columns
- dtype compatibility
- numeric ranges
- nullability
- embedding dimensionality consistency
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.integration.data_contracts import validate_dataframe, validate_embedding_matrix


ASSET_MAP = {
    "weather": Path("data/raw/weather/weather_demo_daily_2022_2023.csv"),
    "soil": Path("data/raw/soil/soil_demo_daily_2022_2023.csv"),
    "crop": Path("data/raw/crop_performance/crop_records_demo_consolidated.csv"),
    "research_chunk": Path("data/processed/research_chunks_demo.csv"),
}


def _print_report(name: str, report: dict) -> None:
    status = "PASS" if report["valid"] else "FAIL"
    print(f"[{status}] {name} | rows={report.get('row_count', 'n/a')}")
    for warn in report.get("warnings", []):
        print(f"  warning: {warn}")
    for err in report.get("errors", []):
        print(f"  error: {err}")


def main() -> None:
    root = Path(settings.PROJECT_ROOT)
    failures = 0

    for schema_name, rel_path in ASSET_MAP.items():
        path = root / rel_path
        if not path.exists():
            print(f"[FAIL] {schema_name} | missing file: {rel_path}")
            failures += 1
            continue

        df = pd.read_csv(path)
        if schema_name in {"weather", "soil"}:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        report = validate_dataframe(df, schema_name)
        _print_report(schema_name, report)
        if not report["valid"]:
            failures += 1

    embedding_path = root / "data/processed/research_embeddings_demo.npy"
    chunk_path = root / "data/processed/research_chunks_demo.csv"
    faiss_meta_path = root / "data/processed/faiss_index.meta.json"

    if embedding_path.exists() and chunk_path.exists():
        embeddings = np.load(embedding_path)
        embed_report = validate_embedding_matrix(embeddings, expected_dim=settings.EMBEDDING_DIM)
        status = "PASS" if embed_report["valid"] else "FAIL"
        print(f"[{status}] embedding_matrix | shape={embed_report['shape']}")
        for err in embed_report["errors"]:
            print(f"  error: {err}")
        if not embed_report["valid"]:
            failures += 1

        chunk_count = len(pd.read_csv(chunk_path))
        if chunk_count != embeddings.shape[0]:
            print(
                f"[FAIL] embedding_row_alignment | chunk_rows={chunk_count} embedding_rows={embeddings.shape[0]}"
            )
            failures += 1
        else:
            print("[PASS] embedding_row_alignment")
    else:
        print("[FAIL] embedding artifacts missing (research_embeddings_demo.npy or research_chunks_demo.csv)")
        failures += 1

    if faiss_meta_path.exists() and chunk_path.exists():
        faiss_meta = json.loads(faiss_meta_path.read_text(encoding="utf-8"))
        chunk_count = len(pd.read_csv(chunk_path))
        if len(faiss_meta) == chunk_count:
            print("[PASS] faiss_metadata_alignment")
        else:
            print(
                f"[FAIL] faiss_metadata_alignment | faiss_meta={len(faiss_meta)} chunk_rows={chunk_count}"
            )
            failures += 1
    else:
        print("[FAIL] faiss metadata or chunk table missing")
        failures += 1

    if failures:
        raise SystemExit(f"Data layer validation failed with {failures} issue(s)")

    print("Data layer validation succeeded")


if __name__ == "__main__":
    main()
