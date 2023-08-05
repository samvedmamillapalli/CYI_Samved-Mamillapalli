"""
src/integration/data_contracts.py

Canonical schema and validation contracts for the AgriResearch data layer.

These contracts are designed to validate both synthetic/demo assets and
real-source compatible datasets before ingestion/preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ColumnRule:
    dtype: str
    nullable: bool = True
    min_value: float | None = None
    max_value: float | None = None


CANONICAL_SCHEMAS: dict[str, dict[str, ColumnRule]] = {
    "weather": {
        "station_id": ColumnRule("string", nullable=False),
        "field_id": ColumnRule("string", nullable=False),
        "timestamp": ColumnRule("datetime", nullable=False),
        "temperature_c": ColumnRule("float", nullable=False, min_value=-60.0, max_value=60.0),
        "temperature_c_max": ColumnRule("float", nullable=True, min_value=-60.0, max_value=65.0),
        "temperature_c_min": ColumnRule("float", nullable=True, min_value=-65.0, max_value=55.0),
        "humidity_pct": ColumnRule("float", nullable=True, min_value=0.0, max_value=100.0),
        "precipitation_mm": ColumnRule("float", nullable=True, min_value=0.0, max_value=2000.0),
        "wind_speed_ms": ColumnRule("float", nullable=True, min_value=0.0, max_value=120.0),
        "solar_radiation_wm2": ColumnRule("float", nullable=True, min_value=0.0, max_value=1500.0),
        "source": ColumnRule("string", nullable=True),
    },
    "soil": {
        "sensor_id": ColumnRule("string", nullable=False),
        "field_id": ColumnRule("string", nullable=False),
        "timestamp": ColumnRule("datetime", nullable=False),
        "depth_cm": ColumnRule("float", nullable=False, min_value=0.0, max_value=300.0),
        "moisture_pct": ColumnRule("float", nullable=False, min_value=0.0, max_value=100.0),
        "temperature_c": ColumnRule("float", nullable=False, min_value=-20.0, max_value=60.0),
        "ph": ColumnRule("float", nullable=False, min_value=0.0, max_value=14.0),
        "nitrogen_ppm": ColumnRule("float", nullable=True, min_value=0.0, max_value=5000.0),
        "phosphorus_ppm": ColumnRule("float", nullable=True, min_value=0.0, max_value=5000.0),
        "potassium_ppm": ColumnRule("float", nullable=True, min_value=0.0, max_value=5000.0),
        "organic_matter_pct": ColumnRule("float", nullable=True, min_value=0.0, max_value=100.0),
    },
    "crop": {
        "field_id": ColumnRule("string", nullable=False),
        "crop_type": ColumnRule("string", nullable=False),
        "growing_season": ColumnRule("int", nullable=False, min_value=1980, max_value=2035),
        "yield_kg_per_ha": ColumnRule("float", nullable=False, min_value=0.0, max_value=30000.0),
        "irrigation_method": ColumnRule("string", nullable=True),
        "fertilizer_kg_per_ha": ColumnRule("float", nullable=True, min_value=0.0, max_value=2000.0),
        "pesticide_kg_per_ha": ColumnRule("float", nullable=True, min_value=0.0, max_value=500.0),
        "soil_type": ColumnRule("string", nullable=True),
        "state_code": ColumnRule("string", nullable=True),
        "data_source": ColumnRule("string", nullable=True),
    },
    "research_chunk": {
        "doc_id": ColumnRule("string", nullable=False),
        "chunk_id": ColumnRule("int", nullable=False, min_value=0),
        "text": ColumnRule("string", nullable=False),
        "title": ColumnRule("string", nullable=True),
        "year": ColumnRule("int", nullable=True, min_value=1980, max_value=2035),
        "doi": ColumnRule("string", nullable=True),
        "source_path": ColumnRule("string", nullable=True),
    },
}


def _dtype_ok(series: pd.Series, expected: str) -> bool:
    if expected == "string":
        return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    if expected == "float":
        return pd.api.types.is_float_dtype(series) or pd.api.types.is_integer_dtype(series)
    if expected == "int":
        return pd.api.types.is_integer_dtype(series) or pd.api.types.is_float_dtype(series)
    if expected == "datetime":
        return pd.api.types.is_datetime64_any_dtype(series)
    return True


def validate_dataframe(df: pd.DataFrame, schema_name: str) -> dict[str, Any]:
    if schema_name not in CANONICAL_SCHEMAS:
        raise KeyError(f"Unknown schema '{schema_name}'. Known schemas: {list(CANONICAL_SCHEMAS)}")

    schema = CANONICAL_SCHEMAS[schema_name]
    errors: list[str] = []
    warnings: list[str] = []

    for col_name, rule in schema.items():
        if col_name not in df.columns:
            if not rule.nullable:
                errors.append(f"Missing required column: {col_name}")
            else:
                warnings.append(f"Missing optional column: {col_name}")
            continue

        col = df[col_name]
        if not _dtype_ok(col, rule.dtype):
            warnings.append(f"Column {col_name} has dtype {col.dtype}, expected {rule.dtype}")

        if not rule.nullable and col.isnull().any():
            errors.append(f"Column {col_name} is non-nullable but contains null values")

        if rule.min_value is not None:
            numeric = pd.to_numeric(col, errors="coerce")
            if (numeric < rule.min_value).any(skipna=True):
                errors.append(f"Column {col_name} has values below minimum {rule.min_value}")

        if rule.max_value is not None:
            numeric = pd.to_numeric(col, errors="coerce")
            if (numeric > rule.max_value).any(skipna=True):
                errors.append(f"Column {col_name} has values above maximum {rule.max_value}")

    return {
        "schema": schema_name,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "row_count": len(df),
    }


def validate_embedding_matrix(embeddings: np.ndarray, expected_dim: int) -> dict[str, Any]:
    errors: list[str] = []

    if embeddings.ndim != 2:
        errors.append(f"Embedding matrix must be 2D, got shape {embeddings.shape}")
    else:
        if embeddings.shape[1] != expected_dim:
            errors.append(
                f"Embedding dimension mismatch: expected {expected_dim}, got {embeddings.shape[1]}"
            )

    if not np.isfinite(embeddings).all():
        errors.append("Embedding matrix contains non-finite values")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "shape": tuple(embeddings.shape),
        "expected_dim": expected_dim,
    }
