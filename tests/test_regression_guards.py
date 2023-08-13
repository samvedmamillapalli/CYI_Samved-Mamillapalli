from __future__ import annotations

from pathlib import Path

import yaml

from config import settings
from src.integration.data_contracts import CANONICAL_SCHEMAS
from src.models.train_all import build_models


def test_model_inventory_guard_minimum_count():
    models = build_models(cv_folds=3)
    assert len(models) >= 5
    names = {m.name for m in models}
    assert "XGBoost" in names
    assert "OLS Linear Regression" in names


def test_embedding_dimension_guard_matches_contract_docs():
    schema_path = Path("data/schemas/canonical_schemas.yaml")
    content = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    expected_dim = content["schemas"]["embedding_vector"]["columns"]["embedding"]["expected_dim"]
    assert expected_dim == settings.EMBEDDING_DIM


def test_runtime_contracts_are_present_in_schema_docs():
    schema_path = Path("data/schemas/canonical_schemas.yaml")
    content = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    documented = set(content["schemas"].keys())
    runtime = set(CANONICAL_SCHEMAS.keys())
    assert runtime.issubset(documented)
    assert "embedding_vector" in documented


def test_api_summary_response_shape_guard():
    from src.api.routes.data import DataSummary

    keys = set(DataSummary.model_fields.keys() if hasattr(DataSummary, "model_fields") else DataSummary.__fields__.keys())
    assert keys == {"weather_records", "soil_readings", "crop_records", "last_updated"}
