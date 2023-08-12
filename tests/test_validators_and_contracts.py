from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.integration.data_contracts import validate_dataframe, validate_embedding_matrix
from src.utils.validators import (
    validate_date_range,
    validate_lat_lon,
    validate_percentage,
    validate_positive,
)


class TestInputValidators:
    def test_validate_date_range_accepts_valid_window(self):
        validate_date_range(dt.date(2023, 1, 1), dt.date(2023, 12, 31))

    def test_validate_date_range_rejects_reversed_window(self):
        with pytest.raises(ValueError):
            validate_date_range(dt.date(2023, 12, 31), dt.date(2023, 1, 1))

    def test_validate_lat_lon_rejects_invalid_bounds(self):
        with pytest.raises(ValueError):
            validate_lat_lon(100.0, -93.2)
        with pytest.raises(ValueError):
            validate_lat_lon(45.0, -181.0)

    def test_validate_positive_and_percentage_reject_failures(self):
        with pytest.raises(ValueError):
            validate_positive(-1.0, "rainfall")
        with pytest.raises(ValueError):
            validate_percentage(120.0, "humidity")


class TestDataContracts:
    def test_weather_schema_passes_for_valid_dataframe(self, sample_weather_df: pd.DataFrame):
        df = sample_weather_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        report = validate_dataframe(df, "weather")
        assert report["valid"] is True
        assert report["errors"] == []
        assert report["row_count"] == len(df)

    def test_weather_schema_fails_on_missing_required_column(self, sample_weather_df: pd.DataFrame):
        df = sample_weather_df.drop(columns=["station_id"])
        report = validate_dataframe(df, "weather")
        assert report["valid"] is False
        assert any("Missing required column: station_id" in err for err in report["errors"])

    def test_soil_schema_fails_on_out_of_range_values(self, sample_soil_df: pd.DataFrame):
        df = sample_soil_df.copy()
        df.loc[df.index[0], "ph"] = 20.0
        report = validate_dataframe(df, "soil")
        assert report["valid"] is False
        assert any("Column ph has values above maximum" in err for err in report["errors"])

    def test_crop_schema_flags_non_nullable_nulls(self, sample_crop_df: pd.DataFrame):
        df = sample_crop_df.copy()
        df.loc[df.index[0], "crop_type"] = None
        report = validate_dataframe(df, "crop")
        assert report["valid"] is False
        assert any("crop_type" in err for err in report["errors"])

    def test_embedding_contract_rejects_dim_mismatch(self):
        embeddings = np.random.rand(4, settings.EMBEDDING_DIM + 1).astype(np.float32)
        report = validate_embedding_matrix(embeddings, expected_dim=settings.EMBEDDING_DIM)
        assert report["valid"] is False
        assert any("Embedding dimension mismatch" in err for err in report["errors"])

    def test_embedding_contract_rejects_non_finite_values(self):
        embeddings = np.random.rand(3, settings.EMBEDDING_DIM).astype(np.float32)
        embeddings[0, 0] = np.inf
        report = validate_embedding_matrix(embeddings, expected_dim=settings.EMBEDDING_DIM)
        assert report["valid"] is False
        assert any("non-finite" in err for err in report["errors"])
