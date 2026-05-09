"""
tests/test_preprocessing.py

Unit tests for cleaning, feature engineering, and normalization.
"""

import pytest
import numpy as np
import pandas as pd

from src.preprocessing.cleaner import DataCleaner, WEATHER_BOUNDS
from src.preprocessing.feature_engineer import (
    compute_gdd,
    compute_soil_moisture_index,
    flag_irrigation,
    add_rolling_weather_features,
    compute_fertilizer_efficiency,
)
from src.preprocessing.normalizer import FeatureNormalizer


# ------------------------------------------------------------------ #
# DataCleaner
# ------------------------------------------------------------------ #

class TestDataCleaner:

    def _make_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "timestamp":     pd.date_range("2023-01-01", periods=5, freq="D"),
            "temperature_c": [20.0, 22.0, -999.0, 25.0, 23.0],  # -999 is out of range
            "humidity_pct":  [60.0, 65.0, 70.0, None, 68.0],
        })

    def test_clips_out_of_range_values(self):
        cleaner = DataCleaner(bounds=WEATHER_BOUNDS)
        df = self._make_df()
        result = cleaner.clean(df)
        assert result["temperature_c"].min() >= WEATHER_BOUNDS["temperature_c"][0]

    def test_interpolates_short_nulls(self):
        cleaner = DataCleaner(bounds=WEATHER_BOUNDS, interpolate=True)
        df = self._make_df()
        result = cleaner.clean(df)
        assert result["humidity_pct"].isnull().sum() == 0

    def test_drops_all_null_rows(self):
        df = pd.DataFrame({
            "timestamp": [pd.Timestamp("2023-01-01"), None],
            "temperature_c": [None, None],
            "humidity_pct":  [None, None],
        })
        cleaner = DataCleaner()
        result = cleaner.clean(df)
        # All-null row should be dropped
        assert len(result) < len(df)


# ------------------------------------------------------------------ #
# Feature Engineering
# ------------------------------------------------------------------ #

class TestFeatureEngineering:

    def test_compute_gdd_basic(self):
        df = pd.DataFrame({
            "temperature_c_max": [28.0, 30.0, 25.0],
            "temperature_c_min": [12.0, 14.0, 10.0],
        })
        gdd = compute_gdd(df)
        assert len(gdd) == 3
        assert (gdd >= 0).all()

    def test_gdd_below_base_is_zero(self):
        df = pd.DataFrame({
            "temperature_c_max": [8.0],
            "temperature_c_min": [5.0],
        })
        gdd = compute_gdd(df, t_base=10.0)
        assert gdd.iloc[0] == pytest.approx(0.0)

    def test_soil_moisture_index_range(self):
        df = pd.DataFrame({"moisture_pct": [10.0, 20.0, 35.0, 50.0]})
        smi = compute_soil_moisture_index(df, field_capacity=35.0, wilting_point=15.0)
        assert smi.min() >= 0.0
        assert smi.max() <= 1.0

    def test_flag_irrigation_binary(self):
        df = pd.DataFrame({"irrigation_method": ["drip", "rainfed", "sprinkler", "none"]})
        flags = flag_irrigation(df)
        assert flags.tolist() == [1, 0, 1, 0]

    def test_fertilizer_efficiency(self):
        df = pd.DataFrame({
            "yield_kg_per_ha":       [8000.0, 6000.0],
            "fertilizer_kg_per_ha":  [100.0,  200.0],
        })
        eff = compute_fertilizer_efficiency(df)
        assert eff.iloc[0] == pytest.approx(80.0)
        assert eff.iloc[1] == pytest.approx(30.0)

    def test_rolling_weather_features_added(self):
        df = pd.DataFrame({
            "timestamp": pd.date_range("2023-01-01", periods=30, freq="D"),
            "temperature_c": np.random.uniform(15, 30, 30),
            "precipitation_mm": np.random.uniform(0, 20, 30),
        })
        result = add_rolling_weather_features(df, windows=[7])
        assert "temperature_c_rolling7d_mean" in result.columns
        assert "precipitation_mm_rolling7d_sum" in result.columns


# ------------------------------------------------------------------ #
# FeatureNormalizer
# ------------------------------------------------------------------ #

class TestFeatureNormalizer:

    def _make_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "temperature_c": [20.0, 22.0, 25.0, 18.0],
            "moisture_pct":  [30.0, 28.0, 35.0, 25.0],
            "crop_type":     ["CORN", "WHEAT", "CORN", "SOYBEANS"],
        })

    def test_fit_transform_shape(self):
        normalizer = FeatureNormalizer(
            numeric_features=["temperature_c", "moisture_pct"],
            categorical_features=["crop_type"],
        )
        df = self._make_df()
        result = normalizer.fit_transform(df)
        assert result.shape[0] == 4  # rows preserved

    def test_transform_without_fit_raises(self):
        normalizer = FeatureNormalizer()
        with pytest.raises(RuntimeError):
            normalizer.transform(self._make_df())

    def test_save_and_load(self, tmp_path):
        normalizer = FeatureNormalizer(
            numeric_features=["temperature_c", "moisture_pct"],
            categorical_features=[],
        )
        df = self._make_df()[["temperature_c", "moisture_pct"]]
        normalizer.fit_transform(df)
        save_path = tmp_path / "normalizer.pkl"
        normalizer.save(save_path)

        loaded = FeatureNormalizer.load(save_path)
        result = loaded.transform(df)
        assert result.shape == (4, 2)
