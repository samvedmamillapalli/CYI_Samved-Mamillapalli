"""
tests/test_ingestion.py

Unit tests for the data ingestion layer.
"""

import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.ingestion.soil_sensor_collector import SoilSensorCSVCollector, REQUIRED_COLUMNS
from src.ingestion.crop_record_collector import FarmRecordCSVCollector


# ------------------------------------------------------------------ #
# SoilSensorCSVCollector
# ------------------------------------------------------------------ #

class TestSoilSensorCSVCollector:

    def test_load_valid_csv(self, tmp_path: Path):
        """Collector should load and normalize a well-formed CSV."""
        csv = tmp_path / "soil_test.csv"
        csv.write_text(
            "sensor_id,field_id,timestamp,depth_cm,moisture_pct,temperature_c,ph\n"
            "S01,F01,2023-01-15 08:00,10,32.5,18.2,6.8\n"
            "S01,F01,2023-01-16 08:00,10,31.0,17.9,6.7\n"
        )
        collector = SoilSensorCSVCollector()
        df = collector.load(csv)
        assert len(df) == 2
        assert "moisture_pct" in df.columns
        assert df["moisture_pct"].iloc[0] == pytest.approx(32.5)

    def test_column_alias_resolution(self, tmp_path: Path):
        """Collector should rename alias column names to schema names."""
        csv = tmp_path / "soil_alias.csv"
        csv.write_text(
            "sensor,field,datetime,depth,moisture,soil_temp,ph_value\n"
            "S02,F02,2023-02-01,20,28.0,15.0,7.1\n"
        )
        collector = SoilSensorCSVCollector()
        df = collector.load(csv)
        assert "sensor_id" in df.columns
        assert "field_id" in df.columns
        assert "moisture_pct" in df.columns
        assert "temperature_c" in df.columns

    def test_load_directory(self, tmp_path: Path):
        """load_directory should concatenate multiple CSVs."""
        for i in range(3):
            (tmp_path / f"soil_{i}.csv").write_text(
                "sensor_id,field_id,timestamp,depth_cm,moisture_pct,temperature_c,ph\n"
                f"S0{i},F0{i},2023-0{i+1}-01,10,30.0,18.0,6.5\n"
            )
        collector = SoilSensorCSVCollector()
        df = collector.load_directory(tmp_path)
        assert len(df) == 3

    def test_empty_directory(self, tmp_path: Path):
        """Empty directory should return an empty DataFrame."""
        collector = SoilSensorCSVCollector()
        df = collector.load_directory(tmp_path)
        assert df.empty


# ------------------------------------------------------------------ #
# FarmRecordCSVCollector
# ------------------------------------------------------------------ #

class TestFarmRecordCSVCollector:

    def test_load_valid_crop_csv(self, tmp_path: Path):
        csv = tmp_path / "crops.csv"
        csv.write_text(
            "field_id,crop_type,growing_season,planting_date,harvest_date,"
            "yield_kg_per_ha,irrigation_method,fertilizer_kg_per_ha\n"
            "F01,CORN,2022,2022-05-01,2022-10-15,8500.0,drip,120.0\n"
        )
        collector = FarmRecordCSVCollector()
        df = collector.load(csv)
        assert len(df) == 1
        assert df["yield_kg_per_ha"].iloc[0] == pytest.approx(8500.0)

    def test_alias_columns_resolved(self, tmp_path: Path):
        csv = tmp_path / "crops_alias.csv"
        csv.write_text(
            "field,crop,season,yield\n"
            "F02,WHEAT,2021,3200.0\n"
        )
        collector = FarmRecordCSVCollector()
        df = collector.load(csv)
        assert "field_id" in df.columns
        assert "crop_type" in df.columns
        assert "yield_kg_per_ha" in df.columns
