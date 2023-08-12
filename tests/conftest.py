from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from src.api.app import create_app
from src.nlp.report_parser import ReportChunk


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(2023)


@pytest.fixture
def sample_weather_df(rng: np.random.Generator) -> pd.DataFrame:
    fields = ["field_a", "field_b", "field_c"]
    rows = []
    for field in fields:
        station_id = f"station_{field}"
        for ts in pd.date_range("2023-04-01", periods=90, freq="D"):
            seasonal = 18.0 + 8.0 * np.sin(ts.dayofyear / 365.25 * 2.0 * np.pi)
            tmax = seasonal + rng.uniform(3.0, 7.0)
            tmin = seasonal - rng.uniform(3.0, 6.0)
            rows.append(
                {
                    "station_id": station_id,
                    "field_id": field,
                    "timestamp": ts,
                    "temperature_c": float((tmax + tmin) / 2.0),
                    "temperature_c_max": float(tmax),
                    "temperature_c_min": float(tmin),
                    "humidity_pct": float(np.clip(60 + rng.normal(0, 10), 20, 95)),
                    "precipitation_mm": float(max(0.0, rng.gamma(1.3, 2.2) - 0.5)),
                    "wind_speed_ms": float(np.clip(rng.normal(3.5, 0.9), 0, 12)),
                    "solar_radiation_wm2": float(np.clip(rng.normal(450, 90), 80, 900)),
                    "source": "SYNTHETIC_TEST",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_soil_df(sample_weather_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for row in sample_weather_df.itertuples(index=False):
        rows.append(
            {
                "sensor_id": f"sensor_{row.field_id}",
                "field_id": row.field_id,
                "timestamp": row.timestamp,
                "depth_cm": 20.0,
                "moisture_pct": float(np.clip(24 + row.precipitation_mm * 0.35 + rng.normal(0, 2.5), 8, 58)),
                "temperature_c": float(np.clip(row.temperature_c - rng.uniform(0.5, 2.0), -10, 40)),
                "ph": float(np.clip(rng.normal(6.4, 0.3), 5.2, 7.5)),
                "nitrogen_ppm": float(np.clip(rng.normal(32, 7), 5, 80)),
                "phosphorus_ppm": float(np.clip(rng.normal(20, 5), 3, 60)),
                "potassium_ppm": float(np.clip(rng.normal(28, 6), 4, 70)),
                "organic_matter_pct": float(np.clip(rng.normal(3.9, 0.7), 1.2, 7.0)),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_crop_df(sample_weather_df: pd.DataFrame, sample_soil_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for field in sorted(sample_weather_df["field_id"].unique()):
        for season in (2022, 2023):
            weather = sample_weather_df[
                (sample_weather_df["field_id"] == field)
                & (pd.to_datetime(sample_weather_df["timestamp"]).dt.year == 2023)
            ]
            soil = sample_soil_df[
                (sample_soil_df["field_id"] == field)
                & (pd.to_datetime(sample_soil_df["timestamp"]).dt.year == 2023)
            ]
            fertilizer = float(np.clip(rng.normal(130, 20), 50, 210))
            pesticide = float(np.clip(rng.normal(9.0, 1.8), 1, 20))
            avg_temp = float(weather["temperature_c"].mean())
            rain = float(weather["precipitation_mm"].sum())
            moisture = float(soil["moisture_pct"].mean())
            yield_kg = 3000 + avg_temp * 30 + rain * 1.5 + moisture * 20 + fertilizer * 6 + rng.normal(0, 180)
            rows.append(
                {
                    "field_id": field,
                    "crop_type": str(rng.choice(["CORN", "SOYBEAN", "WHEAT"])),
                    "growing_season": season,
                    "planting_date": dt.date(season, 4, 20),
                    "harvest_date": dt.date(season, 10, 5),
                    "yield_kg_per_ha": float(max(1200, yield_kg)),
                    "irrigation_method": str(rng.choice(["rainfed", "drip", "sprinkler"])),
                    "fertilizer_type": "NPK",
                    "fertilizer_kg_per_ha": fertilizer,
                    "pesticide_type": "IPM",
                    "pesticide_kg_per_ha": pesticide,
                    "soil_type": str(rng.choice(["loam", "silty_loam", "clay_loam"])),
                    "county_fips": "001",
                    "state_code": "MN",
                    "data_source": "SYNTHETIC_TEST",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_report_chunks() -> list[ReportChunk]:
    return [
        ReportChunk(
            doc_id="irrigation_doc",
            chunk_id=0,
            text="Irrigation scheduling improved corn yield stability under dry summers.",
            metadata={"title": "Irrigation Stability", "year": 2021, "doi": "10.1000/irrigation"},
        ),
        ReportChunk(
            doc_id="soil_doc",
            chunk_id=0,
            text="Soil nitrogen and phosphorus response in soybean rotations.",
            metadata={"title": "Soil Nutrients", "year": 2020, "doi": "10.1000/soil"},
        ),
    ]


@pytest.fixture
def api_client() -> TestClient:
    app = create_app()
    with TestClient(app) as client:
        yield client


@pytest.fixture
def isolated_sqlite_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import src.integration.database as database_module
    import src.integration.centralizer as centralizer_module
    import src.integration.vector_store as vector_store_module

    db_path = tmp_path / "integration_test.db"
    engine = create_engine(f"sqlite:///{db_path}", echo=False)

    monkeypatch.setattr(database_module, "engine", engine)
    monkeypatch.setattr(database_module, "IS_POSTGRES", False)
    monkeypatch.setattr(database_module, "HAS_PGVECTOR", False)

    monkeypatch.setattr(centralizer_module, "engine", engine)
    monkeypatch.setattr(centralizer_module, "IS_POSTGRES", False)
    monkeypatch.setattr(centralizer_module, "_insert", sqlite_insert)

    monkeypatch.setattr(vector_store_module, "engine", engine)
    monkeypatch.setattr(vector_store_module, "IS_POSTGRES", False)
    monkeypatch.setattr(vector_store_module, "HAS_PGVECTOR", False)
    monkeypatch.setattr(vector_store_module, "_insert", sqlite_insert)

    database_module.Base.metadata.create_all(engine)
    yield engine
    engine.dispose()
