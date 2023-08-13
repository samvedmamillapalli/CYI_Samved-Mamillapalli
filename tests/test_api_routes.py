from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from config import settings
from src.integration.database import CropRecord, SoilReading, WeatherRecord, get_session


def _prediction_payload() -> dict:
    return {
        "crop_type": "CORN",
        "growing_season": 2023,
        "temperature_c": 23.5,
        "humidity_pct": 64.0,
        "precipitation_mm": 420.0,
        "moisture_pct": 29.0,
        "ph": 6.4,
        "nitrogen_ppm": 31.0,
        "phosphorus_ppm": 22.0,
        "potassium_ppm": 28.0,
        "fertilizer_kg_per_ha": 135.0,
        "irrigation_method": "drip",
        "soil_type": "loam",
        "state_code": "MN",
    }


def test_data_routes_summary_and_filtering(api_client, isolated_sqlite_db):
    with get_session() as session:
        ts = dt.datetime(2023, 7, 1, 12, 0, 0)
        session.add(
            WeatherRecord(
                station_id="station_1",
                timestamp=ts,
                temperature_c=20.1,
                humidity_pct=62.0,
                precipitation_mm=4.2,
                wind_speed_ms=3.1,
                source="TEST",
            )
        )
        session.add(
            SoilReading(
                sensor_id="sensor_1",
                field_id="field_1",
                timestamp=ts,
                depth_cm=20.0,
                moisture_pct=30.0,
                temperature_c=18.5,
                ph=6.6,
            )
        )
        session.add(
            CropRecord(
                field_id="field_1",
                crop_type="CORN",
                growing_season=2023,
                planting_date=dt.date(2023, 4, 20),
                harvest_date=dt.date(2023, 10, 5),
                yield_kg_per_ha=9000.0,
            )
        )
        session.commit()

    summary = api_client.get("/data/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["weather_records"] == 1
    assert body["soil_readings"] == 1
    assert body["crop_records"] == 1
    assert "last_updated" in body

    weather = api_client.get("/data/weather", params={"station_id": "station_1", "limit": 5})
    assert weather.status_code == 200
    payload = weather.json()
    assert payload["total"] == 1
    assert payload["data"][0]["station_id"] == "station_1"


def test_prediction_route_success(monkeypatch, api_client):
    from src.api.routes import predictions

    class DummyModel:
        name = "DummyYieldModel"

        def predict(self, X):
            assert X.shape[0] == 1
            return np.array([8123.456])

    class DummyNormalizer:
        numeric_features = ["temperature_c", "humidity_pct"]
        categorical_features = ["crop_type"]

        def transform(self, df):
            return np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

    monkeypatch.setattr(predictions, "_load_best_model", lambda: DummyModel())
    monkeypatch.setattr(predictions, "_load_normalizer", lambda: DummyNormalizer())

    response = api_client.post("/predictions/yield", json=_prediction_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_yield_kg_per_ha"] == 8123.46
    assert body["model_used"] == "DummyYieldModel"


def test_prediction_route_returns_503_when_artifacts_missing(monkeypatch, api_client, tmp_path: Path):
    from src.api.routes import predictions

    predictions._model_cache.clear()
    monkeypatch.setattr(settings, "MODEL_ARTIFACTS_DIR", str(tmp_path))

    response = api_client.post("/predictions/yield", json=_prediction_payload())
    assert response.status_code == 503
    assert "Model artifact not found" in response.json()["detail"]


def test_prediction_route_returns_422_on_transform_failure(monkeypatch, api_client):
    from src.api.routes import predictions

    class DummyModel:
        def predict(self, X):
            return np.array([7000.0])

    class BrokenNormalizer:
        numeric_features = []
        categorical_features = []

        def transform(self, df):
            raise ValueError("bad categorical level")

    monkeypatch.setattr(predictions, "_load_best_model", lambda: DummyModel())
    monkeypatch.setattr(predictions, "_load_normalizer", lambda: BrokenNormalizer())

    response = api_client.post("/predictions/yield", json=_prediction_payload())
    assert response.status_code == 422
    assert "Feature transformation failed" in response.json()["detail"]


def test_search_route_success(monkeypatch, api_client):
    from src.api.routes import search

    class DummySearcher:
        def search(self, query: str, top_k: int = 5):
            return [
                {
                    "score": 0.99,
                    "doc_id": "doc_1",
                    "chunk_id": 0,
                    "text": "Irrigation improves resilience under dry conditions.",
                    "title": "Irrigation Study",
                    "year": 2021,
                    "doi": "10.1000/test",
                }
            ][:top_k]

    monkeypatch.setattr(search, "_get_searcher", lambda: DummySearcher())
    response = api_client.post("/search/reports", json={"query": "irrigation impact", "top_k": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "irrigation impact"
    assert len(body["results"]) == 1
    assert body["results"][0]["doc_id"] == "doc_1"


def test_search_route_validation_rejects_too_short_query(api_client):
    response = api_client.post("/search/reports", json={"query": "ok", "top_k": 5})
    assert response.status_code == 422


def test_search_route_returns_503_when_index_missing(monkeypatch, api_client):
    from src.api.routes import search

    search._searcher_cache.clear()

    def _raise_missing(*args, **kwargs):
        raise FileNotFoundError("missing faiss files")

    monkeypatch.setattr(search.SimilaritySearcher, "load", staticmethod(_raise_missing))

    response = api_client.post("/search/reports", json={"query": "soil moisture index", "top_k": 3})
    assert response.status_code == 503
    assert "FAISS index not found" in response.json()["detail"]


def test_rate_limiter_blocks_after_threshold(monkeypatch):
    from src.api.app import create_app
    from fastapi.testclient import TestClient

    monkeypatch.setattr(settings, "API_RATE_LIMIT_PER_MINUTE", 2)

    app = create_app()
    with TestClient(app) as client:
        assert client.get("/data/summary").status_code == 200
        assert client.get("/data/summary").status_code == 200
        blocked = client.get("/data/summary")
        assert blocked.status_code == 429
        assert "retry_after_seconds" in blocked.json()
