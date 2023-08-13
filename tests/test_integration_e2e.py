from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from config import settings
from src.api.app import create_app
from src.models.ensemble import GradientBoostingYieldModel
from src.nlp.report_parser import PlainTextReportParser
from src.nlp.similarity_search import FAISSIndexBuilder, SimilaritySearcher
from src.preprocessing.pipeline import run_preprocessing


class KeywordEmbedder:
    def __init__(self):
        self.embedding_dim = 3

    @staticmethod
    def _vec_for_text(text: str) -> np.ndarray:
        t = text.lower()
        if "irrigation" in t:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "soil" in t or "nitrogen" in t:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def embed_chunks(self, chunks):
        return np.vstack([self._vec_for_text(c.text) for c in chunks]).astype(np.float32)

    def embed_query(self, query: str):
        return self._vec_for_text(query).reshape(1, -1)


def test_end_to_end_sample_data_to_prediction_api(
    monkeypatch,
    sample_weather_df,
    sample_soil_df,
    sample_crop_df,
    tmp_path: Path,
):
    from src.api.routes import predictions
    import src.preprocessing.pipeline as preprocessing_pipeline

    model_dir = tmp_path / "model_artifacts"
    processed_dir = tmp_path / "processed"
    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "MODEL_ARTIFACTS_DIR", str(model_dir))
    monkeypatch.setattr(preprocessing_pipeline, "PROCESSED_DIR", processed_dir)

    X_train, X_test, y_train, _ = run_preprocessing(
        weather_df=sample_weather_df,
        soil_df=sample_soil_df,
        crop_df=sample_crop_df,
        test_size=0.25,
        random_state=42,
    )

    model = GradientBoostingYieldModel(max_iter=50, max_depth=4).fit(X_train, y_train)
    with open(model_dir / "xgboost.pkl", "wb") as f:
        pickle.dump(model, f)

    predictions._model_cache.clear()
    app = create_app()
    with TestClient(app) as client:
        response = client.post(
            "/predictions/yield",
            json={
                "crop_type": "CORN",
                "growing_season": 2023,
                "temperature_c": 22.0,
                "humidity_pct": 60.0,
                "precipitation_mm": 380.0,
                "moisture_pct": 27.0,
                "ph": 6.5,
                "nitrogen_ppm": 30.0,
                "phosphorus_ppm": 20.0,
                "potassium_ppm": 29.0,
                "fertilizer_kg_per_ha": 130.0,
                "irrigation_method": "rainfed",
                "soil_type": "loam",
                "state_code": "MN",
            },
        )

    assert response.status_code == 200
    pred = response.json()["predicted_yield_kg_per_ha"]
    assert isinstance(pred, float)
    assert pred > 0


def test_end_to_end_retrieval_to_search_api(monkeypatch, tmp_path: Path):
    from src.api.routes import search

    report_dir = tmp_path / "reports"
    out_dir = tmp_path / "processed"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / "irrigation.md").write_text(
        "# Irrigation Yield Stability\nIrrigation improved corn yield in dry years.",
        encoding="utf-8",
    )
    (report_dir / "soil.md").write_text(
        "# Soil Nutrients\nNitrogen response in soybean systems is strongly seasonal.",
        encoding="utf-8",
    )

    parser = PlainTextReportParser(chunk_size=300, chunk_overlap=50)
    chunks = parser.parse_directory(report_dir)

    embedder = KeywordEmbedder()
    FAISSIndexBuilder(embedding_generator=embedder).build(chunks).save(out_dir)
    searcher = SimilaritySearcher.load(out_dir, embedder=embedder)

    monkeypatch.setattr(search, "_get_searcher", lambda: searcher)

    app = create_app()
    with TestClient(app) as client:
        response = client.post(
            "/search/reports",
            json={"query": "irrigation and drought", "top_k": 1},
        )

    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 1
    assert body["results"][0]["doc_id"] == "irrigation"
