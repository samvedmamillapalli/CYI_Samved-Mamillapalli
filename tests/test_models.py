"""
tests/test_models.py

Unit tests for the ML model layer:
  - BaseYieldModel interface
  - Each model trains and predicts without error
  - Evaluation metrics are sensible
  - Save/load round-trips work
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_regression

from src.models.regression import OLSYieldModel, RidgeYieldModel, SVRYieldModel
from src.models.ensemble import (
    RandomForestYieldModel,
    GradientBoostingYieldModel,
    XGBoostYieldModel,
)
from src.models.evaluation.metrics import compute_metrics, compare_models


# ------------------------------------------------------------------ #
# Shared fixtures
# ------------------------------------------------------------------ #

@pytest.fixture
def regression_data():
    """Small synthetic regression dataset (100 samples, 10 features)."""
    X, y = make_regression(n_samples=100, n_features=10, noise=10.0, random_state=42)
    return (
        pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]),
        pd.Series(y, name="yield_kg_per_ha"),
    )


ALL_MODELS = [
    OLSYieldModel,
    RidgeYieldModel,
    SVRYieldModel,
    RandomForestYieldModel,
    GradientBoostingYieldModel,
    XGBoostYieldModel,
]


# ------------------------------------------------------------------ #
# Generic model interface tests
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("ModelClass", ALL_MODELS)
class TestModelInterface:

    def test_predict_without_fit_raises(self, ModelClass, regression_data):
        model = ModelClass()
        X, _ = regression_data
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_fit_and_predict(self, ModelClass, regression_data):
        X, y = regression_data
        model = ModelClass()
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)
        assert not np.isnan(preds).any()

    def test_evaluate_returns_all_metrics(self, ModelClass, regression_data):
        X, y = regression_data
        model = ModelClass()
        model.fit(X, y)
        metrics = model.evaluate(X, y)
        for key in ("mae", "rmse", "r2"):
            assert key in metrics

    def test_save_and_load(self, ModelClass, regression_data, tmp_path):
        X, y = regression_data
        model = ModelClass()
        model.fit(X, y)
        path = model.save(directory=tmp_path)

        from src.models.base_model import BaseYieldModel
        loaded = BaseYieldModel.load(path)
        original_preds = model.predict(X)
        loaded_preds   = loaded.predict(X)
        np.testing.assert_array_almost_equal(original_preds, loaded_preds)


# ------------------------------------------------------------------ #
# Evaluation utilities
# ------------------------------------------------------------------ #

class TestMetrics:

    def test_compute_metrics_perfect_prediction(self):
        y = np.array([100.0, 200.0, 300.0])
        metrics = compute_metrics(y, y)
        assert metrics["mae"]  == pytest.approx(0.0)
        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["r2"]   == pytest.approx(1.0)

    def test_compare_models_returns_sorted_df(self, regression_data):
        X, y = regression_data
        models = [OLSYieldModel(), RandomForestYieldModel(n_estimators=10)]
        for m in models:
            m.fit(X, y)
        comparison = compare_models(models, X, y)
        assert "model" in comparison.columns
        assert "r2" in comparison.columns
        # Sorted descending
        r2_vals = comparison["r2"].tolist()
        assert r2_vals == sorted(r2_vals, reverse=True)
