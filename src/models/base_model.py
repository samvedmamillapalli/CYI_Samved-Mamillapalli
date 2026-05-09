"""
src/models/base_model.py

Abstract base class that every crop yield prediction model must implement.
Provides a consistent interface for training, evaluation, saving, and loading,
so models can be swapped in model comparison pipelines without code changes.
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from config import logger, settings


class BaseYieldModel(ABC):
    """
    Abstract base for all crop yield prediction models.

    Subclasses must implement:
      - _build_model() → sklearn-compatible estimator
      - name (property)
    """

    def __init__(self, **hyperparams: Any) -> None:
        self.hyperparams = hyperparams
        self.model = self._build_model()
        self._is_fitted = False

    # ------------------------------------------------------------------ #
    # Subclass interface
    # ------------------------------------------------------------------ #

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name used in logging and artifact filenames."""

    @abstractmethod
    def _build_model(self) -> Any:
        """Return an unfitted sklearn-compatible estimator."""

    # ------------------------------------------------------------------ #
    # Common training / evaluation interface
    # ------------------------------------------------------------------ #

    def fit(self, X_train: np.ndarray | pd.DataFrame, y_train: np.ndarray | pd.Series) -> "BaseYieldModel":
        logger.info(f"Training {self.name} | samples={len(X_train)}")
        self.model.fit(X_train, y_train)
        self._is_fitted = True
        logger.info(f"{self.name} training complete")
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.model.predict(X)

    def evaluate(
        self,
        X_test: np.ndarray | pd.DataFrame,
        y_test: np.ndarray | pd.Series,
    ) -> dict[str, float]:
        """
        Compute MAE, RMSE, and R² on the test set.

        Returns dict of metric_name → value.
        """
        self._check_fitted()
        y_pred = self.predict(X_test)
        metrics = {
            "mae":  mean_absolute_error(y_test, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2":   r2_score(y_test, y_pred),
        }
        logger.info(
            f"{self.name} evaluation | "
            + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        return metrics

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, directory: str | Path | None = None) -> Path:
        self._check_fitted()
        directory = Path(directory or settings.MODEL_ARTIFACTS_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name.replace(' ', '_').lower()}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Model saved → {path}")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BaseYieldModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Model loaded ← {path}")
        return obj

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet. Call fit() first.")
