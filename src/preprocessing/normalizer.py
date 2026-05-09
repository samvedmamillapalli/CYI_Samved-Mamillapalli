"""
src/preprocessing/normalizer.py

Scales and encodes features before they are fed into ML models.

Provides:
  - StandardScaler wrapper (zero mean, unit variance) — default for regression
  - MinMaxScaler wrapper — useful when bounded [0,1] features are preferred
  - OneHotEncoder for categorical variables (crop_type, soil_type, etc.)
  - A pipeline composer that fits on training data and transforms test data

All fitted scalers/encoders are saved to disk so the same transforms
can be applied at inference time without re-fitting.
"""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from config import logger, settings


# ------------------------------------------------------------------ #
# Default feature column groups
# ------------------------------------------------------------------ #

NUMERIC_FEATURES = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_ms",
    "solar_radiation_wm2",
    "moisture_pct",
    "soil_moisture_index",
    "ph",
    "nitrogen_ppm",
    "phosphorus_ppm",
    "potassium_ppm",
    "organic_matter_pct",
    "gdd",
    "cumulative_gdd",
    "fertilizer_kg_per_ha",
    "pesticide_kg_per_ha",
    "fertilizer_efficiency",
    "is_irrigated",
]

CATEGORICAL_FEATURES = [
    "crop_type",
    "irrigation_method",
    "soil_type",
    "state_code",
]

TARGET_COLUMN = "yield_kg_per_ha"


# ------------------------------------------------------------------ #
# Preprocessing pipeline builder
# ------------------------------------------------------------------ #

class FeatureNormalizer:
    """
    Builds and manages a scikit-learn ColumnTransformer that:
      - StandardScales all numeric features
      - OneHotEncodes all categorical features

    Usage
    -----
    normalizer = FeatureNormalizer()
    X_train_transformed = normalizer.fit_transform(train_df)
    X_test_transformed  = normalizer.transform(test_df)
    normalizer.save("models/artifacts/normalizer.pkl")
    """

    def __init__(
        self,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        scaler: str = "standard",   # "standard" | "minmax"
    ) -> None:
        self.numeric_features = numeric_features or NUMERIC_FEATURES
        self.categorical_features = categorical_features or CATEGORICAL_FEATURES
        self._scaler_cls = StandardScaler if scaler == "standard" else MinMaxScaler
        self._pipeline: ColumnTransformer | None = None
        self.feature_names_out: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureNormalizer":
        num_cols = [c for c in self.numeric_features if c in df.columns]
        cat_cols = [c for c in self.categorical_features if c in df.columns]

        transformers = []
        if num_cols:
            transformers.append(("num", self._scaler_cls(), num_cols))
        if cat_cols:
            transformers.append((
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ))

        self._pipeline = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True,
        )
        self._pipeline.fit(df)
        self.feature_names_out = list(self._pipeline.get_feature_names_out())
        logger.info(
            f"Normalizer fitted | numeric={len(num_cols)} | "
            f"categorical={len(cat_cols)} | "
            f"output_features={len(self.feature_names_out)}"
        )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Call fit() before transform().")
        return self._pipeline.transform(df)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Normalizer saved → {path}")

    @classmethod
    def load(cls, path: str | Path) -> "FeatureNormalizer":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Normalizer loaded ← {path}")
        return obj
