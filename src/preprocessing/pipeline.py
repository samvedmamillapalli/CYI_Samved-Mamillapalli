"""
src/preprocessing/pipeline.py

End-to-end preprocessing pipeline:
  raw CSVs → cleaned → feature-engineered → normalized → train/test split

Outputs saved to data/processed/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import logger
from src.preprocessing.cleaner import weather_cleaner, soil_cleaner, crop_cleaner
from src.preprocessing.feature_engineer import (
    add_rolling_weather_features,
    compute_soil_moisture_index,
    flag_irrigation,
    compute_fertilizer_efficiency,
)
from src.preprocessing.normalizer import FeatureNormalizer, TARGET_COLUMN


PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def run_preprocessing(
    weather_df: pd.DataFrame,
    soil_df: pd.DataFrame,
    crop_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test  (all as DataFrames/Series)
    """
    logger.info("=== Preprocessing Pipeline Start ===")

    # 1. Clean each source
    weather_df = weather_cleaner.clean(weather_df, "weather")
    soil_df    = soil_cleaner.clean(soil_df, "soil")
    crop_df    = crop_cleaner.clean(crop_df, "crop")

    # 2. Feature engineering on weather
    weather_df = add_rolling_weather_features(weather_df)

    # 3. Feature engineering on soil
    if "moisture_pct" in soil_df.columns:
        soil_df["soil_moisture_index"] = compute_soil_moisture_index(soil_df)

    # 4. Feature engineering on crop records
    if "irrigation_method" in crop_df.columns:
        crop_df["is_irrigated"] = flag_irrigation(crop_df)
    if all(c in crop_df.columns for c in ("yield_kg_per_ha", "fertilizer_kg_per_ha")):
        crop_df["fertilizer_efficiency"] = compute_fertilizer_efficiency(crop_df)

    # 5. Join all sources
    # TODO: implement the join once join keys are confirmed
    # merged = build_features(weather_df, soil_df, crop_df)
    merged = crop_df   # placeholder until join is implemented

    # 6. Split features / target
    if TARGET_COLUMN not in merged.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found after merging.")

    X = merged.drop(columns=[TARGET_COLUMN])
    y = merged[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        f"Train/test split | train={len(X_train)} | test={len(X_test)} | "
        f"test_size={test_size}"
    )

    # 7. Normalize
    normalizer = FeatureNormalizer()
    X_train_arr = normalizer.fit_transform(X_train)
    X_test_arr  = normalizer.transform(X_test)

    # Convert back to DataFrames for downstream readability
    X_train_norm = pd.DataFrame(X_train_arr, columns=normalizer.feature_names_out)
    X_test_norm  = pd.DataFrame(X_test_arr,  columns=normalizer.feature_names_out)

    # 8. Save outputs
    X_train_norm.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test_norm.to_csv(PROCESSED_DIR / "X_test.csv",  index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv",  index=False)
    normalizer.save(f"{__import__('config').settings.MODEL_ARTIFACTS_DIR}/normalizer.pkl")

    logger.info("=== Preprocessing Pipeline Complete ===")
    return X_train_norm, X_test_norm, y_train, y_test
