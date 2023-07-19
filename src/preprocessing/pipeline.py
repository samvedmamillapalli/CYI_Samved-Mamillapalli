"""
src/preprocessing/pipeline.py

End-to-end preprocessing pipeline:
  raw CSVs → cleaned → feature-engineered → normalized → train/test split

Outputs saved to data/processed/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import logger
from src.preprocessing.cleaner import weather_cleaner, soil_cleaner, crop_cleaner
from src.preprocessing.feature_engineer import build_features
from src.preprocessing.normalizer import FeatureNormalizer, TARGET_COLUMN
from config import settings


PROCESSED_DIR = Path(settings.PROCESSED_DATA_DIR)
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

    # 2. Join all sources + engineer methodology features
    merged = build_features(weather_df, soil_df, crop_df)

    # 3. Split features / target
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

    # 4. Normalize
    normalizer = FeatureNormalizer()
    X_train_arr = normalizer.fit_transform(X_train)
    X_test_arr  = normalizer.transform(X_test)

    # Convert back to DataFrames for downstream readability
    X_train_norm = pd.DataFrame(X_train_arr, columns=normalizer.feature_names_out)
    X_test_norm  = pd.DataFrame(X_test_arr,  columns=normalizer.feature_names_out)

    # 5. Save outputs
    X_train_norm.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test_norm.to_csv(PROCESSED_DIR / "X_test.csv",  index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv",  index=False)
    normalizer.save(Path(settings.MODEL_ARTIFACTS_DIR) / "normalizer.pkl")

    logger.info("=== Preprocessing Pipeline Complete ===")
    return X_train_norm, X_test_norm, y_train, y_test


def _find_first_csv(directory: Path) -> Path | None:
    if not directory.exists() or not directory.is_dir():
        return None
    csv_files = sorted(directory.glob("*.csv"))
    return csv_files[0] if csv_files else None


def _generate_demo_raw_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(settings.DEMO_RANDOM_SEED)
    fields = [f"field_{i}" for i in range(1, 6)]
    timestamps = pd.date_range("2023-01-01", periods=240, freq="D")

    weather_rows = []
    soil_rows = []
    for field_id in fields:
        phase = rng.uniform(0, 2 * np.pi)
        for ts in timestamps:
            day = ts.dayofyear
            seasonal_temp = 18 + 9 * np.sin((2 * np.pi * day / 365) + phase)
            temperature = seasonal_temp + rng.normal(0, 2)
            precipitation = max(0.0, rng.gamma(1.5, 3.0) - 2.0)
            moisture = np.clip(25 + 0.2 * precipitation + rng.normal(0, 4), 5, 65)

            weather_rows.append(
                {
                    "field_id": field_id,
                    "timestamp": ts,
                    "temperature_c": temperature,
                    "temperature_c_max": temperature + rng.uniform(1.0, 4.0),
                    "temperature_c_min": temperature - rng.uniform(1.0, 4.0),
                    "humidity_pct": np.clip(55 + rng.normal(0, 12), 10, 98),
                    "precipitation_mm": precipitation,
                    "wind_speed_ms": np.clip(rng.normal(3.5, 1.2), 0, 15),
                    "solar_radiation_wm2": np.clip(rng.normal(450, 120), 50, 1000),
                }
            )

            soil_rows.append(
                {
                    "field_id": field_id,
                    "timestamp": ts,
                    "moisture_pct": moisture,
                    "ph": np.clip(rng.normal(6.5, 0.4), 4.5, 8.5),
                    "nitrogen_ppm": np.clip(rng.normal(30, 8), 3, 90),
                    "phosphorus_ppm": np.clip(rng.normal(20, 6), 2, 70),
                    "potassium_ppm": np.clip(rng.normal(25, 7), 2, 90),
                    "organic_matter_pct": np.clip(rng.normal(4.0, 1.1), 0.4, 12),
                }
            )

    weather_df = pd.DataFrame(weather_rows)
    soil_df = pd.DataFrame(soil_rows)

    crop_rows = []
    for field_id in fields:
        field_weather = weather_df[weather_df["field_id"] == field_id]
        field_soil = soil_df[soil_df["field_id"] == field_id]

        fertilizer = float(np.clip(rng.normal(130, 25), 40, 260))
        pesticide = float(np.clip(rng.normal(10, 2.5), 1, 30))
        irrigation = str(rng.choice(["drip", "rainfed", "sprinkler"]))
        crop_type = str(rng.choice(["corn", "soybean", "wheat"]))

        avg_temp = float(field_weather["temperature_c"].mean())
        total_rain = float(field_weather["precipitation_mm"].sum())
        avg_moisture = float(field_soil["moisture_pct"].mean())

        yield_kg_per_ha = (
            3000
            + (avg_temp * 35)
            + (total_rain * 2.0)
            + (avg_moisture * 25)
            + (fertilizer * 7)
            + rng.normal(0, 350)
        )

        crop_rows.append(
            {
                "field_id": field_id,
                "crop_type": crop_type,
                "growing_season": 2023,
                "yield_kg_per_ha": float(max(500, yield_kg_per_ha)),
                "fertilizer_kg_per_ha": fertilizer,
                "pesticide_kg_per_ha": pesticide,
                "irrigation_method": irrigation,
                "soil_type": str(rng.choice(["loam", "clay", "sandy_loam"])),
                "state_code": str(rng.choice(["MN", "IA", "NE"])),
            }
        )

    crop_df = pd.DataFrame(crop_rows)
    return weather_df, soil_df, crop_df


def load_raw_inputs_or_demo() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    weather_path = _find_first_csv(Path(settings.RAW_WEATHER_DIR))
    soil_path = _find_first_csv(Path(settings.RAW_SOIL_DIR))
    crop_path = _find_first_csv(Path(settings.RAW_CROP_DIR))

    if weather_path and soil_path and crop_path:
        logger.info(
            f"Loading raw CSVs | weather={weather_path} | soil={soil_path} | crop={crop_path}"
        )
        return pd.read_csv(weather_path), pd.read_csv(soil_path), pd.read_csv(crop_path)

    if settings.DEMO_MODE:
        logger.warning(
            "Raw CSV files not found in configured raw directories; using deterministic demo raw data."
        )
        return _generate_demo_raw_inputs()

    raise FileNotFoundError(
        "Raw preprocessing inputs not found. Add CSV files to RAW_WEATHER_DIR/RAW_SOIL_DIR/RAW_CROP_DIR or set DEMO_MODE=true."
    )


def main() -> None:
    weather_df, soil_df, crop_df = load_raw_inputs_or_demo()
    run_preprocessing(weather_df, soil_df, crop_df)


if __name__ == "__main__":
    main()
