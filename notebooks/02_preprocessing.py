# Notebook 02 — Preprocessing & Feature Engineering
# Run after 01_data_exploration.py confirms data quality.

# %% [markdown]
# # 02 — Preprocessing & Feature Engineering
#
# Applies the full preprocessing pipeline:
#   1. Cleaning (clip bounds, fill gaps)
#   2. Feature engineering (GDD, rolling aggregates, SMI, lag features)
#   3. Normalization (StandardScaler + OneHotEncoder)
#   4. Train/test split
#
# Outputs saved to `data/processed/`.

# %% [code]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.preprocessing.cleaner import weather_cleaner, soil_cleaner, crop_cleaner
from src.preprocessing.feature_engineer import (
    compute_gdd,
    add_rolling_weather_features,
    compute_soil_moisture_index,
    flag_irrigation,
    compute_fertilizer_efficiency,
)
from src.preprocessing.normalizer import FeatureNormalizer

# ---- Load raw consolidated data ---------------------------------- #
weather_df = pd.read_csv("data/raw/weather/noaa_2010-01-01_2023-08-31.csv",
                          parse_dates=["timestamp"])
soil_df    = pd.read_csv("data/raw/soil/soil_consolidated.csv",
                          parse_dates=["timestamp"])
crop_df    = pd.read_csv("data/raw/crop_performance/crop_records_consolidated.csv")

# %% [code]
# ---- Step 1: Clean ------------------------------------------------ #
weather_clean = weather_cleaner.clean(weather_df, "weather")
soil_clean    = soil_cleaner.clean(soil_df,       "soil")
crop_clean    = crop_cleaner.clean(crop_df,        "crop")

print(f"After cleaning:")
print(f"  Weather: {len(weather_df)} → {len(weather_clean)}")
print(f"  Soil:    {len(soil_df)} → {len(soil_clean)}")
print(f"  Crop:    {len(crop_df)} → {len(crop_clean)}")

# %% [code]
# ---- Step 2: Feature Engineering --------------------------------- #

# Weather rolling features
weather_fe = add_rolling_weather_features(weather_clean, windows=[7, 14, 30])
print(f"Weather features added: {weather_fe.shape[1]} columns")

# Soil moisture index
if "moisture_pct" in soil_clean.columns:
    soil_clean["soil_moisture_index"] = compute_soil_moisture_index(soil_clean)
    print(f"SMI range: [{soil_clean['soil_moisture_index'].min():.2f}, "
          f"{soil_clean['soil_moisture_index'].max():.2f}]")

# Crop features
if "irrigation_method" in crop_clean.columns:
    crop_clean["is_irrigated"] = flag_irrigation(crop_clean)
    print(f"Irrigated fraction: {crop_clean['is_irrigated'].mean():.1%}")

if all(c in crop_clean.columns for c in ["yield_kg_per_ha", "fertilizer_kg_per_ha"]):
    crop_clean["fertilizer_efficiency"] = compute_fertilizer_efficiency(crop_clean)

# %% [code]
# ---- Step 3: Inspect engineered features ------------------------- #
# TODO: replace with merged DataFrame once join is implemented
feature_preview = crop_clean.describe()
print(feature_preview)

# %% [code]
# ---- Step 4: Normalize & split ----------------------------------- #
# TODO: replace crop_clean with the merged feature DataFrame
from sklearn.model_selection import train_test_split

TARGET = "yield_kg_per_ha"
if TARGET in crop_clean.columns:
    X = crop_clean.drop(columns=[TARGET])
    y = crop_clean[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    normalizer = FeatureNormalizer()
    X_train_norm = pd.DataFrame(
        normalizer.fit_transform(X_train),
        columns=normalizer.feature_names_out,
    )
    X_test_norm = pd.DataFrame(
        normalizer.transform(X_test),
        columns=normalizer.feature_names_out,
    )

    print(f"Train: {X_train_norm.shape} | Test: {X_test_norm.shape}")

    # Save
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    X_train_norm.to_csv("data/processed/X_train.csv", index=False)
    X_test_norm.to_csv("data/processed/X_test.csv",  index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv",  index=False)
    print("Processed data saved to data/processed/")
