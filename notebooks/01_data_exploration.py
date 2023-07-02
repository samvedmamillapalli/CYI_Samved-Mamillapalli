# Notebook 01 — Data Exploration

# %% [markdown]
# # 01 — Exploratory Data Analysis (Research-Aligned)
#
# **Purpose**
# - Audit raw agricultural data quality and distributions before preprocessing.
# - Verify basic scientific context against the written methodology:
#   weather + soil + crop sources, 2010–2023 era records, and crop/state coverage.
#
# **Inputs**
# - Preferred: CSVs under configured raw directories (`RAW_WEATHER_DIR`, `RAW_SOIL_DIR`, `RAW_CROP_DIR`).
# - Fallback: deterministic demo raw data if `DEMO_MODE=true` and private data is unavailable.
#
# **Outputs / Artifacts**
# - `reports/figures/01_weather_distributions.png`
# - `reports/figures/01_soil_distributions.png`
# - `reports/figures/01_crop_yield_overview.png`
# - `reports/figures/01_weather_correlation.png`
# - `reports/eda_data_summary.csv`

# %%
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing.pipeline import load_raw_inputs_or_demo

sns.set_theme(style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 80)

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(parents=True, exist_ok=True)


def _save_show(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


weather_df, soil_df, crop_df = load_raw_inputs_or_demo()

print(f"Weather shape: {weather_df.shape}")
print(f"Soil shape:    {soil_df.shape}")
print(f"Crop shape:    {crop_df.shape}")

# %%
# Data-type and missingness audit
for label, df in (("Weather", weather_df), ("Soil", soil_df), ("Crop", crop_df)):
    print(f"\n=== {label} ===")
    print(df.dtypes.sort_index().to_string())
    print("\nNull rates (%):")
    print((df.isnull().mean() * 100).round(2).sort_values(ascending=False).to_string())

# %%
# Summary table for report linkage
summary_rows = []

def _minmax_year(df: pd.DataFrame, ts_col: str) -> tuple[object, object]:
    if ts_col not in df.columns:
        return (np.nan, np.nan)
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    if ts.notna().sum() == 0:
        return (np.nan, np.nan)
    return (int(ts.min().year), int(ts.max().year))


weather_min_y, weather_max_y = _minmax_year(weather_df, "timestamp")
soil_min_y, soil_max_y = _minmax_year(soil_df, "timestamp")

summary_rows.append(
    {
        "source": "weather",
        "rows": len(weather_df),
        "columns": weather_df.shape[1],
        "year_min": weather_min_y,
        "year_max": weather_max_y,
        "unique_fields": weather_df.get("field_id", pd.Series(dtype=object)).nunique(),
    }
)
summary_rows.append(
    {
        "source": "soil",
        "rows": len(soil_df),
        "columns": soil_df.shape[1],
        "year_min": soil_min_y,
        "year_max": soil_max_y,
        "unique_fields": soil_df.get("field_id", pd.Series(dtype=object)).nunique(),
    }
)
summary_rows.append(
    {
        "source": "crop",
        "rows": len(crop_df),
        "columns": crop_df.shape[1],
        "year_min": pd.to_numeric(crop_df.get("growing_season"), errors="coerce").min(),
        "year_max": pd.to_numeric(crop_df.get("growing_season"), errors="coerce").max(),
        "unique_fields": crop_df.get("field_id", pd.Series(dtype=object)).nunique(),
    }
)

summary_df = pd.DataFrame(summary_rows)
print("\nDataset summary:")
print(summary_df.to_string(index=False))
summary_df.to_csv("reports/eda_data_summary.csv", index=False)

# %%
# Weather distribution plots
if "timestamp" in weather_df.columns:
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"], errors="coerce")
    weather_df["month"] = weather_df["timestamp"].dt.month

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
if {"temperature_c", "month"}.issubset(weather_df.columns):
    sns.boxplot(data=weather_df, x="month", y="temperature_c", ax=axes[0])
    axes[0].set_title("Monthly Temperature Distribution")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Temperature (C)")
else:
    axes[0].text(0.5, 0.5, "temperature_c unavailable", ha="center", va="center")

if "precipitation_mm" in weather_df.columns:
    sns.histplot(weather_df["precipitation_mm"].dropna(), bins=40, ax=axes[1])
    axes[1].set_title("Precipitation Distribution")
    axes[1].set_xlabel("Precipitation (mm)")
else:
    axes[1].text(0.5, 0.5, "precipitation_mm unavailable", ha="center", va="center")

_save_show(FIG_DIR / "01_weather_distributions.png")

# %%
# Soil distribution plots
soil_cols = ["moisture_pct", "ph", "nitrogen_ppm", "phosphorus_ppm", "potassium_ppm"]
available_soil_cols = [c for c in soil_cols if c in soil_df.columns]

if available_soil_cols:
    fig, axes = plt.subplots(1, len(available_soil_cols), figsize=(4 * len(available_soil_cols), 4))
    if len(available_soil_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, available_soil_cols):
        sns.histplot(soil_df[col].dropna(), bins=30, ax=ax)
        ax.set_title(col)
    _save_show(FIG_DIR / "01_soil_distributions.png")
else:
    print("No expected soil columns available for distribution plotting.")

# %%
# Crop yield overview (crop type, season, state)
if "yield_kg_per_ha" in crop_df.columns:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    if "crop_type" in crop_df.columns:
        sns.boxplot(data=crop_df, x="crop_type", y="yield_kg_per_ha", ax=axes[0])
        axes[0].tick_params(axis="x", rotation=25)
        axes[0].set_title("Yield by Crop Type")
    else:
        axes[0].text(0.5, 0.5, "crop_type unavailable", ha="center", va="center")

    if "growing_season" in crop_df.columns:
        season_means = (
            crop_df.groupby("growing_season", as_index=False)["yield_kg_per_ha"].mean()
            .sort_values("growing_season")
        )
        axes[1].plot(season_means["growing_season"], season_means["yield_kg_per_ha"], marker="o")
        axes[1].set_title("Mean Yield by Season")
        axes[1].set_xlabel("Growing Season")
        axes[1].set_ylabel("Yield (kg/ha)")
    else:
        axes[1].text(0.5, 0.5, "growing_season unavailable", ha="center", va="center")

    if "state_code" in crop_df.columns:
        state_means = (
            crop_df.groupby("state_code", as_index=False)["yield_kg_per_ha"].mean()
            .sort_values("yield_kg_per_ha", ascending=False)
        )
        sns.barplot(data=state_means, x="state_code", y="yield_kg_per_ha", ax=axes[2])
        axes[2].set_title("Mean Yield by State")
        axes[2].set_xlabel("State")
    else:
        axes[2].text(0.5, 0.5, "state_code unavailable", ha="center", va="center")

    _save_show(FIG_DIR / "01_crop_yield_overview.png")
else:
    print("yield_kg_per_ha unavailable; skipping crop-yield plots.")

# %%
# Weather correlation matrix (numeric-only, source-local)
weather_numeric = weather_df.select_dtypes(include=[np.number]).copy()
keep_cols = [
    c
    for c in [
        "temperature_c",
        "temperature_c_max",
        "temperature_c_min",
        "humidity_pct",
        "precipitation_mm",
        "wind_speed_ms",
        "solar_radiation_wm2",
    ]
    if c in weather_numeric.columns
]

if len(keep_cols) >= 2:
    corr = weather_numeric[keep_cols].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Weather Variable Correlation Matrix")
    _save_show(FIG_DIR / "01_weather_correlation.png")
else:
    print("Insufficient weather numeric columns for correlation heatmap.")

# %% [markdown]
# ## Notes for Reproducibility
# - This notebook intentionally avoids private API keys and will run in demo mode if raw private datasets are unavailable.
# - It does not fabricate paper-final metrics; those are produced downstream after training/evaluation notebooks are run.
