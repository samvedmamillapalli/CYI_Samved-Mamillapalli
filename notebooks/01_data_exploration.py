# Notebook 01 — Data Exploration
# Run cells sequentially. Replace placeholders with actual data paths.

# %% [markdown]
# # 01 — Exploratory Data Analysis
# **Research:** AI-Driven Crop Yield Prediction | Jan–Aug 2023
# 
# This notebook explores the three raw data sources:
#   - Weather station records
#   - Soil sensor readings
#   - Historical crop performance records
#
# **Goal:** Understand distributions, missing value patterns,
# correlations, and seasonal trends before preprocessing.

# %% [code]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 50)

# ---- Load raw data ------------------------------------------------ #
# TODO: update paths to your actual raw data files after running the pipeline
WEATHER_PATH = "data/raw/weather/noaa_2010-01-01_2023-08-31.csv"
SOIL_PATH    = "data/raw/soil/soil_consolidated.csv"
CROP_PATH    = "data/raw/crop_performance/crop_records_consolidated.csv"

weather_df = pd.read_csv(WEATHER_PATH, parse_dates=["timestamp"])
soil_df    = pd.read_csv(SOIL_PATH,   parse_dates=["timestamp"])
crop_df    = pd.read_csv(CROP_PATH)

print(f"Weather: {weather_df.shape}")
print(f"Soil:    {soil_df.shape}")
print(f"Crop:    {crop_df.shape}")

# %% [code]
# ---- Shape & missing values --------------------------------------- #
for name, df in [("Weather", weather_df), ("Soil", soil_df), ("Crop", crop_df)]:
    print(f"\n=== {name} ===")
    print(df.dtypes)
    print("\nNull rates:")
    print((df.isnull().mean() * 100).round(1).to_string())

# %% [code]
# ---- Weather: temperature distribution by season ----------------- #
weather_df["month"] = weather_df["timestamp"].dt.month
weather_df["year"]  = weather_df["timestamp"].dt.year

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=weather_df, x="month", y="temperature_c", ax=axes[0])
axes[0].set_title("Temperature Distribution by Month")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Temperature (°C)")

sns.histplot(weather_df["precipitation_mm"].dropna(), bins=50, ax=axes[1])
axes[1].set_title("Precipitation Distribution")
axes[1].set_xlabel("Precipitation (mm)")
plt.tight_layout()
plt.savefig("reports/figures/01_weather_distributions.png", dpi=150)
plt.show()

# %% [code]
# ---- Soil: NPK and pH distributions ------------------------------ #
soil_nutrients = ["nitrogen_ppm", "phosphorus_ppm", "potassium_ppm", "ph"]
fig, axes = plt.subplots(1, len(soil_nutrients), figsize=(16, 4))
for ax, col in zip(axes, soil_nutrients):
    if col in soil_df.columns:
        sns.histplot(soil_df[col].dropna(), bins=30, ax=ax)
        ax.set_title(col)
plt.tight_layout()
plt.savefig("reports/figures/01_soil_nutrients.png", dpi=150)
plt.show()

# %% [code]
# ---- Crop: yield by crop type and season ------------------------- #
if "crop_type" in crop_df.columns and "yield_kg_per_ha" in crop_df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.boxplot(data=crop_df, x="crop_type", y="yield_kg_per_ha", ax=axes[0])
    axes[0].set_title("Yield Distribution by Crop Type")
    axes[0].tick_params(axis="x", rotation=30)

    if "growing_season" in crop_df.columns:
        crop_df.groupby("growing_season")["yield_kg_per_ha"].mean().plot(ax=axes[1])
        axes[1].set_title("Average Yield Trend by Season")
        axes[1].set_ylabel("Yield (kg/ha)")

    plt.tight_layout()
    plt.savefig("reports/figures/01_crop_yield_overview.png", dpi=150)
    plt.show()

# %% [code]
# ---- Correlation heatmap (weather + crop merged) ----------------- #
# TODO: implement merge on field_id and date after join keys confirmed
# merged = ...
# sns.heatmap(merged.corr(), annot=True, fmt=".2f")
print("TODO: implement cross-source correlation analysis after data join")
