"""
src/preprocessing/feature_engineer.py

Creates derived features used by the ML models.

Key feature groups:
  - Growing Degree Days (GDD) — cumulative heat units for crop growth
  - Rainfall deficit / surplus relative to historical averages
  - Soil Moisture Index (SMI)
  - Fertilizer efficiency ratio (yield / fertilizer applied)
  - Rolling weather aggregates (7-day, 30-day)
  - Irrigation scenario flags (rainfed vs. irrigated)
  - Lag features for time-series models
  - Interaction terms (e.g. temperature × moisture)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import logger


# ------------------------------------------------------------------ #
# Growing Degree Days
# ------------------------------------------------------------------ #

def compute_gdd(
    df: pd.DataFrame,
    t_max_col: str = "temperature_c_max",
    t_min_col: str = "temperature_c_min",
    t_base: float = 10.0,
    t_cap: float = 30.0,
) -> pd.Series:
    """
    Compute daily Growing Degree Days (GDD).

    GDD = max(0, ((min(T_max, T_cap) + max(T_min, T_base)) / 2) - T_base)

    Parameters
    ----------
    t_base : lower threshold for crop growth (°C), default = 10 (corn)
    t_cap  : upper threshold (°C), crops do not benefit above this
    """
    t_max = df[t_max_col].clip(upper=t_cap)
    t_min = df[t_min_col].clip(lower=t_base)
    gdd = ((t_max + t_min) / 2 - t_base).clip(lower=0)
    return gdd.rename("gdd")


def compute_cumulative_gdd(
    df: pd.DataFrame,
    gdd_col: str = "gdd",
    group_col: str = "field_id",
) -> pd.Series:
    """Cumulative GDD from planting date, grouped by field."""
    return df.groupby(group_col)[gdd_col].cumsum().rename("cumulative_gdd")


# ------------------------------------------------------------------ #
# Rolling Weather Aggregates
# ------------------------------------------------------------------ #

def add_rolling_weather_features(
    df: pd.DataFrame,
    windows: list[int] = [7, 14, 30],
    target_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Add rolling mean and sum features for weather variables.

    Requires df to be sorted by timestamp.
    """
    df = df.sort_values("timestamp")
    if target_cols is None:
        target_cols = [
            "temperature_c", "humidity_pct",
            "precipitation_mm", "wind_speed_ms",
        ]

    for col in target_cols:
        if col not in df.columns:
            continue
        for window in windows:
            df[f"{col}_rolling{window}d_mean"] = (
                df[col].rolling(window, min_periods=1).mean()
            )
            if col == "precipitation_mm":
                df[f"{col}_rolling{window}d_sum"] = (
                    df[col].rolling(window, min_periods=1).sum()
                )

    logger.debug(
        f"Added rolling features for {len(target_cols)} columns "
        f"over windows {windows}"
    )
    return df


# ------------------------------------------------------------------ #
# Soil Moisture Index
# ------------------------------------------------------------------ #

def compute_soil_moisture_index(
    df: pd.DataFrame,
    moisture_col: str = "moisture_pct",
    field_capacity: float = 35.0,
    wilting_point: float = 15.0,
) -> pd.Series:
    """
    Soil Moisture Index (SMI): normalized [0, 1] between wilting point and field capacity.

    SMI = (moisture - wilting_point) / (field_capacity - wilting_point)
    """
    smi = (df[moisture_col] - wilting_point) / (field_capacity - wilting_point)
    return smi.clip(0, 1).rename("soil_moisture_index")


# ------------------------------------------------------------------ #
# Lag Features (for time-series models)
# ------------------------------------------------------------------ #

def add_lag_features(
    df: pd.DataFrame,
    cols: list[str],
    lags: list[int] = [1, 7, 30],
    group_col: str | None = None,
) -> pd.DataFrame:
    """
    Add lag features for the given columns.

    Parameters
    ----------
    cols      : columns to create lags for
    lags      : lag steps (in time units matching df index/sort order)
    group_col : if set, compute lags within each group (e.g. per field)
    """
    for col in cols:
        if col not in df.columns:
            continue
        for lag in lags:
            lag_name = f"{col}_lag{lag}"
            if group_col and group_col in df.columns:
                df[lag_name] = df.groupby(group_col)[col].shift(lag)
            else:
                df[lag_name] = df[col].shift(lag)
    logger.debug(f"Added {len(cols) * len(lags)} lag features")
    return df


# ------------------------------------------------------------------ #
# Irrigation Scenario Flags
# ------------------------------------------------------------------ #

IRRIGATED_METHODS = {"drip", "sprinkler", "center pivot", "flood", "furrow", "sub-irrigation"}

def flag_irrigation(df: pd.DataFrame, method_col: str = "irrigation_method") -> pd.Series:
    """Binary flag: 1 = irrigated, 0 = rainfed."""
    if method_col not in df.columns:
        return pd.Series(np.nan, index=df.index, name="is_irrigated")
    irrigated = df[method_col].str.strip().str.lower().isin(IRRIGATED_METHODS)
    return irrigated.astype(int).rename("is_irrigated")


# ------------------------------------------------------------------ #
# Fertilizer Efficiency
# ------------------------------------------------------------------ #

def compute_fertilizer_efficiency(
    df: pd.DataFrame,
    yield_col: str = "yield_kg_per_ha",
    fertilizer_col: str = "fertilizer_kg_per_ha",
) -> pd.Series:
    """Yield produced per unit of fertilizer applied (kg yield / kg fertilizer)."""
    efficiency = df[yield_col] / df[fertilizer_col].replace(0, np.nan)
    return efficiency.rename("fertilizer_efficiency")


# ------------------------------------------------------------------ #
# Master feature builder
# ------------------------------------------------------------------ #

def build_features(
    weather_df: pd.DataFrame,
    soil_df: pd.DataFrame,
    crop_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join all three source DataFrames and engineer field-season level features.

    Join strategy (2023 research-faithful pragmatic default):
      1) Build daily records per field from weather and soil on (field_id, date)
      2) Derive growing season as year(date)
      3) Aggregate daily measurements to field-season features
      4) Join with crop outcomes on (field_id, growing_season)
    """
    weather = weather_df.copy()
    soil = soil_df.copy()
    crop = crop_df.copy()

    if weather.empty or crop.empty:
        logger.warning("Weather or crop dataframe is empty; returning crop dataframe only.")
        return crop

    if "field_id" not in weather.columns and "station_id" in weather.columns:
        weather["field_id"] = weather["station_id"]
    if "field_id" not in soil.columns and "sensor_id" in soil.columns:
        soil["field_id"] = soil["sensor_id"]

    weather["timestamp"] = pd.to_datetime(weather["timestamp"], errors="coerce")
    weather = weather.dropna(subset=["timestamp", "field_id"]).copy()
    weather["date"] = weather["timestamp"].dt.floor("D")

    if "timestamp" in soil.columns:
        soil["timestamp"] = pd.to_datetime(soil["timestamp"], errors="coerce")
        soil = soil.dropna(subset=["timestamp", "field_id"]).copy()
        soil["date"] = soil["timestamp"].dt.floor("D")
    else:
        soil = pd.DataFrame(columns=["field_id", "date"])

    # Ensure GDD inputs exist.
    if "temperature_c_max" not in weather.columns:
        weather["temperature_c_max"] = weather.get("temperature_c", np.nan)
    if "temperature_c_min" not in weather.columns:
        weather["temperature_c_min"] = weather.get("temperature_c", np.nan)

    weather["gdd"] = compute_gdd(weather)
    weather = weather.sort_values(["field_id", "timestamp"]).reset_index(drop=True)
    weather = add_rolling_weather_features(weather)

    weather_daily = (
        weather.groupby(["field_id", "date"], as_index=False)
        .agg(
            temperature_c=("temperature_c", "mean"),
            humidity_pct=("humidity_pct", "mean"),
            precipitation_mm=("precipitation_mm", "sum"),
            wind_speed_ms=("wind_speed_ms", "mean"),
            solar_radiation_wm2=("solar_radiation_wm2", "mean"),
            temperature_c_max=("temperature_c_max", "max"),
            temperature_c_min=("temperature_c_min", "min"),
            gdd=("gdd", "sum"),
        )
    )

    if not soil.empty:
        soil_daily = (
            soil.groupby(["field_id", "date"], as_index=False)
            .agg(
                moisture_pct=("moisture_pct", "mean"),
                ph=("ph", "mean"),
                nitrogen_ppm=("nitrogen_ppm", "mean"),
                phosphorus_ppm=("phosphorus_ppm", "mean"),
                potassium_ppm=("potassium_ppm", "mean"),
                organic_matter_pct=("organic_matter_pct", "mean"),
            )
        )
        soil_daily["soil_moisture_index"] = compute_soil_moisture_index(soil_daily)
    else:
        soil_daily = pd.DataFrame(columns=["field_id", "date", "soil_moisture_index"])

    daily = weather_daily.merge(soil_daily, on=["field_id", "date"], how="left")
    daily["growing_season"] = pd.to_datetime(daily["date"]).dt.year
    daily = daily.sort_values(["field_id", "date"]).reset_index(drop=True)

    daily["cumulative_gdd"] = compute_cumulative_gdd(daily, gdd_col="gdd", group_col="field_id")
    daily = add_lag_features(
        daily,
        cols=["temperature_c", "precipitation_mm", "moisture_pct", "soil_moisture_index"],
        lags=[1, 7, 30],
        group_col="field_id",
    )

    season_features = (
        daily.groupby(["field_id", "growing_season"], as_index=False)
        .agg(
            temperature_c=("temperature_c", "mean"),
            humidity_pct=("humidity_pct", "mean"),
            precipitation_mm=("precipitation_mm", "sum"),
            wind_speed_ms=("wind_speed_ms", "mean"),
            solar_radiation_wm2=("solar_radiation_wm2", "mean"),
            moisture_pct=("moisture_pct", "mean"),
            ph=("ph", "mean"),
            nitrogen_ppm=("nitrogen_ppm", "mean"),
            phosphorus_ppm=("phosphorus_ppm", "mean"),
            potassium_ppm=("potassium_ppm", "mean"),
            organic_matter_pct=("organic_matter_pct", "mean"),
            soil_moisture_index=("soil_moisture_index", "mean"),
            gdd=("gdd", "sum"),
            cumulative_gdd=("cumulative_gdd", "max"),
            temperature_c_lag1=("temperature_c_lag1", "mean"),
            precipitation_mm_lag7=("precipitation_mm_lag7", "mean"),
            soil_moisture_index_lag30=("soil_moisture_index_lag30", "mean"),
        )
    )

    crop["growing_season"] = pd.to_numeric(crop.get("growing_season"), errors="coerce")
    crop = crop.dropna(subset=["field_id", "growing_season"]).copy()
    crop["growing_season"] = crop["growing_season"].astype(int)

    if "irrigation_method" in crop.columns:
        crop["is_irrigated"] = flag_irrigation(crop)
    if all(c in crop.columns for c in ("yield_kg_per_ha", "fertilizer_kg_per_ha")):
        crop["fertilizer_efficiency"] = compute_fertilizer_efficiency(crop)

    merged = crop.merge(season_features, on=["field_id", "growing_season"], how="left")
    merged = merged.drop_duplicates(subset=["field_id", "crop_type", "growing_season"]) 

    logger.info(f"Feature build complete | rows={len(merged)} | columns={len(merged.columns)}")
    return merged
