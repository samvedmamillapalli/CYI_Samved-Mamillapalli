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
    Join all three source DataFrames and engineer the full feature set.

    TODO: Implement the join keys (field_id, timestamp/season) and
          call each feature function above in sequence.
    """
    # TODO: merge weather_df + soil_df on field_id + date
    # TODO: merge result with crop_df on field_id + growing_season
    # TODO: call compute_gdd, add_rolling_weather_features, compute_soil_moisture_index
    # TODO: call add_lag_features for key weather and soil columns
    # TODO: call flag_irrigation, compute_fertilizer_efficiency
    raise NotImplementedError(
        "Implement build_features() once data join keys are confirmed."
    )
