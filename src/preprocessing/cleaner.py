"""
src/preprocessing/cleaner.py

Cleans raw DataFrames for each data source:
  - Drops fully-empty rows
  - Removes duplicates
  - Clips physically impossible sensor values
  - Flags and optionally drops high-missingness columns
  - Interpolates short gaps in time-series data
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from config import logger


# ------------------------------------------------------------------ #
# Domain-specific valid ranges for automated outlier clipping
# ------------------------------------------------------------------ #
WEATHER_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature_c":     (-60.0,  60.0),
    "humidity_pct":      (0.0,   100.0),
    "precipitation_mm":  (0.0,  2000.0),   # daily
    "wind_speed_ms":     (0.0,   120.0),
    "solar_radiation_wm2": (0.0, 1500.0),
}

SOIL_BOUNDS: dict[str, tuple[float, float]] = {
    "moisture_pct":      (0.0,  100.0),
    "temperature_c":     (-20.0,  60.0),
    "ph":                (0.0,   14.0),
    "nitrogen_ppm":      (0.0, 5000.0),
    "phosphorus_ppm":    (0.0, 5000.0),
    "potassium_ppm":     (0.0, 5000.0),
    "organic_matter_pct":(0.0,  100.0),
}

CROP_BOUNDS: dict[str, tuple[float, float]] = {
    "yield_kg_per_ha":          (0.0,  30_000.0),
    "fertilizer_kg_per_ha":     (0.0,   2_000.0),
    "pesticide_kg_per_ha":      (0.0,     500.0),
}


# ------------------------------------------------------------------ #
# Generic cleaner
# ------------------------------------------------------------------ #

class DataCleaner:
    """
    Applies a standard sequence of cleaning steps to a raw DataFrame.

    Parameters
    ----------
    bounds         : dict mapping column name → (min, max) valid range
    null_threshold : columns with null fraction above this are flagged
    interpolate    : if True, linearly interpolates short time-series gaps
    """

    def __init__(
        self,
        bounds: dict[str, tuple[float, float]] | None = None,
        null_threshold: float = 0.30,
        interpolate: bool = True,
    ) -> None:
        self.bounds = bounds or {}
        self.null_threshold = null_threshold
        self.interpolate = interpolate

    def clean(self, df: pd.DataFrame, source_label: str = "") -> pd.DataFrame:
        tag = f"[{source_label}] " if source_label else ""

        original_len = len(df)
        df = df.dropna(how="all")
        df = df.drop_duplicates()
        min_non_null = int(np.ceil(df.shape[1] * 0.5))
        df = df.dropna(axis=0, thresh=min_non_null)
        logger.debug(f"{tag}Dropped {original_len - len(df)} empty/duplicate rows")

        df = self._clip_bounds(df, tag)
        df = self._flag_high_null(df, tag)

        if self.interpolate and "timestamp" in df.columns:
            df = self._interpolate_gaps(df, tag)

        logger.info(f"{tag}Cleaning complete → {len(df)} rows remaining")
        return df.reset_index(drop=True)

    def _clip_bounds(self, df: pd.DataFrame, tag: str) -> pd.DataFrame:
        for col, (lo, hi) in self.bounds.items():
            if col not in df.columns:
                continue
            out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
            if out_of_range > 0:
                logger.warning(
                    f"{tag}Clipping {out_of_range} out-of-range values in '{col}' "
                    f"to [{lo}, {hi}]"
                )
            df[col] = df[col].clip(lower=lo, upper=hi)
        return df

    def _flag_high_null(self, df: pd.DataFrame, tag: str) -> pd.DataFrame:
        null_rates = df.isnull().mean()
        high = null_rates[null_rates > self.null_threshold]
        if not high.empty:
            logger.warning(
                f"{tag}Columns with >{self.null_threshold*100:.0f}% nulls: "
                f"{high.to_dict()}"
            )
        return df

    @staticmethod
    def _interpolate_gaps(df: pd.DataFrame, tag: str) -> pd.DataFrame:
        """Linear interpolation for numeric columns; max 3-step gap."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.sort_values("timestamp")
        df[numeric_cols] = df[numeric_cols].interpolate(
            method="linear", limit=3, limit_direction="both"
        )
        logger.debug(f"{tag}Interpolated short gaps in {len(numeric_cols)} numeric columns")
        return df


# ------------------------------------------------------------------ #
# Pre-configured cleaners for each data domain
# ------------------------------------------------------------------ #

weather_cleaner = DataCleaner(bounds=WEATHER_BOUNDS, null_threshold=0.20, interpolate=True)
soil_cleaner    = DataCleaner(bounds=SOIL_BOUNDS,   null_threshold=0.30, interpolate=True)
crop_cleaner    = DataCleaner(bounds=CROP_BOUNDS,   null_threshold=0.20, interpolate=False)
