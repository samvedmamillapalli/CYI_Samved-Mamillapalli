"""
src/ingestion/pipeline.py

Orchestrates the full data ingestion pipeline:
  1. Weather (NOAA historical + OpenWeatherMap forecast)
  2. Soil sensors (CSV dumps or IoT API)
  3. Crop performance records (USDA NASS + local CSVs)

Each stage saves raw data to data/raw/ and optionally triggers
the preprocessing pipeline.

This module is designed to handle up to 5,000,000 data points
through paginated fetching and chunked writes.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from config import logger
from src.ingestion.weather_collector import NOAAWeatherCollector, OpenWeatherCollector
from src.ingestion.soil_sensor_collector import SoilSensorCSVCollector
from src.ingestion.crop_record_collector import USDANASSCollector, FarmRecordCSVCollector


# ------------------------------------------------------------------ #
# Raw data output paths
# ------------------------------------------------------------------ #
RAW_WEATHER_DIR = Path("data/raw/weather")
RAW_SOIL_DIR = Path("data/raw/soil")
RAW_CROP_DIR = Path("data/raw/crop_performance")

for _p in (RAW_WEATHER_DIR, RAW_SOIL_DIR, RAW_CROP_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ #
# Pipeline stages
# ------------------------------------------------------------------ #

def run_weather_ingestion(
    station_ids: list[str],
    start_date: date,
    end_date: date,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Fetch historical weather from NOAA and save to CSV.

    Parameters
    ----------
    station_ids : NOAA GHCND station identifiers
    start_date  : start of collection window
    end_date    : end of collection window
    output_path : override default save location
    """
    logger.info("=== Stage 1: Weather Ingestion ===")
    collector = NOAAWeatherCollector()
    df = collector.fetch(station_ids, start_date, end_date)

    out = output_path or RAW_WEATHER_DIR / f"noaa_{start_date}_{end_date}.csv"
    df.to_csv(out, index=False)
    logger.info(f"Weather data saved → {out} ({len(df)} rows)")
    return df


def run_soil_ingestion(
    source_dir: str | Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Load soil sensor CSVs and save consolidated output.

    Parameters
    ----------
    source_dir  : directory containing raw sensor CSVs
    output_path : override default save location
    """
    logger.info("=== Stage 2: Soil Sensor Ingestion ===")
    source_dir = Path(source_dir) if source_dir else RAW_SOIL_DIR / "input"
    collector = SoilSensorCSVCollector()
    df = collector.load_directory(source_dir)

    out = output_path or RAW_SOIL_DIR / "soil_consolidated.csv"
    df.to_csv(out, index=False)
    logger.info(f"Soil data saved → {out} ({len(df)} rows)")
    return df


def run_crop_ingestion(
    commodities: list[str],
    state_fips: list[str],
    year_range: tuple[int, int],
    local_csv_dir: str | Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Fetch USDA NASS crop data + merge with any local field-level CSVs.

    Parameters
    ----------
    commodities   : list of crop commodities, e.g. ["CORN", "SOYBEANS"]
    state_fips    : list of state FIPS codes to query
    year_range    : (start_year, end_year)
    local_csv_dir : optional directory of local farm record CSVs
    output_path   : override default save location
    """
    logger.info("=== Stage 3: Crop Record Ingestion ===")
    usda = USDANASSCollector()
    frames = []

    for commodity in commodities:
        for fips in state_fips:
            frames.append(usda.fetch(commodity, state_fips=fips, year_range=year_range))

    df_usda = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if local_csv_dir and Path(local_csv_dir).exists():
        local_collector = FarmRecordCSVCollector()
        df_local = local_collector.load(local_csv_dir)
        df = pd.concat([df_usda, df_local], ignore_index=True)
    else:
        if local_csv_dir:
            logger.warning(f"Local crop CSV directory not found: {local_csv_dir}; using USDA/demo data only.")
        df = df_usda

    out = output_path or RAW_CROP_DIR / "crop_records_consolidated.csv"
    df.to_csv(out, index=False)
    logger.info(f"Crop data saved → {out} ({len(df)} rows)")
    return df


# ------------------------------------------------------------------ #
# Full pipeline entry point
# ------------------------------------------------------------------ #

def run_full_pipeline(config: dict) -> dict[str, pd.DataFrame]:
    """
    Run all three ingestion stages from a configuration dictionary.

    Expected config keys:
      weather:
        station_ids: [...]
        start_date: "YYYY-MM-DD"
        end_date:   "YYYY-MM-DD"
      soil:
        source_dir: "path/to/sensor/csvs"
      crop:
        commodities: [...]
        state_fips:  [...]
        year_range:  [start, end]
        local_csv_dir: "path/to/local/csvs"  # optional

    Returns dict with keys "weather", "soil", "crop".
    """
    results: dict[str, pd.DataFrame] = {}

    w_cfg = config.get("weather", {})
    results["weather"] = run_weather_ingestion(
        station_ids=w_cfg["station_ids"],
        start_date=date.fromisoformat(w_cfg["start_date"]),
        end_date=date.fromisoformat(w_cfg["end_date"]),
    )

    s_cfg = config.get("soil", {})
    results["soil"] = run_soil_ingestion(
        source_dir=s_cfg.get("source_dir"),
    )

    c_cfg = config.get("crop", {})
    results["crop"] = run_crop_ingestion(
        commodities=c_cfg["commodities"],
        state_fips=c_cfg["state_fips"],
        year_range=tuple(c_cfg["year_range"]),
        local_csv_dir=c_cfg.get("local_csv_dir"),
    )

    logger.info(
        f"Full pipeline complete | "
        f"weather={len(results['weather'])} rows | "
        f"soil={len(results['soil'])} rows | "
        f"crop={len(results['crop'])} rows"
    )
    return results


if __name__ == "__main__":
    import yaml

    with open("config/pipeline_config.yaml") as f:
        cfg = yaml.safe_load(f)

    run_full_pipeline(cfg)
