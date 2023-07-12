"""
src/ingestion/crop_record_collector.py

Ingests historical crop performance records from:
  1. USDA NASS QuickStats API (national/state level yield data)
  2. Local farm record CSVs (field-level granularity)

Output schema (per record):
  record_id | field_id | crop_type | growing_season | planting_date
  harvest_date | yield_kg_per_ha | irrigation_method | fertilizer_type
  fertilizer_kg_per_ha | pesticide_type | pesticide_kg_per_ha
  soil_type | county_fips | state_code
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from config import logger, settings


# ------------------------------------------------------------------ #
# USDA NASS QuickStats API
# ------------------------------------------------------------------ #

class USDANASSCollector:
    """
    Fetches crop yield statistics from the USDA NASS QuickStats API.

    Coverage: state and county-level aggregates by crop type and year.
    Granularity: annual; not field-level.

    Usage:
        collector = USDANASSCollector()
        df = collector.fetch(
            commodity="CORN",
            state_fips="27",          # Minnesota
            year_range=(2010, 2023),
        )
    """

    BASE_URL = settings.USDA_BASE_URL

    def __init__(self) -> None:
        if not settings.USDA_API_KEY and not settings.DEMO_MODE:
            raise EnvironmentError(
                "USDA_API_KEY is not set. Add it to your .env file."
            )

    def fetch(
        self,
        commodity: str,
        state_fips: str | None = None,
        county_fips: str | None = None,
        year_range: tuple[int, int] = (2000, 2023),
        statistic_cat: str = "YIELD",
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        commodity     : e.g. "CORN", "SOYBEANS", "WHEAT"
        state_fips    : 2-digit FIPS code string, e.g. "27" for Minnesota
        county_fips   : 3-digit county FIPS, e.g. "053"
        year_range    : inclusive (start_year, end_year)
        statistic_cat : "YIELD" | "PRODUCTION" | "AREA PLANTED"
        """
        params: dict[str, Any] = {
            "key": settings.USDA_API_KEY,
            "commodity_desc": commodity.upper(),
            "statisticcat_desc": statistic_cat,
            "year__GE": year_range[0],
            "year__LE": year_range[1],
            "format": "JSON",
        }
        if state_fips:
            params["state_fips_code"] = state_fips
        if county_fips:
            params["county_code"] = county_fips

        logger.info(
            f"Fetching USDA NASS | commodity={commodity} | "
            f"years={year_range[0]}–{year_range[1]}"
        )

        if not settings.USDA_API_KEY:
            logger.warning("USDA_API_KEY not set; using synthetic crop demo data.")
            return self._generate_demo_crop(commodity, state_fips, year_range)

        try:
            with httpx.Client(timeout=60) as client:
                resp = client.get(f"{self.BASE_URL}/api_GET/", params=params)
                resp.raise_for_status()
                data = resp.json().get("data", [])
        except Exception as exc:
            if settings.DEMO_MODE:
                logger.warning(f"USDA fetch failed ({exc}); using synthetic crop demo data.")
                return self._generate_demo_crop(commodity, state_fips, year_range)
            raise

        df = pd.DataFrame(data)
        logger.info(f"  → {len(df)} USDA records retrieved")
        return self._normalize(df)

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        keep = {
            "commodity_desc": "crop_type",
            "year": "growing_season",
            "state_fips_code": "state_code",
            "county_code": "county_fips",
            "Value": "yield_raw",
            "unit_desc": "yield_unit",
        }
        df = df.rename(columns={k: v for k, v in keep.items() if k in df.columns})
        df = df[[v for v in keep.values() if v in df.columns]]
        df["growing_season"] = pd.to_numeric(df.get("growing_season"), errors="coerce")
        df["crop_type"] = df["crop_type"].astype(str).str.upper()

        value = (
            df["yield_raw"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("(D)", "", regex=False)
            .str.strip()
        )
        value_num = pd.to_numeric(value, errors="coerce")
        unit = df["yield_unit"].astype(str).str.upper()

        # Common USDA units converted to kg/ha.
        corn_factor = 62.77
        soy_wheat_factor = 67.25
        bu_factor = np.where(df["crop_type"].str.contains("CORN"), corn_factor, soy_wheat_factor)

        kg_per_ha = np.where(
            unit.str.contains("BU / ACRE|BUSHELS? / ACRE", regex=True),
            value_num * bu_factor,
            np.where(
                unit.str.contains("TONS / ACRE", regex=True),
                value_num * 2241.7,
                np.where(
                    unit.str.contains("KG / HA|KILOGRAM", regex=True),
                    value_num,
                    np.nan,
                ),
            ),
        )

        df["yield_kg_per_ha"] = kg_per_ha
        df["field_id"] = (
            "state_"
            + df["state_code"].fillna("00").astype(str).str.zfill(2)
            + "_county_"
            + df["county_fips"].fillna("000").astype(str).str.zfill(3)
        )
        df["data_source"] = "USDA"
        df["irrigation_method"] = "unknown"
        df["fertilizer_kg_per_ha"] = np.nan
        df["soil_type"] = "unknown"
        df["planting_date"] = pd.NaT
        df["harvest_date"] = pd.NaT
        df = df.dropna(subset=["growing_season", "yield_kg_per_ha"]).reset_index(drop=True)
        return df

    @staticmethod
    def _generate_demo_crop(
        commodity: str,
        state_fips: str | None,
        year_range: tuple[int, int],
    ) -> pd.DataFrame:
        rng = np.random.default_rng(settings.DEMO_RANDOM_SEED)
        start, end = year_range
        rows = []
        crop = commodity.upper()
        state = state_fips or "27"

        base_by_crop = {
            "CORN": 9300.0,
            "SOYBEANS": 3400.0,
            "WHEAT": 4200.0,
        }
        base = base_by_crop.get(crop, 5000.0)

        for year in range(start, end + 1):
            for county in ("001", "013", "053"):
                trend = (year - start) * 45.0
                yield_kg_ha = max(1500.0, base + trend + rng.normal(0, 500))
                field_id = f"state_{state}_county_{county}"
                rows.append(
                    {
                        "field_id": field_id,
                        "crop_type": crop,
                        "growing_season": year,
                        "planting_date": pd.Timestamp(year=year, month=5, day=1),
                        "harvest_date": pd.Timestamp(year=year, month=10, day=1),
                        "yield_kg_per_ha": float(yield_kg_ha),
                        "irrigation_method": "rainfed" if rng.random() < 0.6 else "sprinkler",
                        "fertilizer_kg_per_ha": float(np.clip(rng.normal(130, 35), 40, 260)),
                        "soil_type": "loam",
                        "county_fips": county,
                        "state_code": state,
                        "data_source": "SYNTHETIC",
                    }
                )
        return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
# Local Farm Record CSV Ingestion
# ------------------------------------------------------------------ #

class FarmRecordCSVCollector:
    """
    Reads field-level crop performance records from CSV files
    generated by farmers or extension agents.

    Expected columns (flexible — mapped via COLUMN_ALIASES):
      field_id, crop_type, planting_date, harvest_date,
      yield_kg_per_ha, irrigation_method, fertilizer_type,
      fertilizer_kg_per_ha, pesticide_type, pesticide_kg_per_ha,
      soil_type, county_fips, state_code

    Usage:
        collector = FarmRecordCSVCollector()
        df = collector.load("data/raw/crop_performance/")
    """

    COLUMN_ALIASES: dict[str, str] = {
        "field": "field_id",
        "crop": "crop_type",
        "season": "growing_season",
        "plant_date": "planting_date",
        "harvest": "harvest_date",
        "yield": "yield_kg_per_ha",
        "yield_t_ha": "yield_kg_per_ha",   # needs ×1000 conversion
        "irrigation": "irrigation_method",
        "fertilizer": "fertilizer_type",
        "fert_rate": "fertilizer_kg_per_ha",
        "pesticide": "pesticide_type",
        "pest_rate": "pesticide_kg_per_ha",
        "soil": "soil_type",
        "county": "county_fips",
        "state": "state_code",
    }

    def load(self, source: str | Path) -> pd.DataFrame:
        source = Path(source)
        if source.is_dir():
            dfs = [self._read_csv(f) for f in sorted(source.glob("*.csv"))]
            return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        return self._read_csv(source)

    def _read_csv(self, path: Path) -> pd.DataFrame:
        logger.info(f"Loading crop record CSV: {path.name}")
        df = pd.read_csv(path)
        had_ton_col = "yield_t_ha" in df.columns.str.strip().str.lower().str.replace(" ", "_")
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        df = df.rename(
            columns={k: v for k, v in self.COLUMN_ALIASES.items() if k in df.columns}
        )
        df = self._cast_types(df)
        if had_ton_col and "yield_kg_per_ha" in df.columns:
            df["yield_kg_per_ha"] = df["yield_kg_per_ha"] * 1000.0
        if "growing_season" not in df.columns and "harvest_date" in df.columns:
            df["growing_season"] = pd.to_datetime(df["harvest_date"], errors="coerce").dt.year
        if "data_source" not in df.columns:
            df["data_source"] = "local"
        logger.info(f"  → {len(df)} records from {path.name}")
        return df

    @staticmethod
    def _cast_types(df: pd.DataFrame) -> pd.DataFrame:
        for col in ("planting_date", "harvest_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        for col in ("yield_kg_per_ha", "fertilizer_kg_per_ha", "pesticide_kg_per_ha"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df
