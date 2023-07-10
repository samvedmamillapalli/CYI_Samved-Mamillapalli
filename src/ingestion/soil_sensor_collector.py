"""
src/ingestion/soil_sensor_collector.py

Ingests soil sensor readings from multiple source formats:
  - CSV dumps from field sensors
  - REST APIs exposed by IoT sensor networks (e.g. Davis, Campbell Scientific)
  - Manual spreadsheet uploads (standardized template)

Output schema (per reading):
  sensor_id | field_id | timestamp | depth_cm
  moisture_pct | temperature_c | ph | nitrogen_ppm
  phosphorus_ppm | potassium_ppm | organic_matter_pct
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from config import logger


# ------------------------------------------------------------------ #
# Expected column mappings for the standardized upload template
# Keys = possible incoming names, Values = project schema names
# ------------------------------------------------------------------ #
COLUMN_ALIASES: dict[str, str] = {
    "sensor": "sensor_id",
    "field": "field_id",
    "datetime": "timestamp",
    "date": "timestamp",
    "time": "timestamp",
    "depth": "depth_cm",
    "moisture": "moisture_pct",
    "soil_moisture": "moisture_pct",
    "vwc": "moisture_pct",          # volumetric water content
    "soil_temp": "temperature_c",
    "temp_c": "temperature_c",
    "ph_value": "ph",
    "soil_ph": "ph",
    "n_ppm": "nitrogen_ppm",
    "nitrate": "nitrogen_ppm",
    "p_ppm": "phosphorus_ppm",
    "phosphate": "phosphorus_ppm",
    "k_ppm": "potassium_ppm",
    "potash": "potassium_ppm",
    "om_pct": "organic_matter_pct",
    "organic_matter": "organic_matter_pct",
}

REQUIRED_COLUMNS = [
    "sensor_id",
    "field_id",
    "timestamp",
    "depth_cm",
    "moisture_pct",
    "temperature_c",
    "ph",
]


# ------------------------------------------------------------------ #
# CSV / Spreadsheet ingestion
# ------------------------------------------------------------------ #

class SoilSensorCSVCollector:
    """
    Reads soil sensor CSVs that follow the project's standardized template
    or any format with recognizable column names (resolved via COLUMN_ALIASES).

    Usage:
        collector = SoilSensorCSVCollector()
        df = collector.load("data/raw/soil/field_12_sensors.csv")
    """

    def load(self, filepath: str | Path) -> pd.DataFrame:
        path = Path(filepath)
        logger.info(f"Loading soil sensor CSV: {path.name}")
        df = pd.read_csv(path)
        df = self._normalize_columns(df)
        df = self._cast_types(df)
        self._validate(df, path.name)
        logger.info(f"  → {len(df)} rows loaded from {path.name}")
        return df

    def load_directory(self, directory: str | Path) -> pd.DataFrame:
        """Concatenate all CSVs in a directory into a single DataFrame."""
        directory = Path(directory)
        dfs = [self.load(f) for f in sorted(directory.glob("*.csv"))]
        if not dfs:
            logger.warning(f"No CSV files found in {directory}")
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    # ---- internal helpers ----------------------------------------- #

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})
        return df

    @staticmethod
    def _cast_types(df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        numeric_cols = [
            "depth_cm", "moisture_pct", "temperature_c", "ph",
            "nitrogen_ppm", "phosphorus_ppm", "potassium_ppm", "organic_matter_pct",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    @staticmethod
    def _validate(df: pd.DataFrame, source: str) -> None:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            logger.warning(
                f"[{source}] Missing required columns: {missing}. "
                "These will be filled with NaN."
            )
        null_rates = df[REQUIRED_COLUMNS].isnull().mean()
        high_null = null_rates[null_rates > 0.20]
        if not high_null.empty:
            logger.warning(
                f"[{source}] High null rate in columns: {high_null.to_dict()}"
            )


# ------------------------------------------------------------------ #
# IoT REST API ingestion (placeholder — fill in per device spec)
# ------------------------------------------------------------------ #

class SoilSensorAPICollector:
    """
    Fetches soil readings from an IoT sensor REST API.

    TODO: Fill in the actual endpoint, authentication, and response
          structure for your specific sensor network.

    Usage:
        collector = SoilSensorAPICollector(base_url="http://sensor-gateway/api")
        df = collector.fetch(field_ids=["F01", "F02"], since="2023-01-01")
    """

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def fetch(
        self,
        field_ids: list[str],
        since: str,
        until: str | None = None,
    ) -> pd.DataFrame:
        """
        Pull sensor readings for given field IDs in [since, until].

        Returns a DataFrame matching the project soil schema.
        """
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        all_rows: list[dict[str, Any]] = []

        with httpx.Client(timeout=30) as client:
            for field_id in field_ids:
                params: dict[str, Any] = {"field_id": field_id, "since": since}
                if until:
                    params["until"] = until
                resp = client.get(f"{self.base_url}/readings", params=params, headers=headers)
                resp.raise_for_status()
                payload = resp.json()
                rows = payload.get("results", payload if isinstance(payload, list) else [])
                all_rows.extend(rows)

        if not all_rows:
            return pd.DataFrame(columns=REQUIRED_COLUMNS)

        return self._parse_response(all_rows)

    def _parse_response(self, raw: list[dict[str, Any]]) -> pd.DataFrame:
        """Map raw API response fields to project schema."""
        df = pd.DataFrame(raw)
        if df.empty:
            return df

        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        for col in [
            "depth_cm",
            "moisture_pct",
            "temperature_c",
            "ph",
            "nitrogen_ppm",
            "phosphorus_ppm",
            "potassium_ppm",
            "organic_matter_pct",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        for required in REQUIRED_COLUMNS:
            if required not in df.columns:
                df[required] = pd.NA

        ordered_cols = list(dict.fromkeys(REQUIRED_COLUMNS + [c for c in df.columns if c not in REQUIRED_COLUMNS]))
        return df[ordered_cols]
