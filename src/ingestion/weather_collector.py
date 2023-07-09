"""
src/ingestion/weather_collector.py

Collects weather data from two sources:
  1. NOAA Climate Data Online API (historical records)
  2. OpenWeatherMap API (real-time / forecast)

Output schema (per row):
  station_id | timestamp | temperature_c | humidity_pct | precipitation_mm
  wind_speed_ms | solar_radiation_wm2 | latitude | longitude
"""

from __future__ import annotations

import time
from datetime import date, datetime
from typing import Any

import httpx
import numpy as np
import pandas as pd

from config import logger, settings


# ------------------------------------------------------------------ #
# NOAA CDO Collector
# ------------------------------------------------------------------ #

class NOAAWeatherCollector:
    """
    Pulls historical daily weather summaries from NOAA CDO.

    Usage:
        collector = NOAAWeatherCollector()
        df = collector.fetch(
            station_ids=["GHCND:USW00094728"],
            start_date=date(2020, 1, 1),
            end_date=date(2023, 8, 31),
        )
    """

    BASE_URL = settings.NOAA_BASE_URL
    # CDO returns max 1,000 records per request; we paginate automatically
    PAGE_LIMIT = 1000

    def __init__(self) -> None:
        self._headers = {"token": settings.NOAA_API_KEY} if settings.NOAA_API_KEY else {}

    def fetch(
        self,
        station_ids: list[str],
        start_date: date,
        end_date: date,
        datatypes: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fetch and return daily weather summaries as a DataFrame.

        Parameters
        ----------
        station_ids : list of NOAA GHCND station identifiers
        start_date  : first day of the requested window
        end_date    : last day of the requested window
        datatypes   : NOAA datatype codes, e.g. ["TMAX", "TMIN", "PRCP"]
                      Defaults to a standard agricultural set.
        """
        if datatypes is None:
            datatypes = ["TMAX", "TMIN", "PRCP", "AWND", "RHMX"]

        all_records: list[dict[str, Any]] = []
        offset = 1

        params: dict[str, Any] = {
            "datasetid": "GHCND",
            "stationid": station_ids,
            "startdate": start_date.isoformat(),
            "enddate": end_date.isoformat(),
            "datatypeid": datatypes,
            "limit": self.PAGE_LIMIT,
            "units": "metric",
        }

        logger.info(
            f"Fetching NOAA data | stations={len(station_ids)} | "
            f"{start_date} → {end_date}"
        )

        if not settings.NOAA_API_KEY:
            if settings.DEMO_MODE:
                logger.warning("NOAA_API_KEY not set; using synthetic weather demo data.")
                return self._generate_demo_weather(station_ids, start_date, end_date)
            raise EnvironmentError("NOAA_API_KEY is not set. Add it to your .env file.")

        while True:
            params["offset"] = offset
            try:
                response = self._get(f"{self.BASE_URL}/data", params=params)
            except Exception as exc:
                if settings.DEMO_MODE:
                    logger.warning(f"NOAA fetch failed ({exc}); falling back to synthetic weather demo data.")
                    return self._generate_demo_weather(station_ids, start_date, end_date)
                raise
            results = response.get("results", [])
            all_records.extend(results)

            meta = response.get("metadata", {}).get("resultset", {})
            total = int(meta.get("count", 0))
            logger.debug(f"  fetched {len(all_records)}/{total} records")

            if len(all_records) >= total:
                break
            offset += self.PAGE_LIMIT
            time.sleep(0.25)   # respect NOAA rate limit

        df = pd.DataFrame(all_records)
        return self._normalize(df)

    def _get(self, url: str, params: dict) -> dict:
        with httpx.Client(timeout=30) as client:
            resp = client.get(url, headers=self._headers, params=params)
            resp.raise_for_status()
            return resp.json()

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        """Pivot wide and rename NOAA columns to project schema."""
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "station_id",
                    "field_id",
                    "timestamp",
                    "latitude",
                    "longitude",
                    "temperature_c",
                    "temperature_c_max",
                    "temperature_c_min",
                    "humidity_pct",
                    "precipitation_mm",
                    "wind_speed_ms",
                    "solar_radiation_wm2",
                    "source",
                ]
            )

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

        pivot = (
            df.pivot_table(
                index=["station", "date"],
                columns="datatype",
                values="value",
                aggfunc="first",
            )
            .reset_index()
            .rename(columns={"station": "station_id", "date": "timestamp"})
        )

        def _num_col(col: str, divisor: float = 1.0) -> pd.Series:
            if col not in pivot.columns:
                return pd.Series(np.nan, index=pivot.index)
            return pd.to_numeric(pivot[col], errors="coerce") / divisor

        # NOAA GHCND units are tenths for TMAX/TMIN/PRCP/AWND.
        tmax_c = _num_col("TMAX", 10.0)
        tmin_c = _num_col("TMIN", 10.0)
        prcp_mm = _num_col("PRCP", 10.0)
        wind_ms = _num_col("AWND", 10.0)
        humidity = _num_col("RHMX", 1.0)

        out = pd.DataFrame(
            {
                "station_id": pivot["station_id"],
                "field_id": pivot["station_id"],
                "timestamp": pivot["timestamp"],
                "latitude": np.nan,
                "longitude": np.nan,
                "temperature_c": (tmax_c + tmin_c) / 2.0,
                "temperature_c_max": tmax_c,
                "temperature_c_min": tmin_c,
                "humidity_pct": humidity,
                "precipitation_mm": prcp_mm,
                "wind_speed_ms": wind_ms,
                "solar_radiation_wm2": np.nan,
                "source": "NOAA",
            }
        )
        return out.sort_values(["station_id", "timestamp"]).reset_index(drop=True)

    @staticmethod
    def _generate_demo_weather(
        station_ids: list[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(settings.DEMO_RANDOM_SEED)
        dates = pd.date_range(start=start_date, end=end_date, freq="D")
        records: list[dict[str, Any]] = []

        for station in station_ids:
            phase = rng.uniform(0, 2 * np.pi)
            baseline = rng.uniform(10.0, 16.0)
            for ts in dates:
                day = ts.dayofyear
                seasonal = 12.0 * np.sin((2 * np.pi * day / 365.25) + phase)
                temp_mean = baseline + seasonal + rng.normal(0, 2.0)
                tmax = temp_mean + rng.uniform(4.0, 8.0)
                tmin = temp_mean - rng.uniform(4.0, 7.0)
                precip = max(0.0, rng.gamma(1.2, 3.0) - 1.0)
                records.append(
                    {
                        "station_id": station,
                        "field_id": station,
                        "timestamp": ts.to_pydatetime(),
                        "latitude": np.nan,
                        "longitude": np.nan,
                        "temperature_c": float((tmax + tmin) / 2.0),
                        "temperature_c_max": float(tmax),
                        "temperature_c_min": float(tmin),
                        "humidity_pct": float(np.clip(62 + rng.normal(0, 12), 20, 100)),
                        "precipitation_mm": float(precip),
                        "wind_speed_ms": float(max(0.0, rng.normal(3.0, 1.0))),
                        "solar_radiation_wm2": float(np.clip(450 + seasonal * 18 + rng.normal(0, 60), 50, 1000)),
                        "source": "SYNTHETIC",
                    }
                )

        return pd.DataFrame.from_records(records)


# ------------------------------------------------------------------ #
# OpenWeatherMap Collector (real-time / short forecast)
# ------------------------------------------------------------------ #

class OpenWeatherCollector:
    """
    Fetches current conditions and 5-day forecasts from OpenWeatherMap.

    Usage:
        collector = OpenWeatherCollector()
        df = collector.fetch_forecast(lat=44.9778, lon=-93.2650)
    """

    BASE_URL = "https://api.openweathermap.org/data/2.5"

    def __init__(self) -> None:
        if not settings.OPENWEATHER_API_KEY and not settings.DEMO_MODE:
            raise EnvironmentError(
                "OPENWEATHER_API_KEY is not set. Add it to your .env file."
            )

    def fetch_current(self, lat: float, lon: float) -> dict[str, Any]:
        """Return current weather at a lat/lon coordinate."""
        if not settings.OPENWEATHER_API_KEY and settings.DEMO_MODE:
            return {
                "main": {"temp": 21.0, "humidity": 65},
                "wind": {"speed": 3.5},
                "weather": [{"description": "synthetic clear"}],
                "coord": {"lat": lat, "lon": lon},
            }

        params = {
            "lat": lat,
            "lon": lon,
            "appid": settings.OPENWEATHER_API_KEY,
            "units": "metric",
        }
        with httpx.Client(timeout=15) as client:
            resp = client.get(f"{self.BASE_URL}/weather", params=params)
            resp.raise_for_status()
            return resp.json()

    def fetch_forecast(self, lat: float, lon: float) -> pd.DataFrame:
        """Return 5-day / 3-hour forecast as a DataFrame."""
        if not settings.OPENWEATHER_API_KEY and settings.DEMO_MODE:
            now = pd.Timestamp.utcnow().floor("3H")
            steps = pd.date_range(now, periods=40, freq="3H")
            rng = np.random.default_rng(settings.DEMO_RANDOM_SEED)
            return pd.DataFrame(
                {
                    "timestamp": steps.to_pydatetime(),
                    "temperature_c": 20 + np.sin(np.linspace(0, 3 * np.pi, len(steps))) * 6,
                    "humidity_pct": np.clip(60 + rng.normal(0, 10, len(steps)), 25, 100),
                    "precipitation_mm": np.clip(rng.gamma(1.1, 1.0, len(steps)) - 0.4, 0, None),
                    "wind_speed_ms": np.clip(rng.normal(3.2, 0.8, len(steps)), 0, None),
                    "weather_desc": "synthetic forecast",
                    "latitude": lat,
                    "longitude": lon,
                }
            )

        params = {
            "lat": lat,
            "lon": lon,
            "appid": settings.OPENWEATHER_API_KEY,
            "units": "metric",
        }
        with httpx.Client(timeout=15) as client:
            resp = client.get(f"{self.BASE_URL}/forecast", params=params)
            resp.raise_for_status()
            data = resp.json()

        records = []
        for entry in data.get("list", []):
            records.append({
                "timestamp": datetime.fromtimestamp(entry["dt"]),
                "temperature_c": entry["main"]["temp"],
                "humidity_pct": entry["main"]["humidity"],
                "precipitation_mm": entry.get("rain", {}).get("3h", 0.0),
                "wind_speed_ms": entry["wind"]["speed"],
                "weather_desc": entry["weather"][0]["description"],
                "latitude": lat,
                "longitude": lon,
            })
        return pd.DataFrame(records)
