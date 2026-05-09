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
        if not settings.NOAA_API_KEY:
            raise EnvironmentError(
                "NOAA_API_KEY is not set. Add it to your .env file."
            )
        self._headers = {"token": settings.NOAA_API_KEY}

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

        while True:
            params["offset"] = offset
            response = self._get(f"{self.BASE_URL}/data", params=params)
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
            return df
        df["date"] = pd.to_datetime(df["date"])
        # TODO: pivot datatype rows → columns (TMAX, TMIN, PRCP → columns)
        # TODO: rename columns to match project schema
        # TODO: convert NOAA tenths-of-degrees to Celsius where needed
        return df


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
        if not settings.OPENWEATHER_API_KEY:
            raise EnvironmentError(
                "OPENWEATHER_API_KEY is not set. Add it to your .env file."
            )

    def fetch_current(self, lat: float, lon: float) -> dict[str, Any]:
        """Return current weather at a lat/lon coordinate."""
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
