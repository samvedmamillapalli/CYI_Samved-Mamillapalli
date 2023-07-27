"""
src/api/routes/data.py

Endpoints for querying integrated data from the centralized database.

GET  /data/weather  — paginated weather records
GET  /data/soil     — paginated soil readings
GET  /data/crops    — paginated crop performance records
GET  /data/summary  — high-level dataset statistics
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel

from config import logger
from src.integration.database import get_session, WeatherRecord, SoilReading, CropRecord

router = APIRouter()


def _serialize_row(row: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.__dict__.items():
        if key.startswith("_"):
            continue
        if isinstance(value, datetime):
            out[key] = value.isoformat() + "Z"
        else:
            out[key] = value
    return out


# ---- Response schemas --------------------------------------------- #

class DataSummary(BaseModel):
    weather_records: int
    soil_readings:   int
    crop_records:    int
    last_updated:    str


# ---- Endpoints ---------------------------------------------------- #

@router.get("/summary", response_model=DataSummary)
def get_data_summary():
    """Return counts for each data source in the centralized database."""
    with get_session() as session:
        weather_count = session.query(WeatherRecord).count()
        soil_count    = session.query(SoilReading).count()
        crop_count    = session.query(CropRecord).count()

    return DataSummary(
        weather_records=weather_count,
        soil_readings=soil_count,
        crop_records=crop_count,
        last_updated=datetime.utcnow().isoformat() + "Z",
    )


@router.get("/weather")
def get_weather(
    station_id: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=10_000),
    offset: int = Query(default=0, ge=0),
):
    """
    Return paginated weather records.
    Optionally filter by station_id.
    """
    with get_session() as session:
        q = session.query(WeatherRecord)
        if station_id:
            q = q.filter(WeatherRecord.station_id == station_id)
        if start_date:
            q = q.filter(WeatherRecord.timestamp >= datetime.fromisoformat(start_date))
        if end_date:
            q = q.filter(WeatherRecord.timestamp <= datetime.fromisoformat(end_date))
        total = q.count()
        records = q.order_by(WeatherRecord.timestamp.desc()).offset(offset).limit(limit).all()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": [_serialize_row(r) for r in records],
    }


@router.get("/soil")
def get_soil(
    field_id: str | None = Query(default=None),
    sensor_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=10_000),
    offset: int = Query(default=0, ge=0),
):
    """Return paginated soil readings, optionally filtered by field_id."""
    with get_session() as session:
        q = session.query(SoilReading)
        if field_id:
            q = q.filter(SoilReading.field_id == field_id)
        if sensor_id:
            q = q.filter(SoilReading.sensor_id == sensor_id)
        total = q.count()
        records = q.order_by(SoilReading.timestamp.desc()).offset(offset).limit(limit).all()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": [_serialize_row(r) for r in records],
    }


@router.get("/crops")
def get_crops(
    crop_type: str | None = Query(default=None),
    season: int | None = Query(default=None),
    state_code: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=10_000),
    offset: int = Query(default=0, ge=0),
):
    """
    Return paginated crop records.
    Supports filtering by crop type, state, and growing season range.
    """
    with get_session() as session:
        q = session.query(CropRecord)
        if crop_type:
            q = q.filter(CropRecord.crop_type == crop_type.upper())
        if state_code:
            q = q.filter(CropRecord.state_code == state_code)
        if season:
            q = q.filter(CropRecord.growing_season == season)
        total = q.count()
        records = q.order_by(CropRecord.growing_season.desc()).offset(offset).limit(limit).all()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": [_serialize_row(r) for r in records],
    }
