"""
src/utils/validators.py

Shared input validation helpers used across the ingestion, API, and
preprocessing layers to enforce data quality at system boundaries.
"""

from __future__ import annotations

from datetime import date


def validate_date_range(start: date, end: date) -> None:
    """Raise ValueError if start is after end or end is in the future."""
    if start > end:
        raise ValueError(f"start_date ({start}) must be before end_date ({end})")
    if end > date.today():
        raise ValueError(f"end_date ({end}) cannot be in the future")


def validate_lat_lon(lat: float, lon: float) -> None:
    """Raise ValueError for out-of-range lat/lon."""
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude {lat} out of range [-90, 90]")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude {lon} out of range [-180, 180]")


def validate_positive(value: float, name: str) -> None:
    """Raise ValueError if value is negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def validate_percentage(value: float, name: str) -> None:
    """Raise ValueError if value is not in [0, 100]."""
    if not (0.0 <= value <= 100.0):
        raise ValueError(f"{name} must be in [0, 100], got {value}")
