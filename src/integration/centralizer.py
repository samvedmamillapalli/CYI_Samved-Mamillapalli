"""
src/integration/centralizer.py

Loads cleaned DataFrames from each source and bulk-inserts them
into the centralized database, de-duplicating on natural keys.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from config import logger, settings
from src.integration.database import (
    engine, get_session,
    WeatherRecord, SoilReading, CropRecord,
)

# Detect dialect for upsert support
IS_POSTGRES = settings.DATABASE_URL.startswith("postgresql")
_insert = pg_insert if IS_POSTGRES else sqlite_insert

CHUNK_SIZE = 5_000   # rows per bulk insert batch


def _bulk_insert(table_cls, records: list[dict]) -> int:
    """
    Bulk insert records with upsert-style ignore on conflict.
    Returns number of rows inserted.
    """
    if not records:
        return 0

    inserted = 0
    with engine.connect() as conn:
        for i in range(0, len(records), CHUNK_SIZE):
            batch = records[i : i + CHUNK_SIZE]
            stmt = _insert(table_cls).values(batch)

            if IS_POSTGRES:
                stmt = stmt.on_conflict_do_nothing()
            else:
                stmt = stmt.prefix_with("OR IGNORE")

            result = conn.execute(stmt)
            conn.commit()
            inserted += result.rowcount

    return inserted


# ------------------------------------------------------------------ #
# Per-source loaders
# ------------------------------------------------------------------ #

def load_weather(df: pd.DataFrame) -> int:
    """Insert weather records into the centralized database."""
    logger.info(f"Loading {len(df)} weather records into DB")
    records = df.to_dict(orient="records")
    n = _bulk_insert(WeatherRecord, records)
    logger.info(f"  → {n} new weather rows inserted")
    return n


def load_soil(df: pd.DataFrame) -> int:
    """Insert soil readings into the centralized database."""
    logger.info(f"Loading {len(df)} soil readings into DB")
    records = df.to_dict(orient="records")
    n = _bulk_insert(SoilReading, records)
    logger.info(f"  → {n} new soil rows inserted")
    return n


def load_crop_records(df: pd.DataFrame) -> int:
    """Insert crop performance records into the centralized database."""
    logger.info(f"Loading {len(df)} crop records into DB")
    records = df.to_dict(orient="records")
    n = _bulk_insert(CropRecord, records)
    logger.info(f"  → {n} new crop rows inserted")
    return n


# ------------------------------------------------------------------ #
# Full centralization run
# ------------------------------------------------------------------ #

def centralize_all(
    weather_df: pd.DataFrame,
    soil_df: pd.DataFrame,
    crop_df: pd.DataFrame,
) -> dict[str, int]:
    """
    Load all three DataFrames into the database.

    Returns dict of source → rows inserted.
    """
    return {
        "weather": load_weather(weather_df),
        "soil":    load_soil(soil_df),
        "crop":    load_crop_records(crop_df),
    }
