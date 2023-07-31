"""
src/integration/database.py

SQLAlchemy ORM models and database engine setup.
Defines the centralized schema for all integrated data sources.
"""

from __future__ import annotations

from datetime import datetime, date
import json

from sqlalchemy import (
    create_engine, Column, String, Float, Integer,
    DateTime, Date, ForeignKey, Index, Text, UniqueConstraint, JSON,
)
from sqlalchemy.orm import DeclarativeBase, relationship, Session

from config import settings, logger

try:
    from pgvector.sqlalchemy import Vector
except Exception:
    Vector = None


# ------------------------------------------------------------------ #
# Engine
# ------------------------------------------------------------------ #

IS_POSTGRES = settings.DATABASE_URL.startswith("postgresql")
HAS_PGVECTOR = IS_POSTGRES and Vector is not None

if settings.DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        settings.DATABASE_URL,
        echo=settings.ENVIRONMENT == "development",
    )
else:
    engine = create_engine(
        settings.DATABASE_URL,
        pool_size=20,
        max_overflow=80,
        pool_pre_ping=True,
        echo=settings.ENVIRONMENT == "development",
    )


class Base(DeclarativeBase):
    pass


if HAS_PGVECTOR:
    EMBEDDING_COLUMN_TYPE = Vector(settings.EMBEDDING_DIM)
else:
    EMBEDDING_COLUMN_TYPE = Text


# ------------------------------------------------------------------ #
# ORM Models
# ------------------------------------------------------------------ #

class WeatherRecord(Base):
    __tablename__ = "weather_records"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    station_id     = Column(String(64), nullable=False, index=True)
    timestamp      = Column(DateTime, nullable=False)
    latitude       = Column(Float)
    longitude      = Column(Float)
    temperature_c  = Column(Float)
    humidity_pct   = Column(Float)
    precipitation_mm = Column(Float)
    wind_speed_ms  = Column(Float)
    solar_radiation_wm2 = Column(Float)
    source         = Column(String(32))   # "NOAA" | "OpenWeatherMap"
    created_at     = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("station_id", "timestamp", name="uq_weather_station_timestamp"),
        Index("ix_weather_station_time", "station_id", "timestamp"),
    )


class SoilReading(Base):
    __tablename__ = "soil_readings"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    sensor_id        = Column(String(64), nullable=False, index=True)
    field_id         = Column(String(64), nullable=False, index=True)
    timestamp        = Column(DateTime, nullable=False)
    depth_cm         = Column(Float)
    moisture_pct     = Column(Float)
    temperature_c    = Column(Float)
    ph               = Column(Float)
    nitrogen_ppm     = Column(Float)
    phosphorus_ppm   = Column(Float)
    potassium_ppm    = Column(Float)
    organic_matter_pct = Column(Float)
    created_at       = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("sensor_id", "field_id", "timestamp", name="uq_soil_sensor_field_timestamp"),
        Index("ix_soil_field_time", "field_id", "timestamp"),
    )


class CropRecord(Base):
    __tablename__ = "crop_records"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    field_id            = Column(String(64), nullable=False, index=True)
    crop_type           = Column(String(64), nullable=False)
    growing_season      = Column(Integer, nullable=False)
    planting_date       = Column(Date)
    harvest_date        = Column(Date)
    yield_kg_per_ha     = Column(Float)
    irrigation_method   = Column(String(64))
    fertilizer_type     = Column(String(64))
    fertilizer_kg_per_ha = Column(Float)
    pesticide_type      = Column(String(64))
    pesticide_kg_per_ha = Column(Float)
    soil_type           = Column(String(64))
    county_fips         = Column(String(8))
    state_code          = Column(String(4))
    data_source         = Column(String(32))  # "USDA" | "local"
    created_at          = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("field_id", "crop_type", "growing_season", name="uq_crop_field_crop_season"),
        Index("ix_crop_field_season", "field_id", "growing_season"),
    )


class ResearchReport(Base):
    __tablename__ = "research_reports"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    doc_id     = Column(String(256), unique=True, nullable=False)
    title      = Column(Text)
    authors    = Column(Text)
    year       = Column(Integer)
    doi        = Column(String(256))
    source_path = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

    chunks = relationship("ReportChunkRecord", back_populates="report")


class ReportChunkRecord(Base):
    __tablename__ = "report_chunks"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    doc_id    = Column(String(256), ForeignKey("research_reports.doc_id"), nullable=False)
    chunk_id  = Column(Integer, nullable=False)
    text      = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    report = relationship("ResearchReport", back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("doc_id", "chunk_id", name="uq_report_chunk_doc_chunk"),
        Index("ix_report_chunks_doc_chunk", "doc_id", "chunk_id"),
    )


class ReportEmbedding(Base):
    __tablename__ = "report_embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(256), ForeignKey("research_reports.doc_id"), nullable=False)
    chunk_id = Column(Integer, nullable=False)
    embedding_model = Column(String(128), nullable=False, default=settings.EMBEDDING_MODEL_NAME)
    embedding_dim = Column(Integer, nullable=False, default=settings.EMBEDDING_DIM)
    embedding = Column(EMBEDDING_COLUMN_TYPE, nullable=False)
    source_backend = Column(String(32), nullable=False, default="faiss")
    chunk_metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint(
            "doc_id", "chunk_id", "embedding_model", name="uq_report_embedding_doc_chunk_model"
        ),
        Index("ix_report_embedding_doc_chunk", "doc_id", "chunk_id"),
        Index("ix_report_embedding_model", "embedding_model"),
    )


class DataAssetManifest(Base):
    __tablename__ = "data_asset_manifest"

    id = Column(Integer, primary_key=True, autoincrement=True)
    asset_name = Column(String(256), nullable=False, unique=True)
    asset_path = Column(Text, nullable=False)
    schema_name = Column(String(128), nullable=False)
    is_synthetic = Column(Integer, nullable=False, default=1)
    row_count = Column(Integer, nullable=True)
    notes = Column(Text, nullable=True)
    extra_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


# ------------------------------------------------------------------ #
# Database initialization
# ------------------------------------------------------------------ #

def init_db() -> None:
    """Create all tables if they don't exist."""
    if IS_POSTGRES:
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")

    Base.metadata.create_all(engine)

    if HAS_PGVECTOR:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_report_embeddings_vector_cosine "
                "ON report_embeddings USING ivfflat (embedding vector_cosine_ops) "
                f"WITH (lists = {settings.PGVECTOR_IVFFLAT_LISTS})"
            )
    elif IS_POSTGRES:
        logger.warning(
            "PostgreSQL detected but pgvector Python package is unavailable; "
            "embedding vectors will be stored as JSON text."
        )

    logger.info("Database initialized — all tables created.")


def get_session() -> Session:
    """Return a new SQLAlchemy Session."""
    return Session(engine)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true", help="Initialize the database schema")
    args = parser.parse_args()
    if args.init:
        init_db()
