"""
config/settings.py

Central configuration loaded from environment variables via python-dotenv.
All other modules import from here — never read os.environ directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


class Settings:
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

    # ------------------------------------------------------------------ #
    # Database
    # ------------------------------------------------------------------ #
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "sqlite:///./agri_research.db"
    )

    # ------------------------------------------------------------------ #
    # Redis
    # ------------------------------------------------------------------ #
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    # ------------------------------------------------------------------ #
    # External APIs
    # ------------------------------------------------------------------ #
    NOAA_API_KEY: str = os.getenv("NOAA_API_KEY", "")
    NOAA_BASE_URL: str = os.getenv(
        "NOAA_BASE_URL", "https://www.ncdc.noaa.gov/cdo-web/api/v2"
    )

    USDA_API_KEY: str = os.getenv("USDA_API_KEY", "")
    USDA_BASE_URL: str = os.getenv(
        "USDA_BASE_URL", "https://quickstats.nass.usda.gov/api"
    )

    OPENWEATHER_API_KEY: str = os.getenv("OPENWEATHER_API_KEY", "")

    # ------------------------------------------------------------------ #
    # Local Demo / Mock Data Mode
    # ------------------------------------------------------------------ #
    DEMO_MODE: bool = _env_bool("DEMO_MODE", True)
    DEMO_RANDOM_SEED: int = int(os.getenv("DEMO_RANDOM_SEED", "42"))

    # ------------------------------------------------------------------ #
    # NLP / FAISS
    # ------------------------------------------------------------------ #
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))
    FAISS_INDEX_PATH: str = os.getenv(
        "FAISS_INDEX_PATH", "./data/processed/faiss_index.bin"
    )
    FAISS_META_PATH: str = os.getenv(
        "FAISS_META_PATH", "./data/processed/faiss_index.meta.json"
    )
    PGVECTOR_IVFFLAT_LISTS: int = int(os.getenv("PGVECTOR_IVFFLAT_LISTS", "100"))

    # ------------------------------------------------------------------ #
    # Model Artifacts
    # ------------------------------------------------------------------ #
    MODEL_ARTIFACTS_DIR: str = os.getenv(
        "MODEL_ARTIFACTS_DIR", "./models/artifacts"
    )

    # ------------------------------------------------------------------ #
    # API Server
    # ------------------------------------------------------------------ #
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_WORKERS: int = int(os.getenv("API_WORKERS", "4"))
    API_RATE_LIMIT_PER_MINUTE: int = int(
        os.getenv("API_RATE_LIMIT_PER_MINUTE", "1000")
    )

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "./logs/agri_research.log")

    # ------------------------------------------------------------------ #
    # Environment
    # ------------------------------------------------------------------ #
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    RAW_WEATHER_DIR: str = os.getenv("RAW_WEATHER_DIR", "./data/raw/weather")
    RAW_SOIL_DIR: str = os.getenv("RAW_SOIL_DIR", "./data/raw/soil")
    RAW_CROP_DIR: str = os.getenv("RAW_CROP_DIR", "./data/raw/crop_performance")
    PROCESSED_DATA_DIR: str = os.getenv("PROCESSED_DATA_DIR", "./data/processed")
    RESEARCH_REPORTS_DIR: str = os.getenv(
        "RESEARCH_REPORTS_DIR", "./data/external/research_reports"
    )

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"


settings = Settings()
