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


class Settings:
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
    # NLP / FAISS
    # ------------------------------------------------------------------ #
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    FAISS_INDEX_PATH: str = os.getenv(
        "FAISS_INDEX_PATH", "./data/processed/faiss_index.bin"
    )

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

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"


settings = Settings()
