"""
config/logging_config.py

Configures Loguru for structured, leveled logging across the entire project.
Import `logger` from here instead of using the standard logging module.
"""

import sys
from loguru import logger
from config.settings import settings


def configure_logging() -> None:
    """Set up Loguru sinks: console + rotating file."""
    logger.remove()  # remove default sink

    # Console sink
    logger.add(
        sys.stderr,
        level=settings.LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File sink with rotation and retention
    logger.add(
        settings.LOG_FILE,
        level=settings.LOG_LEVEL,
        rotation="100 MB",
        retention="30 days",
        compression="zip",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        enqueue=True,   # thread-safe async logging
    )


configure_logging()

__all__ = ["logger"]
