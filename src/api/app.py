"""
src/api/app.py

FastAPI application factory.
Mounts all route groups and configures middleware (CORS, rate limiting).
Designed to serve 5,000,000+ requests via Uvicorn + multiple workers.

Start with:
    uvicorn src.api.app:app --workers 4 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings, logger
from src.api.routes.data import router as data_router
from src.api.routes.predictions import router as predictions_router
from src.api.routes.search import router as search_router
from src.api.middleware.rate_limiter import RateLimitMiddleware


def create_app() -> FastAPI:
    app = FastAPI(
        title="AgriResearch API",
        description=(
            "AI-driven crop yield prediction and agricultural intelligence platform. "
            "Integrates weather, soil, and crop data to power ML predictions "
            "and NLP-based research report retrieval."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ---- CORS ------------------------------------------------------- #
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if not settings.is_production else [],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ---- Rate limiting ---------------------------------------------- #
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=settings.API_RATE_LIMIT_PER_MINUTE,
    )

    # ---- Routers ---------------------------------------------------- #
    app.include_router(data_router,        prefix="/data",        tags=["Data"])
    app.include_router(predictions_router, prefix="/predictions", tags=["Predictions"])
    app.include_router(search_router,      prefix="/search",      tags=["Search"])

    # ---- Lifecycle hooks -------------------------------------------- #
    @app.on_event("startup")
    async def startup_event():
        logger.info(f"AgriResearch API starting | env={settings.ENVIRONMENT}")

    @app.on_event("shutdown")
    async def shutdown_event():
        logger.info("AgriResearch API shutting down")

    return app


app = create_app()
