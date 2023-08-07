"""
src/integration/seed_data_layer.py

Create a reproducible local data layer for development and notebook/testing use.

This script intentionally generates synthetic/demo operational data and labels
all generated assets as synthetic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from config import logger, settings
from src.integration.centralizer import centralize_all
from src.integration.data_contracts import CANONICAL_SCHEMAS, validate_dataframe
from src.integration.database import (
    IS_POSTGRES,
    engine,
    init_db,
    DataAssetManifest,
)
from src.integration.vector_store import (
    log_vector_backend_status,
    upsert_reports_and_chunks,
    upsert_embeddings,
)
from src.nlp.embeddings import EmbeddingGenerator
from src.nlp.report_parser import PlainTextReportParser, ReportChunk
from src.nlp.similarity_search import FAISSIndexBuilder


_insert = pg_insert if IS_POSTGRES else sqlite_insert


def _ensure_dirs() -> dict[str, Path]:
    root = Path(settings.PROJECT_ROOT)
    paths = {
        "raw_weather": root / "data/raw/weather",
        "raw_soil": root / "data/raw/soil",
        "raw_soil_input": root / "data/raw/soil/input",
        "raw_crop": root / "data/raw/crop_performance",
        "raw_crop_local": root / "data/raw/crop_performance/local",
        "interim": root / "data/interim",
        "processed": root / "data/processed",
        "reports": root / "data/external/research_reports",
        "metadata": root / "data/metadata",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def _generate_weather(seed: int = 2023) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fields = ["field_mn_001", "field_mn_013", "field_ia_053", "field_il_031", "field_il_057"]
    stations = {
        "field_mn_001": "GHCND:USW00014922",
        "field_mn_013": "GHCND:USW00014918",
        "field_ia_053": "GHCND:USW00014933",
        "field_il_031": "GHCND:USW00094846",
        "field_il_057": "GHCND:USW00094870",
    }
    dates = pd.date_range("2022-04-01", "2023-10-31", freq="D")

    rows: list[dict[str, Any]] = []
    for field in fields:
        station_id = stations[field]
        phase = rng.uniform(0.0, 2.0 * np.pi)
        for ts in dates:
            doy = ts.dayofyear
            seasonal = 14.0 * np.sin((2.0 * np.pi * doy / 365.25) + phase)
            mean_temp = 12.0 + seasonal + rng.normal(0.0, 1.8)
            tmax = mean_temp + rng.uniform(3.5, 8.5)
            tmin = mean_temp - rng.uniform(3.0, 7.5)
            precip = max(0.0, rng.gamma(1.4, 2.8) - 0.9)

            rows.append(
                {
                    "station_id": station_id,
                    "field_id": field,
                    "timestamp": ts,
                    "temperature_c": round(float((tmax + tmin) / 2.0), 3),
                    "temperature_c_max": round(float(tmax), 3),
                    "temperature_c_min": round(float(tmin), 3),
                    "humidity_pct": round(float(np.clip(61 + rng.normal(0, 11), 18, 99)), 3),
                    "precipitation_mm": round(float(precip), 3),
                    "wind_speed_ms": round(float(np.clip(rng.normal(3.2, 1.1), 0, 18)), 3),
                    "solar_radiation_wm2": round(float(np.clip(430 + seasonal * 15 + rng.normal(0, 55), 35, 980)), 3),
                    "source": "SYNTHETIC_DEMO",
                }
            )
    return pd.DataFrame(rows)


def _generate_soil(weather_df: pd.DataFrame, seed: int = 2023) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 7)
    rows: list[dict[str, Any]] = []

    weather_df = weather_df.copy()
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])

    for (field_id, ts), grp in weather_df.groupby(["field_id", "timestamp"]):
        temp = float(grp["temperature_c"].mean())
        rain = float(grp["precipitation_mm"].sum())
        moisture = np.clip(28 + 0.35 * rain + rng.normal(0, 3.4), 8, 62)

        rows.append(
            {
                "sensor_id": f"sensor_{field_id}",
                "field_id": field_id,
                "timestamp": ts,
                "depth_cm": 20.0,
                "moisture_pct": round(float(moisture), 3),
                "temperature_c": round(float(np.clip(temp - rng.uniform(0.8, 2.5), -8, 38)), 3),
                "ph": round(float(np.clip(rng.normal(6.5, 0.35), 5.1, 7.8)), 3),
                "nitrogen_ppm": round(float(np.clip(rng.normal(34, 9), 6, 88)), 3),
                "phosphorus_ppm": round(float(np.clip(rng.normal(24, 6), 4, 72)), 3),
                "potassium_ppm": round(float(np.clip(rng.normal(30, 7), 5, 95)), 3),
                "organic_matter_pct": round(float(np.clip(rng.normal(3.8, 0.9), 1.1, 7.2)), 3),
            }
        )
    return pd.DataFrame(rows)


def _generate_crop(weather_df: pd.DataFrame, soil_df: pd.DataFrame, seed: int = 2023) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 17)
    crop_cycle = {
        "field_mn_001": "CORN",
        "field_mn_013": "SOYBEAN",
        "field_ia_053": "CORN",
        "field_il_031": "WHEAT",
        "field_il_057": "SOYBEAN",
    }
    state_cycle = {
        "field_mn_001": "MN",
        "field_mn_013": "MN",
        "field_ia_053": "IA",
        "field_il_031": "IL",
        "field_il_057": "IL",
    }

    weather_df = weather_df.copy()
    soil_df = soil_df.copy()
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])
    soil_df["timestamp"] = pd.to_datetime(soil_df["timestamp"])
    weather_df["year"] = weather_df["timestamp"].dt.year
    soil_df["year"] = soil_df["timestamp"].dt.year

    rows: list[dict[str, Any]] = []
    for field_id in sorted(crop_cycle):
        for year in (2022, 2023):
            w = weather_df[(weather_df["field_id"] == field_id) & (weather_df["year"] == year)]
            s = soil_df[(soil_df["field_id"] == field_id) & (soil_df["year"] == year)]
            if w.empty or s.empty:
                continue

            avg_temp = float(w["temperature_c"].mean())
            total_rain = float(w["precipitation_mm"].sum())
            avg_moisture = float(s["moisture_pct"].mean())

            fertilizer = float(np.clip(rng.normal(138, 28), 55, 230))
            pesticide = float(np.clip(rng.normal(10, 2.1), 1, 24))
            irrigated = rng.random() < 0.42
            irrigation_method = "sprinkler" if irrigated else "rainfed"

            base_by_crop = {"CORN": 8200.0, "SOYBEAN": 3600.0, "WHEAT": 4700.0}
            base = base_by_crop[crop_cycle[field_id]]

            yield_kg_per_ha = (
                base
                + 16.0 * avg_temp
                + 1.4 * total_rain
                + 15.0 * avg_moisture
                + (220 if irrigated else 0)
                + 2.2 * fertilizer
                + rng.normal(0, 260)
            )

            rows.append(
                {
                    "field_id": field_id,
                    "crop_type": crop_cycle[field_id],
                    "growing_season": year,
                    "planting_date": f"{year}-04-20",
                    "harvest_date": f"{year}-10-05",
                    "yield_kg_per_ha": round(float(np.clip(yield_kg_per_ha, 1800, 14000)), 3),
                    "irrigation_method": irrigation_method,
                    "fertilizer_type": "NPK 20-10-10",
                    "fertilizer_kg_per_ha": round(fertilizer, 3),
                    "pesticide_type": "Integrated Program",
                    "pesticide_kg_per_ha": round(pesticide, 3),
                    "soil_type": str(rng.choice(["loam", "silty_loam", "clay_loam"])),
                    "county_fips": field_id.split("_")[-1],
                    "state_code": state_cycle[field_id],
                    "data_source": "SYNTHETIC_DEMO",
                }
            )

    return pd.DataFrame(rows)


def _write_demo_corpus(report_dir: Path) -> None:
    docs = {
        "demo_irrigation_corn_2021.md": """# Irrigation Scheduling for Corn Yield Stability\n\nYear: 2021\nDOI: 10.1234/agri.irrigation.2021.001\n\nThis synthetic demo report summarizes irrigation timing effects for corn fields\nin the Upper Midwest. Key variables include cumulative precipitation, soil moisture\nindex, and fertilizer application intensity.\n\nFindings section in this demo text is illustrative only and should not be treated\nas real research evidence.\n""",
        "demo_soil_nutrient_response_2020.md": """# Soil Nutrient Balance and Soybean Yield\n\nYear: 2020\nDOI: 10.1234/agri.soil.2020.014\n\nThis synthetic demo corpus document discusses nitrogen, phosphorus, and potassium\nprofiles in rotational soybean systems. It is designed for embedding and retrieval\nworkflows and does not represent validated field trial conclusions.\n""",
        "demo_weather_extremes_wheat_2019.md": """# Weather Extremes and Wheat Performance\n\nYear: 2019\nDOI: 10.1234/agri.weather.2019.051\n\nSynthetic benchmark text for retrieval experiments. Topics include cumulative\ngrowing degree days, heat stress events, and precipitation deficits.\n""",
        "demo_multisource_ml_pipeline_2023.md": """# Multi-Source ML Pipeline for Crop Yield Prediction\n\nYear: 2023\nDOI: 10.1234/agri.pipeline.2023.007\n\nSynthetic demo document describing end-to-end ingestion, preprocessing, model\ntraining, and vector retrieval integration for local development workflows.\n""",
    }

    for name, text in docs.items():
        (report_dir / name).write_text(text, encoding="utf-8")


def _validate_or_raise(df: pd.DataFrame, schema_name: str) -> None:
    report = validate_dataframe(df, schema_name)
    if not report["valid"]:
        raise ValueError(f"{schema_name} validation failed: {report['errors']}")


def _build_vector_artifacts(report_dir: Path, processed_dir: Path) -> tuple[list[ReportChunk], np.ndarray]:
    parser = PlainTextReportParser(chunk_size=800, chunk_overlap=150)

    chunks: list[ReportChunk] = []
    for path in sorted(report_dir.glob("*.md")):
        file_chunks = parser.parse_file(path)
        for c in file_chunks:
            c.metadata["source_path"] = str(path)
            c.metadata["is_synthetic"] = True
        chunks.extend(file_chunks)

    if not chunks:
        raise RuntimeError("No corpus files found for vector artifact generation")

    chunks_df = pd.DataFrame(
        [
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "text": c.text,
                "title": c.metadata.get("title"),
                "year": c.metadata.get("year"),
                "doi": c.metadata.get("doi"),
                "source_path": c.metadata.get("source_path"),
            }
            for c in chunks
        ]
    )
    _validate_or_raise(chunks_df, "research_chunk")
    chunks_df.to_csv(processed_dir / "research_chunks_demo.csv", index=False)

    embedder = EmbeddingGenerator()
    embeddings = embedder.embed_chunks(chunks)
    np.save(processed_dir / "research_embeddings_demo.npy", embeddings)

    builder = FAISSIndexBuilder(embedding_generator=embedder)
    builder.build(chunks)
    builder.save(processed_dir)

    return chunks, embeddings


def _write_schema_catalog(metadata_dir: Path) -> None:
    serializable = {
        schema: {
            col: {
                "dtype": rule.dtype,
                "nullable": rule.nullable,
                "min_value": rule.min_value,
                "max_value": rule.max_value,
            }
            for col, rule in columns.items()
        }
        for schema, columns in CANONICAL_SCHEMAS.items()
    }
    (metadata_dir / "schema_catalog.json").write_text(
        json.dumps(serializable, indent=2), encoding="utf-8"
    )


def _write_manifests(
    metadata_dir: Path,
    weather_df: pd.DataFrame,
    soil_df: pd.DataFrame,
    crop_df: pd.DataFrame,
    chunks: list[ReportChunk],
    embeddings: np.ndarray,
) -> list[dict[str, Any]]:
    dataset_manifest = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "label": "SYNTHETIC_DEMO_DATA",
        "assets": [
            {
                "asset_name": "weather_demo_daily_2022_2023",
                "asset_path": "data/raw/weather/weather_demo_daily_2022_2023.csv",
                "schema": "weather",
                "row_count": int(len(weather_df)),
                "is_synthetic": True,
            },
            {
                "asset_name": "soil_demo_daily_2022_2023",
                "asset_path": "data/raw/soil/soil_demo_daily_2022_2023.csv",
                "schema": "soil",
                "row_count": int(len(soil_df)),
                "is_synthetic": True,
            },
            {
                "asset_name": "crop_demo_local_records_2022_2023",
                "asset_path": "data/raw/crop_performance/crop_records_demo_consolidated.csv",
                "schema": "crop",
                "row_count": int(len(crop_df)),
                "is_synthetic": True,
            },
        ],
    }

    vector_manifest = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "label": "SYNTHETIC_DEMO_VECTOR_DATA",
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "embedding_dim": int(embeddings.shape[1]),
        "chunk_count": int(len(chunks)),
        "faiss_artifacts": {
            "index": "data/processed/faiss_index.bin",
            "metadata": "data/processed/faiss_index.meta.json",
        },
        "persistent_vector_store": {
            "backend": "postgresql+pgvector" if IS_POSTGRES else "sqlite_json_fallback",
            "table": "report_embeddings",
            "role": "Persistent vector-table representation and queryable storage",
        },
        "faiss_role": "Local retrieval/index experiments and notebook workflows",
    }

    (metadata_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2), encoding="utf-8"
    )
    (metadata_dir / "vector_manifest.json").write_text(
        json.dumps(vector_manifest, indent=2), encoding="utf-8"
    )

    manifest_rows: list[dict[str, Any]] = []
    for asset in dataset_manifest["assets"]:
        manifest_rows.append(
            {
                "asset_name": asset["asset_name"],
                "asset_path": asset["asset_path"],
                "schema_name": asset["schema"],
                "is_synthetic": 1,
                "row_count": int(asset["row_count"]),
                "notes": "Synthetic demo dataset generated for local reproducible development.",
                "extra_json": {"kind": "tabular"},
            }
        )

    manifest_rows.append(
        {
            "asset_name": "research_embeddings_demo",
            "asset_path": "data/processed/research_embeddings_demo.npy",
            "schema_name": "embedding_vector",
            "is_synthetic": 1,
            "row_count": int(len(chunks)),
            "notes": "Synthetic corpus embeddings for FAISS and vector-table workflows.",
            "extra_json": {
                "embedding_dim": int(embeddings.shape[1]),
                "embedding_model": settings.EMBEDDING_MODEL_NAME,
            },
        }
    )

    return manifest_rows


def _upsert_manifest_rows(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0

    with engine.begin() as conn:
        stmt = _insert(DataAssetManifest).values(rows)
        if IS_POSTGRES:
            stmt = stmt.on_conflict_do_update(
                index_elements=["asset_name"],
                set_={
                    "asset_path": stmt.excluded.asset_path,
                    "schema_name": stmt.excluded.schema_name,
                    "is_synthetic": stmt.excluded.is_synthetic,
                    "row_count": stmt.excluded.row_count,
                    "notes": stmt.excluded.notes,
                    "extra_json": stmt.excluded.extra_json,
                },
            )
        else:
            stmt = stmt.prefix_with("OR REPLACE")

        result = conn.execute(stmt)
    return int(result.rowcount or 0)


def main(seed: int = 2023) -> None:
    paths = _ensure_dirs()

    weather_df = _generate_weather(seed=seed)
    soil_df = _generate_soil(weather_df, seed=seed)
    crop_df = _generate_crop(weather_df, soil_df, seed=seed)

    _validate_or_raise(weather_df, "weather")
    _validate_or_raise(soil_df, "soil")
    _validate_or_raise(crop_df, "crop")

    weather_path = paths["raw_weather"] / "weather_demo_daily_2022_2023.csv"
    soil_path = paths["raw_soil"] / "soil_demo_daily_2022_2023.csv"
    soil_input_path = paths["raw_soil_input"] / "soil_sensor_demo_input.csv"
    crop_path = paths["raw_crop"] / "crop_records_demo_consolidated.csv"
    crop_local_path = paths["raw_crop_local"] / "farm_records_demo_2022_2023.csv"

    weather_df.to_csv(weather_path, index=False)
    soil_df.to_csv(soil_path, index=False)
    crop_df.to_csv(crop_path, index=False)
    crop_df.to_csv(crop_local_path, index=False)

    soil_df.rename(
        columns={
            "sensor_id": "sensor",
            "field_id": "field",
            "timestamp": "datetime",
            "depth_cm": "depth",
            "moisture_pct": "moisture",
            "temperature_c": "soil_temp",
            "ph": "ph_value",
            "nitrogen_ppm": "n_ppm",
            "phosphorus_ppm": "p_ppm",
            "potassium_ppm": "k_ppm",
            "organic_matter_pct": "om_pct",
        }
    ).to_csv(soil_input_path, index=False)

    weather_interim = weather_df.copy()
    weather_interim["date"] = pd.to_datetime(weather_interim["timestamp"]).dt.floor("D")
    soil_interim = soil_df.copy()
    soil_interim["date"] = pd.to_datetime(soil_interim["timestamp"]).dt.floor("D")
    interim = weather_interim.merge(soil_interim, on=["field_id", "date"], how="inner", suffixes=("_weather", "_soil"))
    interim.to_csv(paths["interim"] / "weather_soil_demo_daily_2022_2023.csv", index=False)

    _write_demo_corpus(paths["reports"])

    chunks, embeddings = _build_vector_artifacts(paths["reports"], paths["processed"])

    init_db()
    log_vector_backend_status()
    load_counts = centralize_all(weather_df=weather_df, soil_df=soil_df, crop_df=crop_df)
    chunk_counts = upsert_reports_and_chunks(chunks)
    embed_count = upsert_embeddings(chunks=chunks, embeddings=embeddings, source_backend="faiss")

    _write_schema_catalog(paths["metadata"])
    manifest_rows = _write_manifests(paths["metadata"], weather_df, soil_df, crop_df, chunks, embeddings)
    manifest_count = _upsert_manifest_rows(manifest_rows)

    logger.info("Synthetic data layer seed completed")
    logger.info(f"Centralized rows: {load_counts}")
    logger.info(f"Corpus rows: {chunk_counts}")
    logger.info(f"Embedding rows: {embed_count}")
    logger.info(f"Manifest rows upserted: {manifest_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic data-layer assets for local development")
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()
    main(seed=args.seed)
