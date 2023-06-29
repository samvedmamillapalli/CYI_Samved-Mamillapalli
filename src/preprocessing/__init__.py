from src.preprocessing.cleaner import DataCleaner, weather_cleaner, soil_cleaner, crop_cleaner
from src.preprocessing.feature_engineer import (
    compute_gdd,
    compute_cumulative_gdd,
    add_rolling_weather_features,
    compute_soil_moisture_index,
    add_lag_features,
    flag_irrigation,
    compute_fertilizer_efficiency,
    build_features,
)
from src.preprocessing.normalizer import FeatureNormalizer, TARGET_COLUMN


def run_preprocessing(*args, **kwargs):
    from src.preprocessing.pipeline import run_preprocessing as _run_preprocessing

    return _run_preprocessing(*args, **kwargs)

__all__ = [
    "DataCleaner",
    "weather_cleaner",
    "soil_cleaner",
    "crop_cleaner",
    "compute_gdd",
    "compute_cumulative_gdd",
    "add_rolling_weather_features",
    "compute_soil_moisture_index",
    "add_lag_features",
    "flag_irrigation",
    "compute_fertilizer_efficiency",
    "build_features",
    "FeatureNormalizer",
    "TARGET_COLUMN",
    "run_preprocessing",
]
