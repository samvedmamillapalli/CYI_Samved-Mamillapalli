"""
src/models/train_all.py

Train and compare all 5+ crop yield prediction models, then save artifacts.

Run with:  python -m src.models.train_all
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import logger, settings
from src.models.regression import OLSYieldModel, RidgeYieldModel, SVRYieldModel
from src.models.ensemble import (
    RandomForestYieldModel,
    GradientBoostingYieldModel,
    XGBoostYieldModel,
)
from src.models.evaluation.metrics import compare_models, cross_validate_all, plot_residuals

PROCESSED_DIR = Path("data/processed")
REPORTS_DIR   = Path("reports/figures")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_data():
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test  = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    y_test  = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def main():
    logger.info("=== Model Training Pipeline ===")

    X_train, X_test, y_train, y_test = load_processed_data()
    logger.info(f"Data loaded | train={len(X_train)} | test={len(X_test)}")

    # ---- Define all models ---------------------------------------- #
    models = [
        OLSYieldModel(),
        RidgeYieldModel(alpha=[0.01, 0.1, 1, 10, 100]),
        SVRYieldModel(kernel="rbf", C=10.0, epsilon=0.1),
        RandomForestYieldModel(n_estimators=300, max_depth=12),
        GradientBoostingYieldModel(max_iter=500, learning_rate=0.05),
        XGBoostYieldModel(n_estimators=500, learning_rate=0.05, max_depth=6),
    ]

    # ---- Train all models ----------------------------------------- #
    for model in models:
        model.fit(X_train, y_train)

    # ---- Evaluate ------------------------------------------------- #
    comparison = compare_models(models, X_test, y_test)
    comparison.to_csv("reports/model_comparison.csv", index=False)
    logger.info("Comparison table saved → reports/model_comparison.csv")

    # ---- Cross-validation ----------------------------------------- #
    cv_results = cross_validate_all(models, X_train, y_train, cv=5)
    cv_results.to_csv("reports/cross_validation_results.csv", index=False)

    # ---- Residual plots for top 3 models -------------------------- #
    for model in models[:3]:
        plot_residuals(
            model, X_test, y_test,
            save_path=str(
                REPORTS_DIR / f"residuals_{model.name.replace(' ', '_').lower()}.png"
            ),
        )

    # ---- Save all model artifacts --------------------------------- #
    for model in models:
        model.save(settings.MODEL_ARTIFACTS_DIR)

    logger.info("=== Model Training Pipeline Complete ===")
    logger.info(f"\nBest model: {comparison.iloc[0]['model']} "
                f"(R²={comparison.iloc[0]['r2']:.4f})")


if __name__ == "__main__":
    main()
