"""
src/models/train_all.py

Train and compare all 5+ crop yield prediction models, then save artifacts.

Run with:  python -m src.models.train_all
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from config import logger, settings
from src.models.regression import OLSYieldModel, RidgeYieldModel, SVRYieldModel
from src.models.ensemble import (
    RandomForestYieldModel,
    GradientBoostingYieldModel,
    XGBoostYieldModel,
)
from src.models.evaluation.metrics import compare_models, cross_validate_all, plot_residuals

PROCESSED_DIR = Path(settings.PROCESSED_DATA_DIR)
REPORTS_DIR   = Path("reports/figures")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
REQUIRED_PROCESSED_FILES = ("X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv")


def _load_target(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    if df.shape[1] == 0:
        raise ValueError(f"Target file has no columns: {path}")
    target = df.iloc[:, 0]
    target.name = target.name or "yield_kg_per_ha"
    return target


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test  = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = _load_target(PROCESSED_DIR / "y_train.csv")
    y_test  = _load_target(PROCESSED_DIR / "y_test.csv")
    return X_train, X_test, y_train, y_test


def _generate_demo_processed_data(processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    X, y = make_regression(
        n_samples=600,
        n_features=24,
        n_informative=12,
        noise=6.0,
        random_state=settings.DEMO_RANDOM_SEED,
    )
    y = y + 9000.0

    columns = [f"feature_{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=columns)
    y_sr = pd.Series(y, name="yield_kg_per_ha")

    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_sr, test_size=0.2, random_state=settings.DEMO_RANDOM_SEED
    )

    X_train.to_csv(processed_dir / "X_train.csv", index=False)
    X_test.to_csv(processed_dir / "X_test.csv", index=False)
    y_train.to_csv(processed_dir / "y_train.csv", index=False)
    y_test.to_csv(processed_dir / "y_test.csv", index=False)

    logger.warning(
        f"Generated deterministic demo processed dataset at {processed_dir} because processed inputs were missing/insufficient"
    )


def ensure_usable_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    missing = [name for name in REQUIRED_PROCESSED_FILES if not (PROCESSED_DIR / name).exists()]
    if missing:
        if not settings.DEMO_MODE:
            raise FileNotFoundError(
                f"Missing processed files: {missing}. Run preprocessing first or set DEMO_MODE=true."
            )
        _generate_demo_processed_data(PROCESSED_DIR)

    X_train, X_test, y_train, y_test = load_processed_data()

    if len(X_train) < 25 or len(X_test) < 5:
        if not settings.DEMO_MODE:
            raise ValueError(
                "Processed dataset is too small for stable training. "
                "Provide a larger dataset or enable DEMO_MODE=true."
            )
        _generate_demo_processed_data(PROCESSED_DIR)
        X_train, X_test, y_train, y_test = load_processed_data()

    return X_train, X_test, y_train, y_test


def build_models(cv_folds: int) -> list:
    return [
        OLSYieldModel(),
        RidgeYieldModel(alpha=[0.01, 0.1, 1, 10, 100], cv_folds=cv_folds),
        SVRYieldModel(kernel="rbf", C=10.0, epsilon=0.1),
        RandomForestYieldModel(n_estimators=300, max_depth=12),
        GradientBoostingYieldModel(max_iter=500, learning_rate=0.05),
        XGBoostYieldModel(n_estimators=500, learning_rate=0.05, max_depth=6),
    ]


def main():
    logger.info("=== Model Training Pipeline ===")

    X_train, X_test, y_train, y_test = ensure_usable_processed_data()
    logger.info(f"Data loaded | train={len(X_train)} | test={len(X_test)}")
    cv_folds = max(2, min(5, len(X_train)))
    logger.info(f"Cross-validation folds set to {cv_folds}")

    # ---- Define all models ---------------------------------------- #
    models = build_models(cv_folds=cv_folds)

    xgb_train_X = X_train
    xgb_train_y = y_train
    xgb_val_X = None
    xgb_val_y = None
    if len(X_train) >= 60:
        xgb_train_X, xgb_val_X, xgb_train_y, xgb_val_y = train_test_split(
            X_train,
            y_train,
            test_size=0.15,
            random_state=settings.DEMO_RANDOM_SEED,
        )

    # ---- Train all models ----------------------------------------- #
    for model in models:
        if isinstance(model, XGBoostYieldModel) and xgb_val_X is not None and xgb_val_y is not None:
            model.fit(xgb_train_X, xgb_train_y, X_val=xgb_val_X, y_val=xgb_val_y)
        else:
            model.fit(X_train, y_train)

    # ---- Evaluate ------------------------------------------------- #
    comparison = compare_models(models, X_test, y_test)
    comparison.to_csv("reports/model_comparison.csv", index=False)
    logger.info("Comparison table saved → reports/model_comparison.csv")

    # ---- Cross-validation ----------------------------------------- #
    for model in models:
        if isinstance(model, XGBoostYieldModel):
            model.model.set_params(early_stopping_rounds=None)

    cv_results = cross_validate_all(models, X_train, y_train, cv=cv_folds)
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
