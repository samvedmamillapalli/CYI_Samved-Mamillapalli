"""
src/models/evaluation/metrics.py

Centralized model evaluation utilities:
  - Per-model metric computation
  - Cross-model comparison tables
  - Residual analysis
  - Scenario comparison (irrigated vs. rainfed, fertilizer levels, etc.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate

from config import logger
from src.models.base_model import BaseYieldModel


# ------------------------------------------------------------------ #
# Single-model metrics
# ------------------------------------------------------------------ #

def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    label: str = "",
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, and R² for one model's predictions."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = r2_score(y_true, y_pred)
    # MAPE (avoid div/0 for zero yields)
    mask = np.array(y_true) != 0
    mape = float(np.mean(np.abs((np.array(y_true)[mask] - y_pred[mask]) / np.array(y_true)[mask])) * 100)

    metrics = {"mae": mae, "rmse": rmse, "r2": r2, "mape_pct": mape}
    if label:
        logger.info(
            f"[{label}] MAE={mae:.2f} | RMSE={rmse:.2f} | R²={r2:.4f} | MAPE={mape:.2f}%"
        )
    return metrics


# ------------------------------------------------------------------ #
# Multi-model comparison
# ------------------------------------------------------------------ #

def compare_models(
    models: list[BaseYieldModel],
    X_test: np.ndarray | pd.DataFrame,
    y_test: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """
    Evaluate all models on the same test set and return a comparison DataFrame.

    Returns
    -------
    DataFrame with columns: model_name | mae | rmse | r2 | mape_pct
    sorted by R² descending.
    """
    rows = []
    for model in models:
        y_pred = model.predict(X_test)
        m = compute_metrics(y_test, y_pred, label=model.name)
        rows.append({"model": model.name, **m})

    df = pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)
    logger.info(f"\n{df.to_string(index=False)}")
    return df


# ------------------------------------------------------------------ #
# Cross-validation comparison
# ------------------------------------------------------------------ #

def cross_validate_all(
    models: list[BaseYieldModel],
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    cv: int = 5,
) -> pd.DataFrame:
    """
    Run k-fold cross-validation for all models and return a summary DataFrame.
    """
    rows = []
    for model in models:
        scores = cross_validate(
            model.model, X, y,
            cv=cv,
            scoring=["r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"],
            return_train_score=True,
        )
        rows.append({
            "model":        model.name,
            "cv_r2_mean":   scores["test_r2"].mean(),
            "cv_r2_std":    scores["test_r2"].std(),
            "cv_mae_mean":  -scores["test_neg_mean_absolute_error"].mean(),
            "cv_rmse_mean": -scores["test_neg_root_mean_squared_error"].mean(),
        })
    df = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    logger.info(f"\nCross-validation results ({cv}-fold):\n{df.to_string(index=False)}")
    return df


# ------------------------------------------------------------------ #
# Residual analysis plots
# ------------------------------------------------------------------ #

def plot_residuals(
    model: BaseYieldModel,
    X_test: np.ndarray | pd.DataFrame,
    y_test: np.ndarray | pd.Series,
    save_path: str | None = None,
) -> None:
    """
    Generate residual vs. predicted and Q-Q residual plots.
    Saves figure if save_path is provided.
    """
    y_pred = model.predict(X_test)
    residuals = np.array(y_test) - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Residual Analysis — {model.name}", fontsize=14)

    # Residuals vs. predicted
    axes[0].scatter(y_pred, residuals, alpha=0.4, s=10)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted Yield (kg/ha)")
    axes[0].set_ylabel("Residual (kg/ha)")
    axes[0].set_title("Residuals vs. Predicted")

    # Distribution of residuals
    axes[1].hist(residuals, bins=40, edgecolor="white")
    axes[1].set_xlabel("Residual (kg/ha)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Residual plot saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ #
# Scenario comparison (irrigation, fertilizer levels)
# ------------------------------------------------------------------ #

def compare_scenarios(
    model: BaseYieldModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scenario_col: str,
) -> pd.DataFrame:
    """
    Evaluate model accuracy broken down by a categorical scenario column.

    E.g. scenario_col="is_irrigated" to compare irrigated vs. rainfed performance.
    """
    if scenario_col not in X_test.columns:
        raise ValueError(f"Column '{scenario_col}' not found in X_test")

    rows = []
    for label, group_idx in X_test.groupby(X_test[scenario_col]).groups.items():
        X_grp = X_test.loc[group_idx]
        y_grp = y_test.loc[group_idx]
        m = compute_metrics(y_grp, model.predict(X_grp))
        rows.append({"scenario": label, "n_samples": len(y_grp), **m})

    return pd.DataFrame(rows)
