"""
src/models/ensemble/xgboost_model.py

XGBoost Regressor for crop yield prediction.
Best-in-class for structured/tabular data; supports early stopping
and GPU acceleration (set tree_method="gpu_hist" if available).
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score

from src.models.base_model import BaseYieldModel
from config import logger


class XGBoostYieldModel(BaseYieldModel):
    """
    XGBoost gradient boosted trees for yield regression.

    Hyperparams
    -----------
    n_estimators     : number of trees, default 500
    learning_rate    : step size shrinkage, default 0.05
    max_depth        : tree depth, default 6
    subsample        : row sampling ratio, default 0.8
    colsample_bytree : column sampling ratio per tree, default 0.8
    reg_alpha        : L1 regularization, default 0.0
    reg_lambda       : L2 regularization, default 1.0
    early_stopping   : rounds without improvement before stopping, default 50
    random_state     : random seed, default 42
    n_jobs           : parallel threads, default -1
    """

    @property
    def name(self) -> str:
        return "XGBoost"

    def _build_model(self) -> XGBRegressor:
        return XGBRegressor(
            n_estimators     = self.hyperparams.get("n_estimators", 500),
            learning_rate    = self.hyperparams.get("learning_rate", 0.05),
            max_depth        = self.hyperparams.get("max_depth", 6),
            subsample        = self.hyperparams.get("subsample", 0.8),
            colsample_bytree = self.hyperparams.get("colsample_bytree", 0.8),
            reg_alpha        = self.hyperparams.get("reg_alpha", 0.0),
            reg_lambda       = self.hyperparams.get("reg_lambda", 1.0),
            random_state     = self.hyperparams.get("random_state", 42),
            n_jobs           = self.hyperparams.get("n_jobs", -1),
            verbosity        = 0,
        )

    def fit(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        X_val: np.ndarray | pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> "XGBoostYieldModel":
        """
        Override fit() to support optional validation set + early stopping.
        """
        early_stopping = self.hyperparams.get("early_stopping", 50)

        if X_val is not None and y_val is not None:
            logger.info(
                f"Training {self.name} with early stopping "
                f"(patience={early_stopping})"
            )
            self.model.set_params(early_stopping_rounds=early_stopping)
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            logger.info(f"Training {self.name} without validation set")
            # Ensure plain fit/cross-validation works without requiring eval_set.
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_train, y_train)

        self._is_fitted = True
        logger.info(f"{self.name} training complete")
        return self

    def cross_validate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        cv: int = 5,
    ) -> dict[str, float]:
        """Run k-fold cross-validation and return mean/std R² and MAE."""
        r2_scores = cross_val_score(self.model, X, y, cv=cv, scoring="r2")
        mae_scores = -cross_val_score(self.model, X, y, cv=cv, scoring="neg_mean_absolute_error")
        result = {
            "cv_r2_mean": float(r2_scores.mean()),
            "cv_r2_std":  float(r2_scores.std()),
            "cv_mae_mean": float(mae_scores.mean()),
            "cv_mae_std":  float(mae_scores.std()),
        }
        logger.info(
            f"{self.name} {cv}-fold CV | "
            f"R²={result['cv_r2_mean']:.4f}±{result['cv_r2_std']:.4f} | "
            f"MAE={result['cv_mae_mean']:.2f}±{result['cv_mae_std']:.2f}"
        )
        return result
