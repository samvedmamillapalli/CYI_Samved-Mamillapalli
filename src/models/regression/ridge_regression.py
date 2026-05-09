"""
src/models/regression/ridge_regression.py

Ridge (L2-regularized) regression for crop yield prediction.
Better than OLS when features are correlated (e.g. rolling temperature lags).
Alpha (regularization strength) is tuned via cross-validation.
"""

from sklearn.linear_model import Ridge, RidgeCV
import numpy as np

from src.models.base_model import BaseYieldModel
from config import logger


class RidgeYieldModel(BaseYieldModel):
    """
    L2-regularized linear regression.

    Hyperparams
    -----------
    alpha     : regularization strength (float or list for cross-validation)
    cv_folds  : number of CV folds used when alpha is a list
    """

    @property
    def name(self) -> str:
        return "Ridge Regression"

    def _build_model(self):
        alpha = self.hyperparams.get("alpha", [0.01, 0.1, 1.0, 10.0, 100.0])
        cv_folds = self.hyperparams.get("cv_folds", 5)

        if isinstance(alpha, list):
            logger.info(f"RidgeCV will search alphas: {alpha} over {cv_folds} folds")
            return RidgeCV(alphas=np.array(alpha), cv=cv_folds)

        return Ridge(alpha=alpha)
