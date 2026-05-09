"""
src/models/regression/svr.py

Support Vector Regression (SVR) for crop yield prediction.
Effective in high-dimensional feature spaces and robust to outliers.
Uses RBF kernel by default; kernel and C/epsilon are tunable.
"""

from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV

from src.models.base_model import BaseYieldModel
from config import logger


class SVRYieldModel(BaseYieldModel):
    """
    Support Vector Regression with optional hyperparameter grid search.

    Hyperparams
    -----------
    kernel  : kernel type ("rbf" | "linear" | "poly"), default "rbf"
    C       : regularization parameter, default 1.0
    epsilon : epsilon-tube width, default 0.1
    gamma   : kernel coefficient ("scale" | "auto" | float), default "scale"
    tune    : if True, run a small GridSearchCV to find best C and epsilon
    """

    @property
    def name(self) -> str:
        return "Support Vector Regression"

    def _build_model(self):
        kernel  = self.hyperparams.get("kernel", "rbf")
        C       = self.hyperparams.get("C", 1.0)
        epsilon = self.hyperparams.get("epsilon", 0.1)
        gamma   = self.hyperparams.get("gamma", "scale")

        if self.hyperparams.get("tune", False):
            logger.info("SVR: running GridSearchCV for C and epsilon")
            base = SVR(kernel=kernel, gamma=gamma)
            param_grid = {
                "C":       [0.1, 1.0, 10.0, 100.0],
                "epsilon": [0.01, 0.1, 0.5, 1.0],
            }
            return GridSearchCV(base, param_grid, cv=5, scoring="r2", n_jobs=-1)

        return SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
