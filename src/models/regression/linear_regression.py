"""
src/models/regression/linear_regression.py

Ordinary Least Squares (OLS) baseline model for crop yield prediction.
Serves as the performance baseline that all ensemble models must beat.
"""

from sklearn.linear_model import LinearRegression

from src.models.base_model import BaseYieldModel


class OLSYieldModel(BaseYieldModel):
    """
    Standard OLS regression baseline.

    Hyperparams
    -----------
    fit_intercept : bool, default True
    """

    @property
    def name(self) -> str:
        return "OLS Linear Regression"

    def _build_model(self) -> LinearRegression:
        return LinearRegression(
            fit_intercept=self.hyperparams.get("fit_intercept", True),
        )
