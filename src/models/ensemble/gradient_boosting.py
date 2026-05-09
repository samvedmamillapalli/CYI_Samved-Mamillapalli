"""
src/models/ensemble/gradient_boosting.py

Gradient Boosting Regressor (scikit-learn HistGradientBoosting variant)
for crop yield prediction. Faster than vanilla GBR on large datasets
and supports native missing-value handling.
"""

from sklearn.ensemble import HistGradientBoostingRegressor

from src.models.base_model import BaseYieldModel


class GradientBoostingYieldModel(BaseYieldModel):
    """
    Histogram-based Gradient Boosting (sklearn).

    Hyperparams
    -----------
    max_iter          : number of boosting rounds, default 500
    learning_rate     : shrinkage factor, default 0.05
    max_depth         : tree depth, default 6
    min_samples_leaf  : minimum samples per leaf, default 20
    l2_regularization : L2 regularization strength, default 0.1
    random_state      : random seed, default 42
    """

    @property
    def name(self) -> str:
        return "Gradient Boosting (HistGB)"

    def _build_model(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter          = self.hyperparams.get("max_iter", 500),
            learning_rate     = self.hyperparams.get("learning_rate", 0.05),
            max_depth         = self.hyperparams.get("max_depth", 6),
            min_samples_leaf  = self.hyperparams.get("min_samples_leaf", 20),
            l2_regularization = self.hyperparams.get("l2_regularization", 0.1),
            random_state      = self.hyperparams.get("random_state", 42),
        )
