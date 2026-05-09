"""
src/models/ensemble/random_forest.py

Random Forest Regressor for crop yield prediction.
Strong out-of-the-box baseline for tabular agricultural data;
also provides built-in feature importances.
"""

from sklearn.ensemble import RandomForestRegressor

from src.models.base_model import BaseYieldModel
from config import logger


class RandomForestYieldModel(BaseYieldModel):
    """
    Ensemble of decision trees trained with bagging.

    Hyperparams
    -----------
    n_estimators     : number of trees, default 300
    max_depth        : max tree depth (None = unlimited), default None
    min_samples_leaf : minimum samples per leaf, default 2
    max_features     : features to consider per split ("sqrt" | float), default "sqrt"
    random_state     : random seed, default 42
    n_jobs           : parallel jobs (-1 = all cores), default -1
    """

    @property
    def name(self) -> str:
        return "Random Forest"

    def _build_model(self) -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators    = self.hyperparams.get("n_estimators", 300),
            max_depth       = self.hyperparams.get("max_depth", None),
            min_samples_leaf= self.hyperparams.get("min_samples_leaf", 2),
            max_features    = self.hyperparams.get("max_features", "sqrt"),
            random_state    = self.hyperparams.get("random_state", 42),
            n_jobs          = self.hyperparams.get("n_jobs", -1),
        )

    def feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        """Return sorted feature importances as a dict {feature: importance}."""
        self._check_fitted()
        importances = self.model.feature_importances_
        return dict(
            sorted(
                zip(feature_names, importances),
                key=lambda x: x[1],
                reverse=True,
            )
        )
