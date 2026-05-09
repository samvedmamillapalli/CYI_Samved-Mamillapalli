# Notebook 03 — Model Training & Comparison
# Run after 02_preprocessing.py has produced data/processed/*.csv

# %% [markdown]
# # 03 — Model Training & Comparison
#
# Trains all 6 yield prediction models on the processed feature set:
#   - OLS Linear Regression
#   - Ridge Regression (with cross-validated alpha)
#   - Support Vector Regression
#   - Random Forest (300 trees)
#   - Histogram Gradient Boosting
#   - XGBoost (with early stopping)
#
# Outputs:
#   - Model comparison table (reports/model_comparison.csv)
#   - Residual plots (reports/figures/03_residuals_*.png)
#   - Feature importance plots (reports/figures/03_feature_importance_*.png)

# %% [code]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.models.regression import OLSYieldModel, RidgeYieldModel, SVRYieldModel
from src.models.ensemble import (
    RandomForestYieldModel,
    GradientBoostingYieldModel,
    XGBoostYieldModel,
)
from src.models.evaluation.metrics import compute_metrics, compare_models, plot_residuals

sns.set_theme(style="whitegrid")

# ---- Load processed data ----------------------------------------- #
X_train = pd.read_csv("data/processed/X_train.csv")
X_test  = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test  = pd.read_csv("data/processed/y_test.csv").squeeze()

print(f"Training set: {X_train.shape}")
print(f"Test set:     {X_test.shape}")

# %% [code]
# ---- Instantiate all models -------------------------------------- #
MODELS = [
    OLSYieldModel(),
    RidgeYieldModel(use_cv=True),
    SVRYieldModel(tune=False),
    RandomForestYieldModel(n_estimators=300, random_state=42),
    GradientBoostingYieldModel(max_iter=200, random_state=42),
    XGBoostYieldModel(n_estimators=300, learning_rate=0.05, random_state=42),
]

# %% [code]
# ---- Train & evaluate all models --------------------------------- #
results = []
for model in MODELS:
    print(f"Training {model.name} ...")
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    metrics["model"] = model.name
    results.append(metrics)
    print(f"  MAE={metrics['mae']:.1f}  RMSE={metrics['rmse']:.1f}  R²={metrics['r2']:.3f}")

# %% [code]
# ---- Comparison table ------------------------------------------- #
comparison_df = (
    pd.DataFrame(results)
    .sort_values("r2", ascending=False)
    .reset_index(drop=True)
)
display(comparison_df)

Path("reports").mkdir(exist_ok=True)
comparison_df.to_csv("reports/model_comparison.csv", index=False)
print("Saved → reports/model_comparison.csv")

# %% [code]
# ---- Bar chart of R² scores ------------------------------------- #
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=comparison_df, x="model", y="r2", ax=ax)
ax.set_title("Model R² Comparison on Test Set")
ax.set_xlabel("")
ax.set_ylabel("R²")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("reports/figures/03_model_r2_comparison.png", dpi=150)
plt.show()

# %% [code]
# ---- Residual plots for top 3 models ---------------------------- #
top_3 = sorted(MODELS, key=lambda m: m.evaluate(X_test, y_test)["r2"], reverse=True)[:3]
for model in top_3:
    fig = plot_residuals(model, X_test, y_test, title=f"Residuals — {model.name}")
    fig.savefig(f"reports/figures/03_residuals_{model.name.replace(' ', '_')}.png", dpi=150)
    plt.show()

# %% [code]
# ---- Feature importances for ensemble models -------------------- #
ensemble_models = [m for m in MODELS if hasattr(m, "feature_importances")]
feature_cols = X_train.columns.tolist()

for model in ensemble_models:
    importances = model.feature_importances(feature_cols)
    top20 = importances.nlargest(20)
    fig, ax = plt.subplots(figsize=(8, 8))
    top20.sort_values().plot.barh(ax=ax)
    ax.set_title(f"Feature Importances — {model.name}")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(
        f"reports/figures/03_feature_importance_{model.name.replace(' ', '_')}.png",
        dpi=150,
    )
    plt.show()

# %% [code]
# ---- Save model artifacts --------------------------------------- #
Path("models/artifacts").mkdir(parents=True, exist_ok=True)
for model in MODELS:
    model.save("models/artifacts")
    print(f"Saved: {model.name}")
