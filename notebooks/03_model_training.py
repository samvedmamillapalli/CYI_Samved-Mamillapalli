# Notebook 03 — Model Training & Comparison

# %% [markdown]
# # 03 — Model Training and Comparison (Research Models)
#
# **Purpose**
# - Train and compare the six yield-prediction models used by the research pipeline.
# - Produce evaluation outputs that feed the paper figures/tables.
#
# **Inputs**
# - Preferred: `data/processed/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`
# - Fallback: deterministic demo processed data auto-generated in DEMO mode.
#
# **Outputs / Artifacts**
# - `reports/model_comparison.csv`
# - `reports/cross_validation_results.csv`
# - `reports/figures/03_model_r2_comparison.png`
# - `reports/figures/03_residuals_*.png`
# - `reports/figures/03_feature_importance_*.png`
# - `models/artifacts/*.pkl`

# %%
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from config import settings
from src.models.ensemble import XGBoostYieldModel
from src.models.evaluation.metrics import compare_models, cross_validate_all, plot_residuals
from src.models.train_all import build_models, ensure_usable_processed_data

sns.set_theme(style="whitegrid", palette="muted")

Path("reports").mkdir(parents=True, exist_ok=True)
Path("reports/figures").mkdir(parents=True, exist_ok=True)
Path(settings.MODEL_ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)

# %%
# Load processed data (with deterministic fallback in DEMO mode)
X_train, X_test, y_train, y_test = ensure_usable_processed_data()
print(f"Training set: {X_train.shape}")
print(f"Test set:     {X_test.shape}")

cv_folds = max(2, min(5, len(X_train)))
print(f"Cross-validation folds: {cv_folds}")

# %%
# Instantiate and train all six models
models = build_models(cv_folds=cv_folds)

xgb_train_X = X_train
xgb_train_y = y_train
xgb_val_X = None
xgb_val_y = None
if len(X_train) >= 60:
    xgb_train_X, xgb_val_X, xgb_train_y, xgb_val_y = train_test_split(
        X_train, y_train, test_size=0.15, random_state=settings.DEMO_RANDOM_SEED
    )

for model in models:
    print(f"Training {model.name} ...")
    if isinstance(model, XGBoostYieldModel) and xgb_val_X is not None and xgb_val_y is not None:
        model.fit(xgb_train_X, xgb_train_y, X_val=xgb_val_X, y_val=xgb_val_y)
    else:
        model.fit(X_train, y_train)

# %%
# Test-set comparison table
comparison_df = compare_models(models, X_test, y_test)
print("\nModel comparison:")
print(comparison_df.to_string(index=False))
comparison_df.to_csv("reports/model_comparison.csv", index=False)

# Relative improvement vs OLS baseline in this run
if "OLS Linear Regression" in set(comparison_df["model"]):
    ols_mae = float(comparison_df.loc[comparison_df["model"] == "OLS Linear Regression", "mae"].iloc[0])
    best_mae = float(comparison_df["mae"].min())
    improvement = (ols_mae - best_mae) / ols_mae * 100 if ols_mae else 0.0
    print(f"\nMAE improvement vs OLS baseline in this run: {improvement:.2f}%")

# %%
# Cross-validation summary
for model in models:
    if isinstance(model, XGBoostYieldModel):
        model.model.set_params(early_stopping_rounds=None)

cv_df = cross_validate_all(models, X_train, y_train, cv=cv_folds)
print("\nCross-validation summary:")
print(cv_df.to_string(index=False))
cv_df.to_csv("reports/cross_validation_results.csv", index=False)

# %%
# Figure: R2 comparison
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=comparison_df, x="model", y="r2", ax=ax)
ax.set_title("Model R2 Comparison on Test Set")
ax.set_xlabel("")
ax.set_ylabel("R2")
ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.savefig("reports/figures/03_model_r2_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# %%
# Residual plots for top 3 models
top3_names = comparison_df.head(3)["model"].tolist()
top3_models = [m for m in models if m.name in top3_names]

for model in top3_models:
    out_path = f"reports/figures/03_residuals_{model.name.replace(' ', '_').lower()}.png"
    plot_residuals(model, X_test, y_test, save_path=out_path)
    print(f"Saved residual plot: {out_path}")

# %%
# Feature importances for ensemble models exposing feature_importances
feature_cols = list(X_train.columns)
for model in models:
    if not hasattr(model, "feature_importances"):
        continue

    try:
        importance_dict = model.feature_importances(feature_cols)
    except Exception as exc:
        print(f"Skipping feature importance for {model.name}: {exc}")
        continue

    imp = pd.Series(importance_dict).sort_values(ascending=False).head(20).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    imp.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top Feature Importances — {model.name}")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    out_path = f"reports/figures/03_feature_importance_{model.name.replace(' ', '_').lower()}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved feature importance plot: {out_path}")

# %%
# Save all trained model artifacts
for model in models:
    saved = model.save(settings.MODEL_ARTIFACTS_DIR)
    print(f"Saved model artifact: {saved}")

# %% [markdown]
# ## Reproducibility Notes
# - Notebook logic intentionally follows the executable training pipeline to avoid divergence.
# - Any reported improvements should be interpreted as run-specific unless reproduced on final private datasets.
