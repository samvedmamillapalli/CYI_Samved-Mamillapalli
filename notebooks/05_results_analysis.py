# Notebook 05 — Results Analysis & Paper Figures

# %% [markdown]
# # 05 — Results Analysis and Paper Figures
#
# **Purpose**
# - Assemble notebook-friendly tables and figures tied to report sections.
# - Avoid fabricated "final paper" values; compute only from available run artifacts.
#
# **Inputs**
# - `reports/model_comparison.csv` and `reports/cross_validation_results.csv` (from Notebook 03)
# - Raw crop/weather/soil inputs (real or demo fallback)
# - Model artifacts under `models/artifacts/`
#
# **Outputs / Artifacts**
# - `reports/dataset_summary.csv`
# - `reports/results_summary_for_paper.csv`
# - `reports/figures/05_rmse_comparison.png`
# - `reports/figures/05_yield_by_scenario.png`
# - `reports/figures/05_xgboost_feature_importance.png`
# - `reports/figures/05_predicted_vs_actual.png`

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

from config import settings
from src.models.base_model import BaseYieldModel
from src.preprocessing.pipeline import load_raw_inputs_or_demo

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
Path("reports/figures").mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(parents=True, exist_ok=True)

# %%
# Dataset summary table aligned to available data (no fabricated counts)
weather_df, soil_df, crop_df = load_raw_inputs_or_demo()

weather_ts = pd.to_datetime(weather_df.get("timestamp"), errors="coerce") if "timestamp" in weather_df.columns else pd.Series(dtype="datetime64[ns]")
soil_ts = pd.to_datetime(soil_df.get("timestamp"), errors="coerce") if "timestamp" in soil_df.columns else pd.Series(dtype="datetime64[ns]")

dataset_summary = pd.DataFrame(
    [
        {
            "data_source": "Weather",
            "rows": len(weather_df),
            "features": weather_df.shape[1],
            "year_min": int(weather_ts.min().year) if len(weather_ts.dropna()) else pd.NA,
            "year_max": int(weather_ts.max().year) if len(weather_ts.dropna()) else pd.NA,
            "states_present": pd.NA,
        },
        {
            "data_source": "Soil",
            "rows": len(soil_df),
            "features": soil_df.shape[1],
            "year_min": int(soil_ts.min().year) if len(soil_ts.dropna()) else pd.NA,
            "year_max": int(soil_ts.max().year) if len(soil_ts.dropna()) else pd.NA,
            "states_present": pd.NA,
        },
        {
            "data_source": "Crop",
            "rows": len(crop_df),
            "features": crop_df.shape[1],
            "year_min": pd.to_numeric(crop_df.get("growing_season"), errors="coerce").min(),
            "year_max": pd.to_numeric(crop_df.get("growing_season"), errors="coerce").max(),
            "states_present": ", ".join(sorted(map(str, crop_df.get("state_code", pd.Series(dtype=object)).dropna().unique())))
            if "state_code" in crop_df.columns
            else pd.NA,
        },
    ]
)

print("Dataset summary table:")
print(dataset_summary.to_string(index=False))
dataset_summary.to_csv("reports/dataset_summary.csv", index=False)

# %%
# Load model evaluation outputs
comparison_path = Path("reports/model_comparison.csv")
cv_path = Path("reports/cross_validation_results.csv")

if not comparison_path.exists():
    raise FileNotFoundError("Missing reports/model_comparison.csv. Run Notebook 03 first.")

comparison_df = pd.read_csv(comparison_path)
cv_df = pd.read_csv(cv_path) if cv_path.exists() else pd.DataFrame()

print("\nModel comparison:")
print(comparison_df.to_string(index=False))

if not cv_df.empty:
    print("\nCross-validation summary:")
    print(cv_df.to_string(index=False))

# Compute run-specific improvement relative to OLS baseline (no hardcoded final claim)
ols_row = comparison_df.loc[comparison_df["model"] == "OLS Linear Regression"]
best_row = comparison_df.iloc[0]
if not ols_row.empty:
    ols_mae = float(ols_row["mae"].iloc[0])
    best_mae = float(best_row["mae"])
    improvement_pct = ((ols_mae - best_mae) / ols_mae * 100) if ols_mae else 0.0
else:
    improvement_pct = pd.NA

paper_summary = pd.DataFrame(
    [
        {
            "best_model": best_row["model"],
            "best_mae": best_row["mae"],
            "best_rmse": best_row["rmse"],
            "best_r2": best_row["r2"],
            "improvement_vs_ols_mae_pct": improvement_pct,
            "note": "Run-specific estimate; final manuscript numbers should be populated from controlled final run.",
        }
    ]
)
paper_summary.to_csv("reports/results_summary_for_paper.csv", index=False)
print("\nResults summary for paper:")
print(paper_summary.to_string(index=False))

# %%
# Figure: RMSE comparison
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=comparison_df, x="model", y="rmse", ax=ax)
ax.set_title("RMSE by Model (Test Set)")
ax.set_ylabel("RMSE (kg/ha)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.savefig("reports/figures/05_rmse_comparison.png", dpi=200, bbox_inches="tight")
plt.close()

# %%
# Scenario analysis: rainfed vs irrigated by crop type
if {"irrigation_method", "yield_kg_per_ha", "crop_type"}.issubset(crop_df.columns):
    scenario_df = crop_df.copy()
    scenario_df["irrigated"] = scenario_df["irrigation_method"].astype(str).str.lower().ne("rainfed")
    scenario_df["irrigated"] = scenario_df["irrigated"].map({False: "Rainfed", True: "Irrigated"})

    stats = scenario_df.groupby(["crop_type", "irrigated"], as_index=False).agg(
        mean_yield=("yield_kg_per_ha", "mean"),
        std_yield=("yield_kg_per_ha", "std"),
        n=("yield_kg_per_ha", "count"),
    )
    print("\nScenario summary:")
    print(stats.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=stats, x="crop_type", y="mean_yield", hue="irrigated", ax=ax)
    ax.set_title("Mean Yield by Crop Type and Irrigation")
    ax.set_xlabel("Crop Type")
    ax.set_ylabel("Mean Yield (kg/ha)")
    plt.tight_layout()
    plt.savefig("reports/figures/05_yield_by_scenario.png", dpi=200, bbox_inches="tight")
    plt.close()
else:
    print("Scenario analysis skipped: required crop columns are missing.")

# %%
# Feature importance and predicted-vs-actual for XGBoost artifact
xgb_artifact = Path(settings.MODEL_ARTIFACTS_DIR) / "xgboost.pkl"
X_test_path = Path(settings.PROCESSED_DATA_DIR) / "X_test.csv"
y_test_path = Path(settings.PROCESSED_DATA_DIR) / "y_test.csv"

if xgb_artifact.exists() and X_test_path.exists() and y_test_path.exists():
    xgb_model = BaseYieldModel.load(xgb_artifact)
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).iloc[:, 0]

    if hasattr(xgb_model, "feature_importances"):
        imp_dict = xgb_model.feature_importances(X_test.columns.tolist())
        imp = pd.Series(imp_dict).sort_values(ascending=False).head(15).sort_values()

        fig, ax = plt.subplots(figsize=(8, 6.5))
        imp.plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title("Top 15 Feature Importances — XGBoost")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig("reports/figures/05_xgboost_feature_importance.png", dpi=200, bbox_inches="tight")
        plt.close()

    y_pred = xgb_model.predict(X_test)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.45, s=16)
    mn, mx = min(float(y_test.min()), float(y_pred.min())), max(float(y_test.max()), float(y_pred.max()))
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5)
    ax.set_title("Predicted vs Actual — XGBoost")
    ax.set_xlabel("Actual Yield (kg/ha)")
    ax.set_ylabel("Predicted Yield (kg/ha)")
    plt.tight_layout()
    plt.savefig("reports/figures/05_predicted_vs_actual.png", dpi=200, bbox_inches="tight")
    plt.close()
else:
    print("XGBoost analysis skipped: required artifact or processed files missing. Run Notebook 03 first.")

# %% [markdown]
# ## Notes for Manuscript Alignment
# - The README claim (e.g., 25% improvement) should be validated against a final controlled run, not assumed from demo/fallback outputs.
# - Any manuscript table values not produced by these artifacts must be marked as "to be populated from actual run/report".
