# Notebook 05 — Results Analysis & Paper Figures
# Final synthesis: model results, scenario comparisons, publication-ready figures.

# %% [markdown]
# # 05 — Results Analysis & Paper Figures
#
# Produces all results, tables, and figures for the research paper:
#
#   - Summary statistics of the dataset (1,500+ agricultural datasets)
#   - Final model comparison (25% improvement over baseline claim)
#   - Scenario analysis (rainfed vs. irrigated, by crop type)
#   - Publication-ready figures saved to `reports/figures/`
#
# **Prerequisites:** Notebooks 01–03 must be run first.

# %% [code]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.2)
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Dataset Summary Table (for paper)

# %% [code]
# TODO: fill with actual dataset statistics
dataset_summary = pd.DataFrame({
    "Data Source":     ["Weather Stations (NOAA)", "Soil Sensors", "Farm Records (USDA NASS)"],
    "Records":         ["TODO", "TODO", "TODO"],   # e.g., "1,250,000"
    "Date Range":      ["2010–2023", "2010–2023", "2010–2023"],
    "Geographic Scope":["Minnesota, Iowa, Illinois", "TODO", "TODO"],
    "Features":        ["TODO", "TODO", "TODO"],
})
print(dataset_summary.to_markdown(index=False))
dataset_summary.to_csv("reports/dataset_summary.csv", index=False)

# %% [markdown]
# ## 2. Final Model Comparison Table

# %% [code]
comparison_df = pd.read_csv("reports/model_comparison.csv")
display(comparison_df)

# Baseline MAE to compute percentage improvement
# TODO: replace with actual baseline value from prior literature or naive model
BASELINE_MAE = None   # e.g., 1200.0

if BASELINE_MAE and "mae" in comparison_df.columns:
    best_mae = comparison_df["mae"].min()
    improvement = (BASELINE_MAE - best_mae) / BASELINE_MAE * 100
    print(f"\nBaseline MAE:   {BASELINE_MAE:.1f} kg/ha")
    print(f"Best model MAE: {best_mae:.1f} kg/ha")
    print(f"Improvement:    {improvement:.1f}%")

# %% [code]
# ---- Figure: RMSE comparison bar chart ------------------------- #
fig, ax = plt.subplots(figsize=(10, 5))
colors = sns.color_palette("muted", len(comparison_df))
bars = ax.bar(comparison_df["model"], comparison_df["rmse"], color=colors)
ax.set_title("Root Mean Squared Error by Model (Test Set)")
ax.set_ylabel("RMSE (kg/ha)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=30)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.tight_layout()
plt.savefig("reports/figures/05_rmse_comparison.png", dpi=200)
plt.show()

# %% [markdown]
# ## 3. Scenario Analysis — Rainfed vs. Irrigated

# %% [code]
crop_df = pd.read_csv("data/raw/crop_performance/crop_records_consolidated.csv")

if "irrigation_method" in crop_df.columns and "yield_kg_per_ha" in crop_df.columns:
    crop_df["irrigated"] = crop_df["irrigation_method"].str.lower().ne("rainfed").astype(int)

    scenario_stats = (
        crop_df.groupby(["crop_type", "irrigated"])["yield_kg_per_ha"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    scenario_stats.columns = ["crop_type", "irrigated", "mean_yield", "std_yield", "n"]
    scenario_stats["irrigated"] = scenario_stats["irrigated"].map({0: "Rainfed", 1: "Irrigated"})
    display(scenario_stats)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=scenario_stats,
        x="crop_type", y="mean_yield", hue="irrigated",
        ax=ax, capsize=0.1,
    )
    ax.set_title("Mean Yield by Crop Type and Irrigation Strategy")
    ax.set_ylabel("Mean Yield (kg/ha)")
    ax.set_xlabel("Crop Type")
    plt.tight_layout()
    plt.savefig("reports/figures/05_yield_by_scenario.png", dpi=200)
    plt.show()

# %% [markdown]
# ## 4. Feature Importance — XGBoost (publication figure)

# %% [code]
import joblib
from pathlib import Path

xgb_path = next(Path("models/artifacts").glob("*XGBoost*.pkl"), None)
if xgb_path:
    model = joblib.load(xgb_path)
    X_test = pd.read_csv("data/processed/X_test.csv")
    if hasattr(model, "feature_importances"):
        importances = model.feature_importances(X_test.columns.tolist())
        top15 = importances.nlargest(15).sort_values()

        fig, ax = plt.subplots(figsize=(8, 7))
        top15.plot.barh(ax=ax, color="steelblue")
        ax.set_title("Top 15 Feature Importances — XGBoost")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig("reports/figures/05_xgboost_feature_importance.png", dpi=200)
        plt.show()
else:
    print("XGBoost model artifact not found. Run notebook 03 first.")

# %% [markdown]
# ## 5. Predicted vs. Actual (scatter, publication figure)

# %% [code]
if xgb_path:
    y_test = pd.read_csv("data/processed/y_test.csv").squeeze()
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_pred = model.predict(X_test)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, label="Predictions")
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Yield (kg/ha)")
    ax.set_ylabel("Predicted Yield (kg/ha)")
    ax.set_title("Predicted vs. Actual — XGBoost")
    ax.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/05_predicted_vs_actual.png", dpi=200)
    plt.show()

# %% [code]
print("\n=== All results figures saved to reports/figures/ ===")
