# Notebook 02 — Preprocessing & Feature Engineering

# %% [markdown]
# # 02 — Preprocessing and Feature Engineering (Methodology-Aligned)
#
# **Purpose**
# - Run the repository's canonical preprocessing pipeline exactly as implemented.
# - Validate engineering outputs against the methodology (GDD, SMI, rolling/lag features, irrigation/fertilizer terms).
#
# **Inputs**
# - Preferred: raw CSVs in configured raw directories.
# - Fallback: deterministic demo raw inputs when `DEMO_MODE=true`.
#
# **Outputs / Artifacts**
# - `data/processed/X_train.csv`
# - `data/processed/X_test.csv`
# - `data/processed/y_train.csv`
# - `data/processed/y_test.csv`
# - `models/artifacts/normalizer.pkl`

# %%
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import settings
from src.preprocessing.pipeline import load_raw_inputs_or_demo, run_preprocessing

sns.set_theme(style="whitegrid", palette="muted")
Path("reports/figures").mkdir(parents=True, exist_ok=True)

# %%
# Load raw inputs (or deterministic demo fallback)
weather_df, soil_df, crop_df = load_raw_inputs_or_demo()

print(f"Raw weather shape: {weather_df.shape}")
print(f"Raw soil shape:    {soil_df.shape}")
print(f"Raw crop shape:    {crop_df.shape}")

# %%
# Run canonical preprocessing pipeline
X_train, X_test, y_train, y_test = run_preprocessing(
    weather_df=weather_df,
    soil_df=soil_df,
    crop_df=crop_df,
    test_size=0.20,
    random_state=42,
)

print("\nProcessed output shapes:")
print(f"  X_train: {X_train.shape}")
print(f"  X_test:  {X_test.shape}")
print(f"  y_train: {len(y_train)}")
print(f"  y_test:  {len(y_test)}")

# %%
# Verify expected output artifacts exist
processed_dir = Path(settings.PROCESSED_DATA_DIR)
expected = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
for name in expected:
    path = processed_dir / name
    print(f"{name:<12} exists={path.exists()}  path={path}")

normalizer_path = Path(settings.MODEL_ARTIFACTS_DIR) / "normalizer.pkl"
print(f"normalizer.pkl exists={normalizer_path.exists()}  path={normalizer_path}")

# %%
# Feature sanity checks against methodology claims
required_feature_signals = [
    "num__gdd",
    "num__cumulative_gdd",
    "num__soil_moisture_index",
    "num__fertilizer_efficiency",
    "num__is_irrigated",
]

present = [c for c in required_feature_signals if c in X_train.columns]
missing = [c for c in required_feature_signals if c not in X_train.columns]

print("\nExpected engineered feature signals present:")
print(present)
print("Missing (may be absent if source columns unavailable in current run):")
print(missing)

# %%
# Null-rate check on normalized feature matrix
null_rate = X_train.isnull().mean().sort_values(ascending=False)
print("\nTop 10 null rates in X_train (post-pipeline):")
print((null_rate.head(10) * 100).round(2).to_string())

# %%
# Target distribution and split diagnostics
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(y_train, bins=25, ax=axes[0], color="steelblue")
axes[0].set_title("Training Target Distribution")
axes[0].set_xlabel("Yield (kg/ha)")

sns.histplot(y_test, bins=25, ax=axes[1], color="darkorange")
axes[1].set_title("Test Target Distribution")
axes[1].set_xlabel("Yield (kg/ha)")

plt.tight_layout()
plt.savefig("reports/figures/02_target_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# %% [markdown]
# ## Reproducibility Notes
# - This notebook intentionally delegates all transformation logic to `src.preprocessing.pipeline.run_preprocessing` to avoid notebook-code drift.
# - If real raw data is unavailable, deterministic demo data is used and outputs are clearly non-final.
