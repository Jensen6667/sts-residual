"""
Step 1: Build error matrices for each horizon (h0-h3).
- Load median forecasts from 20 chosen models
- Load target (ground truth) hospital admissions
- Compute error = median_forecast - ground_truth
- Standardize per model (z-score)
- Save raw error and standardized error matrices
"""

import os
import glob
import pandas as pd
import numpy as np

# === Config (paths come from config.py / environment variables; see data/README.md) ===
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODELS as CHOSEN_MODELS, RAW_OUT, TARGET_FILE, DATA_DIR as OUT_DIR

HORIZONS = [0, 1, 2, 3]

# === Load target data ===
print("Loading target data...")
target = pd.read_csv(TARGET_FILE)
target["date"] = pd.to_datetime(target["date"])
target["location"] = target["location"].astype(str).str.zfill(2)
# Build lookup: (date, location) -> value
target_lookup = target.set_index(["date", "location"])["value"].to_dict()
print(f"  Target data: {len(target)} rows, dates {target['date'].min()} to {target['date'].max()}")

# === Extract median forecasts ===
print("\nExtracting median forecasts...")
all_forecasts = []

for model in CHOSEN_MODELS:
    model_dir = os.path.join(RAW_OUT, model)
    csv_files = sorted(glob.glob(os.path.join(model_dir, "*.csv")))
    
    for fpath in csv_files:
        try:
            df = pd.read_csv(fpath)
        except Exception as e:
            print(f"  WARNING: Failed to read {fpath}: {e}")
            continue
        
        # Filter: target = "wk inc flu hosp", output_type_id = "0.5" (median)
        df["output_type_id"] = df["output_type_id"].astype(str).str.strip()
        median_rows = df[
            (df["target"] == "wk inc flu hosp") &
            (df["output_type"] == "quantile") &
            (df["output_type_id"] == "0.5")
        ].copy()
        
        if len(median_rows) == 0:
            # Try "median" output_type
            median_rows = df[
                (df["target"] == "wk inc flu hosp") &
                (df["output_type"] == "median")
            ].copy()
        
        if len(median_rows) == 0:
            continue
        
        median_rows["model"] = model
        median_rows["reference_date"] = pd.to_datetime(median_rows["reference_date"])
        median_rows["target_end_date"] = pd.to_datetime(median_rows["target_end_date"])
        median_rows["location"] = median_rows["location"].astype(str).str.zfill(2)
        median_rows["value"] = pd.to_numeric(median_rows["value"], errors="coerce")
        median_rows["horizon"] = pd.to_numeric(median_rows["horizon"], errors="coerce").astype(int)
        
        all_forecasts.append(median_rows[["model", "reference_date", "horizon", "target_end_date", "location", "value"]])

forecasts = pd.concat(all_forecasts, ignore_index=True)
forecasts.rename(columns={"value": "forecast_median"}, inplace=True)
print(f"  Total median forecast rows: {len(forecasts)}")
print(f"  Models: {forecasts['model'].nunique()}")
print(f"  Locations: {forecasts['location'].nunique()}")
print(f"  Reference dates: {forecasts['reference_date'].nunique()}")

# === Merge with target to compute errors ===
print("\nComputing errors...")
forecasts["target_value"] = forecasts.apply(
    lambda row: target_lookup.get((row["target_end_date"], row["location"]), np.nan),
    axis=1
)

# Drop rows where target is missing
n_before = len(forecasts)
forecasts = forecasts.dropna(subset=["target_value", "forecast_median"])
print(f"  Dropped {n_before - len(forecasts)} rows with missing target/forecast")

# Compute error
forecasts["error"] = forecasts["forecast_median"] - forecasts["target_value"]

# === Build and save error matrices per horizon and location ===
print("\nBuilding error matrices...")

for h in HORIZONS:
    hdf = forecasts[forecasts["horizon"] == h].copy()
    
    # -- US-level --
    us_df = hdf[hdf["location"] == "US"].copy()
    
    # Pivot: rows=model, columns=reference_date, values=error
    error_pivot = us_df.pivot_table(
        index="model", columns="reference_date", values="error", aggfunc="first"
    )
    
    # Sort columns by date
    error_pivot = error_pivot.reindex(sorted(error_pivot.columns), axis=1)
    
    # Save raw error matrix
    error_pivot.to_csv(os.path.join(OUT_DIR, f"us_h{h}_raw_error.csv"))
    
    # Standardize per model (z-score along time axis)
    # Only standardize using non-NaN values
    means = error_pivot.mean(axis=1)
    stds = error_pivot.std(axis=1)
    std_pivot = error_pivot.sub(means, axis=0).div(stds, axis=0)
    std_pivot.to_csv(os.path.join(OUT_DIR, f"us_h{h}_std_error.csv"))
    
    # Report coverage
    n_models = error_pivot.shape[0]
    n_dates = error_pivot.shape[1]
    n_complete = error_pivot.dropna().shape[0]
    pct_missing = error_pivot.isna().sum().sum() / (n_models * n_dates) * 100
    print(f"  h{h} US: {n_models} models x {n_dates} dates, {pct_missing:.1f}% missing, {n_complete} models with full data")

    # -- State-level (all locations except US) --
    state_df = hdf[hdf["location"] != "US"].copy()
    
    # For each state, build a (model x date) error matrix
    for loc in sorted(state_df["location"].unique()):
        loc_df = state_df[state_df["location"] == loc]
        loc_pivot = loc_df.pivot_table(
            index="model", columns="reference_date", values="error", aggfunc="first"
        )
        loc_pivot = loc_pivot.reindex(sorted(loc_pivot.columns), axis=1)
        
        # Save raw error
        loc_path = os.path.join(OUT_DIR, "states")
        os.makedirs(loc_path, exist_ok=True)
        loc_pivot.to_csv(os.path.join(loc_path, f"state_{loc}_h{h}_raw_error.csv"))

# Also save the full forecast+error dataframe for later use
forecasts.to_parquet(os.path.join(OUT_DIR, "all_forecasts_with_errors.parquet"), index=False)

print("\nDone! Files saved to:", OUT_DIR)
