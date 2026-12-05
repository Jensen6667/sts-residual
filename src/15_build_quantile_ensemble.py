# -*- coding: utf-8 -*-
"""
15_build_quantile_ensemble.py
Build ensemble quantile forecasts from all 12 models' raw submissions.

For each (reference_date, horizon, location, quantile_level):
  ensemble_quantile = mean of all available models' quantile predictions

Output: all_quantile_forecasts.parquet
  Columns: reference_date, horizon, location, target_end_date, target_value,
           q0.01, q0.025, ..., q0.975, q0.99 (23 quantile columns)
"""

import os, sys, glob, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, TARGET_MODELS, TARGET_POOL, DATA_DIR, RAW_OUT, TARGET_FILE

QUANTILE_LEVELS = [
    '0.01', '0.025', '0.05', '0.1', '0.15', '0.2', '0.25',
    '0.3', '0.35', '0.4', '0.45', '0.5', '0.55', '0.6', '0.65',
    '0.7', '0.75', '0.8', '0.85', '0.9', '0.95', '0.975', '0.99'
]

print("[1/3] Loading target data...")
t0 = time.time()
target = pd.read_csv(TARGET_FILE)
target["date"] = pd.to_datetime(target["date"])
target["location"] = target["location"].astype(str).str.zfill(2)
target_lookup = target.set_index(["date", "location"])["value"].to_dict()

print("[2/3] Extracting all quantile forecasts...")
all_rows = []

for model in MODELS:
    model_dir = os.path.join(RAW_OUT, model)
    csv_files = sorted(glob.glob(os.path.join(model_dir, "*.csv")))
    n_files = 0

    for fpath in csv_files:
        try:
            df = pd.read_csv(fpath)
        except Exception:
            continue

        df["output_type_id"] = df["output_type_id"].astype(str).str.strip()
        qrows = df[
            (df["target"] == "wk inc flu hosp") &
            (df["output_type"] == "quantile") &
            (df["output_type_id"].isin(QUANTILE_LEVELS))
        ].copy()

        if len(qrows) == 0:
            continue

        qrows["model"] = model
        qrows["reference_date"] = pd.to_datetime(qrows["reference_date"])
        qrows["target_end_date"] = pd.to_datetime(qrows["target_end_date"])
        qrows["location"] = qrows["location"].astype(str).str.zfill(2)
        qrows["value"] = pd.to_numeric(qrows["value"], errors="coerce")
        qrows["horizon"] = pd.to_numeric(qrows["horizon"], errors="coerce").astype(int)

        all_rows.append(qrows[["model", "reference_date", "horizon", "target_end_date",
                               "location", "output_type_id", "value"]])
        n_files += 1

    print(f"  {model}: {n_files} files")

print("  Concatenating...")
raw = pd.concat(all_rows, ignore_index=True)
print(f"  Total quantile rows: {len(raw):,}")

# Pivot: one row per (model, reference_date, horizon, location), columns = quantiles
print("  Pivoting to wide format...")
wide = raw.pivot_table(
    index=["model", "reference_date", "horizon", "target_end_date", "location"],
    columns="output_type_id",
    values="value",
    aggfunc="first"
).reset_index()

# Rename quantile columns
q_cols = {}
for q in QUANTILE_LEVELS:
    if q in wide.columns:
        q_cols[q] = f"q{q}"
wide.rename(columns=q_cols, inplace=True)
q_col_names = [f"q{q}" for q in QUANTILE_LEVELS if q in q_cols]

# Compute ensemble mean for each quantile
print(f"[3/3] Computing ensemble quantile averages over {TARGET_POOL} = {len(TARGET_MODELS)} models...")
wide = wide[wide["model"].isin(TARGET_MODELS)]
ensemble = wide.groupby(
    ["reference_date", "horizon", "target_end_date", "location"]
)[q_col_names].mean().reset_index()

# Add target values
ensemble["target_value"] = ensemble.apply(
    lambda r: target_lookup.get((r["target_end_date"], r["location"]), np.nan),
    axis=1
)
ensemble = ensemble.dropna(subset=["target_value"])

# Filter horizons 0-3
ensemble = ensemble[ensemble["horizon"].isin([0, 1, 2, 3])].copy()

# Save
out_path = os.path.join(DATA_DIR, "all_quantile_forecasts.parquet")
ensemble.to_parquet(out_path, index=False)
print(f"\n  Saved: {out_path}")
print(f"  Shape: {ensemble.shape}")
print(f"  Dates: {ensemble['reference_date'].min()} to {ensemble['reference_date'].max()}")
print(f"  Locations: {ensemble['location'].nunique()}")
print(f"  Quantile columns: {q_col_names}")

# Quick sanity check: median should match ensemble mean from script 01
median_check = ensemble.groupby("horizon")["q0.5"].mean()
print(f"\n  Median check (ensemble avg of q0.5):")
for h in [0, 1, 2, 3]:
    print(f"    h{h}: {median_check.get(h, 'N/A'):.1f}")

print(f"\n[DONE] {time.time()-t0:.1f}s")
