# -*- coding: utf-8 -*-
"""
27b_old_build_quantiles.py
Build proper ensemble quantile forecasts from component model Bin distributions.

For each component model's Bin distribution:
  1. Build CDF from bin probabilities
  2. Extract quantiles via inverse CDF interpolation

Ensemble quantile = mean of all available models' quantiles at each level.
(Same approach as 15_build_quantile_ensemble.py for hospitalization data)
"""

import os, sys, json, glob, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
from epiweeks import Year

COMP_DIR = os.environ.get("STS_ILI_COMPONENT_DIR", os.path.join(os.environ.get("STS_ILI_ARCHIVE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cdc-flusight-ensemble")), "model-forecasts", "component-models"))
OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')
os.makedirs(OUT_DIR, exist_ok=True)

QUANTILE_LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
                            0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                            0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])

TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}

# Season mapping from EW file names
def parse_ew_filename(fname):
    """Parse EWxx-yyyy-model.csv -> (epiweek, year)"""
    base = os.path.basename(fname)
    parts = base.split('-')
    ew = int(parts[0].replace('EW', ''))
    year = int(parts[1])
    return ew, year

def ew_to_season(ew, year):
    """Map epiweek+year to season string."""
    if ew >= 40:
        return f"{year}/{year+1}"
    elif ew <= 20:
        return f"{year-1}/{year}"
    return None

def ew_to_model_week(ew, year):
    """Convert to continuous model_week (same as point_ests.csv)."""
    if ew >= 40:
        return ew
    else:
        # After new year: add the number of MMWR weeks of the first calendar year (53 in 2014, otherwise 52)
        return ew + Year(year - 1).totalweeks()


def bins_to_quantiles(bin_starts, bin_ends, bin_probs, quantile_levels):
    """
    Convert binned probability distribution to quantile values.
    Uses linear interpolation within bins.
    """
    # Build CDF at bin boundaries
    cdf_vals = np.concatenate([[0], np.cumsum(bin_probs)])
    boundaries = np.concatenate([bin_starts, [bin_ends[-1]]])

    quantiles = np.zeros(len(quantile_levels))
    for i, q in enumerate(quantile_levels):
        # Find bin where CDF crosses q
        idx = np.searchsorted(cdf_vals, q, side='right') - 1
        idx = max(0, min(idx, len(bin_probs) - 1))

        # Linear interpolation within bin
        cdf_low = cdf_vals[idx]
        cdf_high = cdf_vals[idx + 1]
        if cdf_high > cdf_low:
            frac = (q - cdf_low) / (cdf_high - cdf_low)
        else:
            frac = 0.5
        quantiles[i] = boundaries[idx] + frac * (boundaries[idx + 1] - boundaries[idx])

    return quantiles


# ============================================================
# 1. Load config from previous run
# ============================================================
print("[1/4] Loading config...")
t0 = time.time()

with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)

MODELS = config['models']
SEASONS = config['seasons']
LOCATIONS = config['locations']

print(f"  {len(MODELS)} models, {len(SEASONS)} seasons, {len(LOCATIONS)} locations")

# ============================================================
# 2. Extract quantiles from each component model
# ============================================================
print("\n[2/4] Extracting quantiles from component model Bin distributions...")

q_col_names = [f"q{q}" for q in QUANTILE_LEVELS]
all_model_quantiles = []

for model in MODELS:
    model_dir = os.path.join(COMP_DIR, model)
    if not os.path.isdir(model_dir):
        print(f"  WARNING: {model} directory not found, skipping")
        continue

    csv_files = sorted(glob.glob(os.path.join(model_dir, "*.csv")))
    n_extracted = 0

    for fpath in csv_files:
        ew, year = parse_ew_filename(fpath)
        season = ew_to_season(ew, year)
        if season is None or season not in SEASONS:
            continue

        model_week = ew_to_model_week(ew, year)

        try:
            df = pd.read_csv(fpath)
        except Exception:
            continue

        # Column name might be 'Location' or 'location'
        loc_col = 'Location' if 'Location' in df.columns else 'location'
        target_col = 'Target' if 'Target' in df.columns else 'target'
        type_col = 'Type' if 'Type' in df.columns else 'type'
        val_col = 'Value' if 'Value' in df.columns else 'value'
        bin_start_col = 'Bin_start_incl' if 'Bin_start_incl' in df.columns else 'bin_start_incl'
        bin_end_col = 'Bin_end_notincl' if 'Bin_end_notincl' in df.columns else 'bin_end_notincl'

        for target_name, horizon in TARGET_MAP.items():
            for location in LOCATIONS:
                bins = df[(df[loc_col] == location) &
                         (df[target_col] == target_name) &
                         (df[type_col] == 'Bin')].copy()

                if len(bins) == 0:
                    continue

                bins[bin_start_col] = pd.to_numeric(bins[bin_start_col], errors='coerce')
                bins[bin_end_col] = pd.to_numeric(bins[bin_end_col], errors='coerce')
                bins[val_col] = pd.to_numeric(bins[val_col], errors='coerce')
                bins = bins.dropna(subset=[bin_start_col, bin_end_col, val_col])
                bins = bins.sort_values(bin_start_col)

                prob_sum = bins[val_col].sum()
                if prob_sum < 0.9 or prob_sum > 1.1:
                    continue

                # Normalize
                bins[val_col] = bins[val_col] / prob_sum

                qs = bins_to_quantiles(
                    bins[bin_start_col].values,
                    bins[bin_end_col].values,
                    bins[val_col].values,
                    QUANTILE_LEVELS
                )

                row = {
                    'model': model, 'season': season, 'model_week': model_week,
                    'calendar_week': ew, 'location': location, 'horizon': horizon,
                }
                for qi, qname in enumerate(q_col_names):
                    row[qname] = qs[qi]
                all_model_quantiles.append(row)

        n_extracted += 1

    print(f"  {model}: {n_extracted} files processed")

model_q_df = pd.DataFrame(all_model_quantiles)
print(f"\n  Total model-quantile rows: {len(model_q_df):,}")

# ============================================================
# 3. Build ensemble quantiles (mean across models)
# ============================================================
print("\n[3/4] Building ensemble quantiles (mean of model quantiles)...")

group_keys = ['season', 'model_week', 'calendar_week', 'location', 'horizon']
ensemble_q = model_q_df.groupby(group_keys)[q_col_names].mean().reset_index()

# Count models per group
model_counts = model_q_df.groupby(group_keys)['model'].count().reset_index()
model_counts.rename(columns={'model': 'n_models'}, inplace=True)
ensemble_q = ensemble_q.merge(model_counts, on=group_keys)

print(f"  Ensemble quantile rows: {len(ensemble_q):,}")
print(f"  Models per forecast: min={ensemble_q['n_models'].min()}, "
      f"median={ensemble_q['n_models'].median():.0f}, max={ensemble_q['n_models'].max()}")

# ============================================================
# 4. Add target values and save
# ============================================================
print("\n[4/4] Adding target values and saving...")

# Load target values from prepared data
prepared = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
target_lookup = prepared.drop_duplicates(
    subset=['season', 'model_week', 'location', 'horizon']
)[['season', 'model_week', 'location', 'horizon', 'target_value',
   'ensemble_value', 'ensemble_error', 'scale']].copy()

ensemble_q = ensemble_q.merge(target_lookup,
    on=['season', 'model_week', 'location', 'horizon'], how='left')
ensemble_q = ensemble_q.dropna(subset=['target_value'])

print(f"  Final rows with target values: {len(ensemble_q):,}")

# Save
out_path = os.path.join(OUT_DIR, 'ensemble_quantile_forecasts.parquet')
ensemble_q.to_parquet(out_path, index=False)
print(f"  Saved: {out_path}")

# Sanity check: compare q0.5 with ensemble_value (median of points)
print(f"\n  Sanity check: q0.5 (mean of model medians) vs ensemble_value (median of points)")
for h in [0, 1, 2, 3]:
    hd = ensemble_q[ensemble_q['horizon'] == h]
    q50_mean = hd['q0.5'].mean()
    ens_mean = hd['ensemble_value'].mean()
    print(f"    h{h}: q0.5 avg={q50_mean:.3f}, ensemble_value avg={ens_mean:.3f}, diff={q50_mean-ens_mean:.3f}")

print(f"\n[DONE] {time.time()-t0:.1f}s")
