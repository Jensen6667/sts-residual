# -*- coding: utf-8 -*-
"""
27_old_data_prep.py
Prepare old FluSight data (2010-2017) for out-of-sample validation.

Source: github.com/FluSightNetwork/cdc-flusight-ensemble (first-papers branch)
Data:   scores/point_ests.csv
        21 component models, 7 seasons, 11 locations (US National + 10 HHS Regions)
        Target: wILI % (weighted influenza-like illness percentage)

Maps "1-4 wk ahead" -> horizon 0-3.
Builds ensemble (median of 21 models), computes errors and cross-model features.
"""

import os, sys, json
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np

# ============================================================
# Paths
# ============================================================
OLD_DATA_DIR = os.path.join(os.environ.get("STS_ILI_ARCHIVE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cdc-flusight-ensemble")), "scores")
OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
print("[1/4] Loading old FluSight data...")
raw = pd.read_csv(os.path.join(OLD_DATA_DIR, 'point_ests.csv'))
print(f"  Raw: {len(raw):,} rows, {raw['model_name'].nunique()} models")

# Filter to week-ahead targets only
TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}
df = raw[raw['Target'].isin(TARGET_MAP.keys())].copy()
df['horizon'] = df['Target'].map(TARGET_MAP)

# Rename columns
df.rename(columns={
    'model_name': 'model',
    'Calendar.Week': 'calendar_week',
    'Model.Week': 'model_week',
    'Season': 'season',
    'Location': 'location',
    'Value': 'forecast_value',
}, inplace=True)

# Drop rows with NaN obs_value (no ground truth)
n_before = len(df)
df = df.dropna(subset=['obs_value'])
print(f"  Dropped {n_before - len(df)} rows with NaN obs_value")

# Target epiweek: use calendar_week of the forecast as seasonal feature
# (1-4 week offset is small relative to seasonal cycle)
df['epiweek'] = df['calendar_week'].astype(int)

MODELS = sorted(df['model'].unique())
SEASONS = sorted(df['season'].unique())
LOCATIONS = sorted(df['location'].unique())

print(f"  Filtered: {len(df):,} rows")
print(f"  Seasons ({len(SEASONS)}): {SEASONS}")
print(f"  Models ({len(MODELS)}): {MODELS[:5]}...{MODELS[-2:]}")
print(f"  Locations ({len(LOCATIONS)}): {LOCATIONS}")

# ============================================================
# 2. Build ensemble (median of all component models)
# ============================================================
print("\n[2/4] Building ensemble...")

ens = df.groupby(['season', 'model_week', 'calendar_week', 'epiweek',
                   'location', 'horizon', 'Year']).agg(
    ensemble_value=('forecast_value', 'median'),
    target_value=('obs_value', 'first'),
    n_models=('model', 'count'),
).reset_index()
ens['ensemble_error'] = ens['ensemble_value'] - ens['target_value']

# Scale S: normalization for relative errors.  Controlled by env var
# STS_SCALE_MODE so the leak-sensitivity rerun is non-destructive.
#   'full'                  -> per-(location,season) full-season mean of wILI% (first version of the manuscript)
#   'none' (default, paper) -> S = 1: train directly on raw wILI%-point errors.
#                              wILI is already a population-weighted rate, so
#                              cross-region magnitude varies only ~3x and no
#                              normalization is needed -- and S=1 is exogenous
#                              to the evaluation season (zero data leakage).
SCALE_MODE = os.environ.get('STS_SCALE_MODE', 'none').lower()
print(f"  STS_SCALE_MODE = {SCALE_MODE}")
if SCALE_MODE == 'none':
    ens['scale'] = 1.0
else:
    loc_season_scale = ens.groupby(['location', 'season'])['target_value'].mean().clip(lower=0.1)
    ens['scale'] = ens.apply(
        lambda r: loc_season_scale.get((r['location'], r['season']), 0.1), axis=1)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']

print(f"  Ensemble rows: {len(ens):,}")
print(f"  Per-season counts:")
for s in SEASONS:
    sub = ens[ens['season'] == s]
    print(f"    {s}: {len(sub):>5d} rows, model_week {sub['model_week'].min()}-{sub['model_week'].max()}, "
          f"n_models range: {sub['n_models'].min()}-{sub['n_models'].max()}")

# ============================================================
# 3. Build cross-model features
# ============================================================
print("\n[3/4] Building cross-model features...")

# Pivot individual model errors
model_errors = df.pivot_table(
    index=['season', 'model_week', 'location', 'horizon'],
    columns='model', values='err', aggfunc='first'
).reset_index()

merged = ens.merge(model_errors, on=['season', 'model_week', 'location', 'horizon'], how='left')

# Normalize model errors by scale
for m in MODELS:
    merged[f'{m}_rel'] = merged[m] / merged['scale']
    merged[f'{m}_rel'] = merged[f'{m}_rel'].fillna(0)

# Seasonal features
merged['ew_sin'] = np.sin(2 * np.pi * merged['epiweek'] / 52)
merged['ew_cos'] = np.cos(2 * np.pi * merged['epiweek'] / 52)

FEATURE_COLS = [f'{m}_rel' for m in MODELS] + ['rel_error', 'ew_sin', 'ew_cos']
print(f"  Features: {len(FEATURE_COLS)} ({len(MODELS)} model errors + rel_error + ew_sin/cos)")
print(f"  Merged rows: {len(merged):,}")

# Check NaNs in features
nan_counts = merged[FEATURE_COLS].isna().sum()
if nan_counts.sum() > 0:
    print(f"  WARNING: {nan_counts.sum()} NaN values in features, filling with 0")
    merged[FEATURE_COLS] = merged[FEATURE_COLS].fillna(0)

# ============================================================
# 4. Save
# ============================================================
print("\n[4/4] Saving...")

merged.to_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'), index=False)
print(f"  Saved old_flusight_prepared.parquet ({len(merged):,} rows)")

# Save config
config = {
    'models': MODELS,
    'seasons': SEASONS,
    'locations': LOCATIONS,
    'feature_cols': FEATURE_COLS,
    'horizons': [0, 1, 2, 3],
    'n_features': len(FEATURE_COLS),
    'target_unit': 'wILI %',
    'source': 'FluSightNetwork/cdc-flusight-ensemble (first-papers branch)',
}
with open(os.path.join(OUT_DIR, 'old_config.json'), 'w') as f:
    json.dump(config, f, indent=2)
print(f"  Saved old_config.json")

# ============================================================
# Summary
# ============================================================
print(f"\n{'='*60}")
print(f"  OLD FLUSIGHT DATA SUMMARY")
print(f"{'='*60}")
print(f"  Seasons: {len(SEASONS)} ({SEASONS[0]} to {SEASONS[-1]})")
print(f"  Models:  {len(MODELS)} component models")
print(f"  Locations: {len(LOCATIONS)} (US National + 10 HHS Regions)")
print(f"  Horizons: 0-3 (1-4 wk ahead)")
print(f"  Ensemble: median of {len(MODELS)} models")
print(f"  Evaluation: 7-fold LOSO")

print(f"\n  Ensemble MAE by horizon (loc-avg):")
for h in [0, 1, 2, 3]:
    hd = ens[ens['horizon'] == h]
    loc_mae = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
    print(f"    h{h} ({h+1} wk ahead): {loc_mae:.3f} wILI%")

print(f"\n  Ensemble MAE by season (all horizons, loc-avg):")
for s in SEASONS:
    sub = ens[ens['season'] == s]
    loc_mae = sub.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
    print(f"    {s}: {loc_mae:.3f} wILI%")

print("\n[DONE]")
