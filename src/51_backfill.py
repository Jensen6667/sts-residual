# -*- coding: utf-8 -*-
"""S9 Backfill robustness - re-evaluate STS-Residual on first-released wILI.

The main paper trains and evaluates STS-Residual using finalised
(retrospectively revised) wILI%. Here we test whether the framework's
gains hold up when the EVALUATION truth is replaced with each week's
first-released wILI (i.e., the unrevised value a real-time forecaster
would have at evaluation time).

The component-model forecasts and the saved STS-Residual corrections
are unchanged; only the target wILI used for MAE/WIS computation
swaps between final-revised and first-released.

Data source for first-released wILI:
    cdc-flusight-ensemble/writing/comparison/data/lagged_truth.rds
    (Ray & Reich Lab; covers 7 retro seasons x 11 ILI locations.)

Output: report/backfill_results.csv  + appended to SI_additions.
"""
import os
import numpy as np
import pandas as pd
import pyreadr

BASE = os.path.dirname(__file__)
OUT = os.path.join(BASE, 'report')

QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
               0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
               0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QCOLS = [f'q{q}' for q in QL]
MED = 11   # index of 0.5
PAIRS = [(i, 22 - i) for i in range(11)]


def wis_row(q, y):
    """Weighted Interval Score for a single observation."""
    ae = abs(q[MED] - y)
    w = 0.5 * ae
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo, hi = q[i], q[j]
        w += (a / 2) * ((hi - lo) + (2 / a) * max(0, lo - y) +
                        (2 / a) * max(0, y - hi))
    return w / (len(PAIRS) + 0.5)


# -- 1) Load lagged truth ----------------------------------------------
print('[1/5] Loading lagged_truth.rds...')
rds = pyreadr.read_r(os.environ.get(
    "STS_ILI_LAGGED_TRUTH",
    os.path.join(os.path.dirname(__file__), "..", "data", "cdc-flusight-ensemble",
                 "writing", "comparison", "data", "lagged_truth.rds")))
lt = list(rds.values())[0].rename(columns={
    'Season': 'season', 'Location': 'location',
    'first-observed-wili': 'first_wili',
    'final-observed-wili': 'final_wili',
})
lt['epiweek'] = lt['epiweek'].astype(int)
print(f"  {len(lt):,} rows; seasons={sorted(lt['season'].unique())}")

# -- 2) Load STS-Residual corrected predictions ------------------------
print('[2/5] Loading STS-Residual corrections (blend_3way.csv)...')
ili = pd.read_csv(os.path.join(BASE, 'old_flusight', 'blend_3way.csv'))
print(f"  {len(ili):,} rows; cols={ili.columns.tolist()[:8]}...")

# -- 3) Load CW base ensemble quantiles + apply correction -------------
print('[3/5] Loading CW quantiles + applying shift correction...')
cw = pd.read_parquet(os.path.join(BASE, 'old_flusight',
                                  'cdc_cw_quantiles.parquet'))
keep = ['season', 'model_week', 'location', 'horizon'] + QCOLS
cw = cw[keep].drop_duplicates(['season', 'model_week', 'location', 'horizon'])
df = ili.merge(cw, on=['season', 'model_week', 'location', 'horizon'],
               how='inner')
# Corrected quantiles = original quantiles + scalar blend_correction, clip >=0
for q in QCOLS:
    df[q + '_corr'] = (df[q] + df['blend_correction']).clip(lower=0)
print(f"  merged {len(df):,} rows")

# -- 4) Align target week with lagged-truth via offset = 1 -------------
print('[4/5] Aligning forecast row -> target epiweek...')
df['target_ew_raw'] = df['model_week'] + df['horizon'] + 1
df['target_ew'] = df['target_ew_raw'].apply(
    lambda x: x if x <= 53 else x - 52)
df = df.merge(lt[['season', 'location', 'epiweek', 'first_wili', 'final_wili']],
              left_on=['season', 'location', 'target_ew'],
              right_on=['season', 'location', 'epiweek'], how='inner')
print(f"  merged {len(df):,} rows with lagged truth")

# Drop rows where first_wili is missing
df = df.dropna(subset=['first_wili', 'final_wili'])
print(f"  {len(df):,} non-missing rows")

# -- 5) Evaluate WIS / MAE under both truth definitions ---------------
print('[5/5] Evaluating MAE / WIS under final-revised vs first-released truth...')
print('  computing WIS row-by-row (this takes a minute)...')
Q_orig = df[QCOLS].values.astype(float)
Q_corr = df[[c + '_corr' for c in QCOLS]].values.astype(float)
y_final = df['final_wili'].values.astype(float)
y_first = df['first_wili'].values.astype(float)

# Vectorise WIS
def wis_vec(Q, y):
    ae = np.abs(Q[:, MED] - y)
    w = 0.5 * ae
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo = Q[:, i]; hi = Q[:, j]
        w = w + (a / 2) * ((hi - lo)
                          + (2 / a) * np.maximum(0, lo - y)
                          + (2 / a) * np.maximum(0, y - hi))
    return w / (len(PAIRS) + 0.5)


df['wis_orig_final']  = wis_vec(Q_orig, y_final)
df['wis_corr_final']  = wis_vec(Q_corr, y_final)
df['wis_orig_first']  = wis_vec(Q_orig, y_first)
df['wis_corr_first']  = wis_vec(Q_corr, y_first)
df['mae_orig_final']  = np.abs(Q_orig[:, MED] - y_final)
df['mae_corr_final']  = np.abs(Q_corr[:, MED] - y_final)
df['mae_orig_first']  = np.abs(Q_orig[:, MED] - y_first)
df['mae_corr_first']  = np.abs(Q_corr[:, MED] - y_first)

# Per-horizon summary (pooled across 7 seasons x 11 locations)
g = df.groupby('horizon').agg(
    wis_orig_final=('wis_orig_final', 'mean'),
    wis_corr_final=('wis_corr_final', 'mean'),
    wis_orig_first=('wis_orig_first', 'mean'),
    wis_corr_first=('wis_corr_first', 'mean'),
    mae_orig_final=('mae_orig_final', 'mean'),
    mae_corr_final=('mae_corr_final', 'mean'),
    mae_orig_first=('mae_orig_first', 'mean'),
    mae_corr_first=('mae_corr_first', 'mean'),
).reset_index()
g['wis_imp_final%'] = (1 - g['wis_corr_final'] / g['wis_orig_final']) * 100
g['wis_imp_first%'] = (1 - g['wis_corr_first'] / g['wis_orig_first']) * 100
g['mae_imp_final%'] = (1 - g['mae_corr_final'] / g['mae_orig_final']) * 100
g['mae_imp_first%'] = (1 - g['mae_corr_first'] / g['mae_orig_first']) * 100
g['wis_delta%']     = g['wis_imp_first%'] - g['wis_imp_final%']
g['mae_delta%']     = g['mae_imp_first%'] - g['mae_imp_final%']

print()
print('=== Per-horizon: final-revised vs first-released truth ===')
print(g[['horizon', 'wis_imp_final%', 'wis_imp_first%', 'wis_delta%',
        'mae_imp_final%', 'mae_imp_first%', 'mae_delta%']].round(2).to_string(index=False))
print()

g.to_csv(os.path.join(OUT, 'backfill_results.csv'), index=False)
print('Saved', os.path.join(OUT, 'backfill_results.csv'))

# Also stash per-row values for the SI figure
df[['season', 'location', 'horizon', 'target_ew',
    'first_wili', 'final_wili',
    'wis_orig_final', 'wis_corr_final',
    'wis_orig_first', 'wis_corr_first',
    'mae_orig_final', 'mae_corr_final',
    'mae_orig_first', 'mae_corr_first']].to_csv(
    os.path.join(OUT, 'backfill_rowlevel.csv'), index=False)
print('Saved', os.path.join(OUT, 'backfill_rowlevel.csv'))
