# -*- coding: utf-8 -*-
"""
39_subset_mc_wis.py
Compute WIS for the subset-MC experiments by REUSING the correction values
already saved in correction/subset_mc/raw/mc*.parquet.

Pipeline per MC iter x season x horizon:
  1. Look up which 5 subset models were drawn (sampling_log.csv)
  2. Build subset quantile ensemble = MEAN across those 5 models' quantiles
     (this matches how correction was trained - subset_mean point forecast)
  3. Apply Blend correction (shift: q_i + correction, clip lower=0)
  4. Compute WIS vs target, compare to:
       - subset ensemble (uncorrected)
       - FluSight-ensemble (all 12 models' quantile mean) - our existing baseline

NOTE: No shrink this run - just shift. Keeps the evaluation simple and comparable
      across MC iters. Adding shrink would require per-MC LOSO inner-CV.

Output: correction/subset_mc/summary/subset_mc_wis_summary.csv
"""
import os, sys, time, glob
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_DIR

OUT = os.path.join(os.path.dirname(__file__), 'correction', 'subset_mc')
RAW = os.path.join(OUT, 'raw')
SUM = os.path.join(OUT, 'summary')
LOG = os.path.join(OUT, 'logs')
os.makedirs(SUM, exist_ok=True)

QL = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
      0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
      0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
QC = [f'q{q}' for q in QL]

# ---------- WIS / coverage (vectorized-ish on arrays per row) ----------
def wis_one(q, y):
    """q: array length 23, y: scalar."""
    median_idx = QL.index(0.5)
    ae = abs(q[median_idx] - y)
    ws, alphas = [], []
    for i in range(len(QL)):
        for j in range(i + 1, len(QL)):
            alpha = round(2 * min(QL[i], 1 - QL[j]), 4)
            if abs(QL[i] - alpha/2) < 1e-6 and abs(QL[j] - (1 - alpha/2)) < 1e-6:
                lo, hi = q[i], q[j]
                is_score = (hi - lo) + (2/alpha)*max(0, lo - y) + (2/alpha)*max(0, y - hi)
                ws.append(is_score); alphas.append(alpha)
    if not ws:
        return ae
    wis = 0.5 * ae + sum(a/2 * w for a, w in zip(alphas, ws))
    return wis / (len(alphas) + 0.5)

def cov_one(q, y, level=0.95):
    a = 1 - level
    lo_idx = np.argmin(np.abs(np.array(QL) - a/2))
    hi_idx = np.argmin(np.abs(np.array(QL) - (1 - a/2)))
    return 1 if q[lo_idx] <= y <= q[hi_idx] else 0

# ---------- Load ----------
print("[1/4] Load per-model quantiles + sampling log...")
t0 = time.time()
pm = pd.read_parquet(os.path.join(DATA_DIR, 'per_model_quantiles.parquet'))
pm['reference_date'] = pd.to_datetime(pm['reference_date'])
print(f"  per_model_quantiles: {len(pm):,} rows, {pm['model'].nunique()} models")

sampling = pd.read_csv(os.path.join(LOG, 'sampling_log.csv'))
print(f"  sampling log: {len(sampling)} MC iters")

# Load mc01 sampling from pilot result if missing (the pilot was run before sampling_log started)
if 1 not in sampling['mc_iter'].values:
    # mc01 used: CMU-TimeSeries, UMass-flusion, UM-DeepOutbreak, CEPH-Rtrend_fluH, UVAFluX-Ensemble
    mc01 = {'mc_iter': 1,
            'subset': 'CMU-TimeSeries;UMass-flusion;UM-DeepOutbreak;CEPH-Rtrend_fluH;UVAFluX-Ensemble',
            'fixed': 'CMU-TimeSeries;UMass-flusion',
            'random': 'UM-DeepOutbreak;CEPH-Rtrend_fluH;UVAFluX-Ensemble'}
    sampling = pd.concat([pd.DataFrame([mc01]), sampling], ignore_index=True)
    sampling = sampling.sort_values('mc_iter').reset_index(drop=True)
    print(f"  filled in mc01 record from pilot")

# Precompute FluSight-ensemble quantiles (mean of all 12 models' quantiles) - same recipe as script 15
print("  precompute FluSight-ensemble quantiles...")
fe_q = pm.groupby(['reference_date', 'horizon', 'target_end_date', 'location'])[QC].mean().reset_index()
fe_q_idx = fe_q.set_index(['reference_date', 'horizon', 'location'])[QC]

# ---------- Main loop ----------
print("\n[2/4] Compute WIS per MC iter...")
results = []
mc_files = sorted(glob.glob(os.path.join(RAW, 'mc*.parquet')))
for mf in mc_files:
    mc_iter = int(os.path.basename(mf).replace('mc', '').replace('.parquet', ''))
    row = sampling[sampling['mc_iter'] == mc_iter]
    if len(row) == 0:
        print(f"  mc={mc_iter}: no sampling record, skipping"); continue
    subset_models = row.iloc[0]['subset'].split(';')
    print(f"  mc={mc_iter}: subset={subset_models}")
    t_mc = time.time()

    # Subset quantile ensemble = mean of subset models' quantiles
    sub_pm = pm[pm['model'].isin(subset_models)]
    sub_q = sub_pm.groupby(['reference_date', 'horizon', 'target_end_date', 'location'])[QC].mean().reset_index()
    sub_q_idx = sub_q.set_index(['reference_date', 'horizon', 'location'])[QC]

    # Load corrections
    corr = pd.read_parquet(mf)
    corr['reference_date'] = pd.to_datetime(corr['reference_date'])

    for _, r in corr.iterrows():
        key = (r['reference_date'], r['horizon'], r['location'])
        if key not in sub_q_idx.index or key not in fe_q_idx.index:
            continue
        y = r['target']
        q_sub = sub_q_idx.loc[key].values
        q_fe = fe_q_idx.loc[key].values
        # Correction values (raw point-forecast deltas; applied as quantile shift)
        blend_corr = r['blend_pred'] - r['subset_mean_pred']  # = blend_correction
        hyb_corr   = r['h_pred'] - r['subset_mean_pred']
        lstm_corr  = r['l_pred'] - r['subset_mean_pred']
        gat_corr   = r['g_pred'] - r['subset_mean_pred']

        # Corrected subset quantiles (shift + clip)
        q_blend = np.clip(q_sub + blend_corr, 0, None)
        q_hyb   = np.clip(q_sub + hyb_corr,   0, None)
        q_lstm  = np.clip(q_sub + lstm_corr,  0, None)
        q_gat   = np.clip(q_sub + gat_corr,   0, None)

        results.append({
            'mc_iter': mc_iter, 'test_season': r['test_season'], 'horizon': int(r['horizon']),
            'reference_date': r['reference_date'], 'location': r['location'], 'target': y,
            'wis_subset':       wis_one(q_sub, y),
            'wis_fe':           wis_one(q_fe, y),
            'wis_h':            wis_one(q_hyb, y),
            'wis_l':            wis_one(q_lstm, y),
            'wis_g':            wis_one(q_gat, y),
            'wis_blend':        wis_one(q_blend, y),
            'cov95_subset':     cov_one(q_sub, y, 0.95),
            'cov95_fe':         cov_one(q_fe, y, 0.95),
            'cov95_blend':      cov_one(q_blend, y, 0.95),
        })

    print(f"    mc={mc_iter} done ({time.time()-t_mc:.0f}s, {len(results)} cum rows)")

wis_df = pd.DataFrame(results)
raw_wis_path = os.path.join(SUM, 'subset_mc_wis_raw.csv')
wis_df.to_csv(raw_wis_path, index=False)
print(f"\nSaved raw WIS: {raw_wis_path} ({len(wis_df):,} rows)")

# ---------- Aggregate ----------
print("\n[3/4] Aggregate...")
# Per (mc, season, horizon): location-mean WIS
agg = wis_df.groupby(['mc_iter','test_season','horizon']).agg(
    wis_subset=('wis_subset', 'mean'),
    wis_fe=('wis_fe', 'mean'),
    wis_h=('wis_h', 'mean'),
    wis_l=('wis_l', 'mean'),
    wis_g=('wis_g', 'mean'),
    wis_blend=('wis_blend', 'mean'),
    cov95_subset=('cov95_subset', 'mean'),
    cov95_fe=('cov95_fe', 'mean'),
    cov95_blend=('cov95_blend', 'mean'),
).reset_index()

# relative improvements
for col in ['wis_fe','wis_h','wis_l','wis_g','wis_blend']:
    agg[f'{col[4:]}_imp_vs_subset'] = (agg['wis_subset'] - agg[col]) / agg['wis_subset'] * 100
for col in ['wis_h','wis_l','wis_g','wis_blend']:
    agg[f'{col[4:]}_imp_vs_fe'] = (agg['wis_fe'] - agg[col]) / agg['wis_fe'] * 100

agg.to_csv(os.path.join(SUM, 'subset_mc_wis_summary.csv'), index=False)
print(f"Saved summary: {os.path.join(SUM, 'subset_mc_wis_summary.csv')}")

# Horizon-level aggregation
h_agg = agg.groupby('horizon').agg(
    blend_imp_vs_subset_mean=('blend_imp_vs_subset', 'mean'),
    blend_imp_vs_subset_std=('blend_imp_vs_subset', 'std'),
    blend_imp_vs_fe_mean=('blend_imp_vs_fe', 'mean'),
    blend_imp_vs_fe_std=('blend_imp_vs_fe', 'std'),
    h_imp_vs_subset_mean=('h_imp_vs_subset', 'mean'),
    l_imp_vs_subset_mean=('l_imp_vs_subset', 'mean'),
    g_imp_vs_subset_mean=('g_imp_vs_subset', 'mean'),
    cov95_subset_mean=('cov95_subset', 'mean'),
    cov95_fe_mean=('cov95_fe', 'mean'),
    cov95_blend_mean=('cov95_blend', 'mean'),
).round(2)

print("\n=== Horizon-level WIS (mean across MC x seasons) ===")
print(h_agg.to_string())

# Win rate
for h in [0, 1, 2, 3]:
    hd = agg[agg['horizon'] == h]
    ws = (hd['wis_blend'] < hd['wis_subset']).mean() * 100
    wf = (hd['wis_blend'] < hd['wis_fe']).mean() * 100
    print(f"  h{h} Blend win rate: vs subset {ws:.0f}%, vs FE {wf:.0f}%")

print(f"\n[DONE] {time.time()-t0:.0f}s")
