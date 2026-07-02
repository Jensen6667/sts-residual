# -*- coding: utf-8 -*-
"""
46_hospi_vs_flusight_ens.py

Headline question:  does the STS-Residual-corrected forecast (our pop-S
3-way blend applied on top of the equal-weight mean-of-12 ensemble) beat
the CDC's official FluSight-ensemble (uncorrected) in WIS?

Setup (matches the proposed paper framing):
  - "Corrected" forecast = mean-of-12's 23 quantiles SHIFTED by the
    pop-S 3-way blend correction (clipped at 0, monotonised).
  - Comparison baseline = FluSight-ensemble's own 23 quantiles (from its
    raw submissions; one of the 12 inputs but evaluated alone here).
  - Same row set: only (reference_date, horizon, location) cells where
    both a blend correction exists AND FluSight-ensemble submitted.
  - WIS computed identically to 24_wis_blend_gat.py.

Output: per-horizon loc-avg WIS for both, plus improvement %.
"""
import os, sys, time
sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_DIR

BASE = os.path.dirname(__file__)
CORR_DIR = os.path.join(BASE, 'correction')

QUANTILE_LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
                            0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                            0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
Q_COLS = [f'q{q}' for q in QUANTILE_LEVELS]
MEDIAN_IDX = int(np.argmin(np.abs(QUANTILE_LEVELS - 0.5)))


def compute_wis(quantiles, observed):
    ql = QUANTILE_LEVELS
    ae_median = abs(quantiles[MEDIAN_IDX] - observed)
    alphas, is_scores = [], []
    for i in range(len(ql)):
        for j in range(i + 1, len(ql)):
            alpha = round(2 * min(ql[i], 1 - ql[j]), 4)
            if abs(ql[i] - alpha / 2) < 1e-6 and abs(ql[j] - (1 - alpha / 2)) < 1e-6:
                lo, hi = quantiles[i], quantiles[j]
                width = hi - lo
                pen_l = (2 / alpha) * max(0, lo - observed)
                pen_u = (2 / alpha) * max(0, observed - hi)
                alphas.append(alpha)
                is_scores.append(width + pen_l + pen_u)
    if not is_scores:
        return ae_median
    wis = 0.5 * ae_median
    for a, s in zip(alphas, is_scores):
        wis += (a / 2) * s
    return wis / (len(alphas) + 0.5)


def compute_coverage(quantiles, observed, ci):
    a = 1 - ci
    li = int(np.argmin(np.abs(QUANTILE_LEVELS - a / 2)))
    ui = int(np.argmin(np.abs(QUANTILE_LEVELS - (1 - a / 2))))
    return 1 if quantiles[li] <= observed <= quantiles[ui] else 0


# ============================================================
print("[1/4] Loading data...")
t0 = time.time()

# Mean-of-12 ensemble quantiles (already includes target_value)
qf_own = pd.read_parquet(os.path.join(DATA_DIR, 'all_quantile_forecasts.parquet'))
print(f"  mean-of-12 quantiles: {len(qf_own):,} rows")

# FluSight-ensemble's own quantiles
pmq = pd.read_parquet(os.path.join(DATA_DIR, 'per_model_quantiles.parquet'))
qf_fse = pmq[pmq['model'] == 'FluSight-ensemble'].copy()
print(f"  FluSight-ens quantiles: {len(qf_fse):,} rows")
qf_fse = qf_fse.drop(columns=['model'])
# Rename FluSight-ens q cols to avoid collision
qf_fse = qf_fse.rename(columns={c: c + '_fse' for c in Q_COLS})

# pop-S blend correction (per-row)
corr = pd.read_csv(os.path.join(CORR_DIR, 'blend_3way_results_honest.csv'))
assert corr['scale'].nunique() > 0
corr['reference_date'] = pd.to_datetime(corr['reference_date'])
corr['location'] = corr['location'].astype(str).str.zfill(2)
corr = corr[['reference_date', 'horizon', 'location', 'blend_correction']]
print(f"  pop-S blend corrections: {len(corr):,} rows")

# ============================================================
print("\n[2/4] Merging...")

qf_own['reference_date'] = pd.to_datetime(qf_own['reference_date'])
qf_own['location'] = qf_own['location'].astype(str).str.zfill(2)
qf_fse['reference_date'] = pd.to_datetime(qf_fse['reference_date'])
qf_fse['location'] = qf_fse['location'].astype(str).str.zfill(2)

mk = ['reference_date', 'horizon', 'location']
df = qf_own.merge(corr, on=mk, how='inner')
df = df.merge(qf_fse[mk + [c + '_fse' for c in Q_COLS]], on=mk, how='inner')
print(f"  matched rows (in all three sources): {len(df):,}")
print(f"  horizons: {sorted(df['horizon'].unique())}")
print(f"  locations: {df['location'].nunique()}")

# ============================================================
print("\n[3/4] Computing WIS / MAE / coverage for both methods...")

rows = []
for _, r in df.iterrows():
    obs = r['target_value']
    # Corrected mean-of-12: shift + clip + monotone
    own_q = np.array([r[c] for c in Q_COLS], dtype=float)
    corr_q = np.clip(own_q + r['blend_correction'], 0, None)
    for i in range(1, len(corr_q)):
        corr_q[i] = max(corr_q[i], corr_q[i - 1])
    # FluSight-ens own quantiles
    fse_q = np.array([r[c + '_fse'] for c in Q_COLS], dtype=float)
    fse_q = np.clip(fse_q, 0, None)
    for i in range(1, len(fse_q)):
        fse_q[i] = max(fse_q[i], fse_q[i - 1])

    rows.append({
        'horizon': int(r['horizon']),
        'location': r['location'],
        'wis_corr': compute_wis(corr_q, obs),
        'wis_fse':  compute_wis(fse_q, obs),
        'mae_corr': abs(corr_q[MEDIAN_IDX] - obs),
        'mae_fse':  abs(fse_q[MEDIAN_IDX] - obs),
        'cov95_corr': compute_coverage(corr_q, obs, 0.95),
        'cov95_fse':  compute_coverage(fse_q, obs, 0.95),
    })

res = pd.DataFrame(rows)

# ============================================================
print("\n[4/4] Aggregating (location-averaged per horizon)...\n")


def la(d, c):
    return d.groupby('location')[c].mean().mean()


print(f"{'':22}{'h0':>10}{'h1':>10}{'h2':>10}{'h3':>10}")
print('-' * 62)

# Absolute WIS
for label, col_corr, col_fse in [('WIS', 'wis_corr', 'wis_fse'),
                                  ('MAE', 'mae_corr', 'mae_fse')]:
    fse_vals, corr_vals = [], []
    for h in range(4):
        hd = res[res['horizon'] == h]
        fse_vals.append(la(hd, col_corr.replace('_corr', '_fse')))
        corr_vals.append(la(hd, col_corr))
    print(f"{label + ' FluSight-ens':22}" + ''.join(f'{v:>10.2f}' for v in fse_vals))
    print(f"{label + ' Corrected':22}" + ''.join(f'{v:>10.2f}' for v in corr_vals))
    imp = [(f - c) / f * 100 for f, c in zip(fse_vals, corr_vals)]
    print(f"{label + ' improvement %':22}" + ''.join(f'{v:>+9.1f}%' for v in imp))
    print()

# Coverage
print(f"{'cov95 FluSight-ens':22}" + ''.join(
    f'{la(res[res.horizon==h], "cov95_fse")*100:>9.0f}%' for h in range(4)))
print(f"{'cov95 Corrected':22}" + ''.join(
    f'{la(res[res.horizon==h], "cov95_corr")*100:>9.0f}%' for h in range(4)))

out_path = os.path.join(CORR_DIR, 'RESULT_hospi_corrected_vs_flusight_ens.csv')
res.to_csv(out_path, index=False)
print(f"\n[DONE] {time.time()-t0:.1f}s   saved {out_path}")
