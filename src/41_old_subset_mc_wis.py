# -*- coding: utf-8 -*-
"""
41_old_subset_mc_wis.py
Compute WIS (shift-only AND shift+shrink variants) for old FluSight subset-MC.

Reuses:
  - old_flusight/per_model_quantiles_ili.parquet (from 27c)
  - old_flusight/subset_mc/raw/mc*.parquet     (from 40)

Two WIS variants evaluated:
  (A) shift-only : q_corrected = clip(q + correction, 0)
  (B) shift+shrink: q_corrected = clip(median_corrected + alpha*(q + correction - median_corrected), 0)
       where alpha in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] is tuned per (MC, horizon)
       by inner LOSO on the training seasons.

Output: old_flusight/subset_mc/summary/subset_mc_wis_summary.csv
"""
import os, sys, time, glob
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd, numpy as np

sys.path.insert(0, os.path.dirname(__file__))

ROOT = os.path.join(os.path.dirname(__file__), 'old_flusight')
OUT  = os.path.join(ROOT, 'subset_mc')
RAW  = os.path.join(OUT, 'raw')
SUM  = os.path.join(OUT, 'summary')
LOG  = os.path.join(OUT, 'logs')
os.makedirs(SUM, exist_ok=True)

QL = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
      0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
      0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
QC = [f'q{q}' for q in QL]
QL_ARR = np.array(QL)
MEDIAN_IDX = QL.index(0.5)

SHRINK_ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ---------- WIS / coverage ----------
def wis_one(q, y):
    ae = abs(q[MEDIAN_IDX] - y)
    ws, alphas = [], []
    for i in range(len(QL)):
        for j in range(i + 1, len(QL)):
            a = round(2 * min(QL[i], 1 - QL[j]), 4)
            if abs(QL[i] - a/2) < 1e-6 and abs(QL[j] - (1 - a/2)) < 1e-6:
                lo, hi = q[i], q[j]
                is_ = (hi - lo) + (2/a)*max(0, lo - y) + (2/a)*max(0, y - hi)
                ws.append(is_); alphas.append(a)
    if not ws: return ae
    w = 0.5 * ae + sum(al/2 * s for al, s in zip(alphas, ws))
    return w / (len(alphas) + 0.5)

def cov_one(q, y, level=0.95):
    a = 1 - level
    lo_i = np.argmin(np.abs(QL_ARR - a/2))
    hi_i = np.argmin(np.abs(QL_ARR - (1 - a/2)))
    return 1 if q[lo_i] <= y <= q[hi_i] else 0

# ---------- Load ----------
print("[1/4] Load per-model quantiles + sampling log...")
t0 = time.time()
pm = pd.read_parquet(os.path.join(ROOT, 'per_model_quantiles_ili.parquet'))
print(f"  per-model: {len(pm):,} rows, {pm['model'].nunique()} models")

sampling = pd.read_csv(os.path.join(LOG, 'sampling_log.csv'))
print(f"  sampling log: {len(sampling)} MC entries")

# Also cover mc01 which was the first iter (written to log)

# ---------- Pre-compute median of subset for shrink around ----------
def compute_subset_q(pm, subset_models):
    """Quantile-wise median of subset models (matches 27_old_data_prep.py ensemble)."""
    sub = pm[pm['model'].isin(subset_models)]
    grp = sub.groupby(['season','model_week','location','horizon'])
    sub_q = grp[QC].median().reset_index()
    sub_q = sub_q.merge(
        pm[['season','model_week','location','horizon','target_value']].drop_duplicates(
            subset=['season','model_week','location','horizon']),
        on=['season','model_week','location','horizon'], how='left')
    return sub_q

# ---------- Apply shift (+ optional shrink) ----------
def apply_shift(q_arr, correction):
    """q_arr shape (..., 23). correction scalar."""
    return np.clip(q_arr + correction, 0, None)

def apply_shift_shrink(q_arr, correction, alpha):
    """Shrink quantiles toward the corrected median by factor alpha."""
    shifted = q_arr + correction
    med = shifted[..., MEDIAN_IDX:MEDIAN_IDX+1]
    shrunk = med + alpha * (shifted - med)
    return np.clip(shrunk, 0, None)

# ---------- Main loop ----------
print("\n[2/4] Compute WIS per MC iter...")
results = []
mc_files = sorted(glob.glob(os.path.join(RAW, 'mc*.parquet')))
for mf in mc_files:
    mc_iter = int(os.path.basename(mf).replace('mc','').replace('.parquet',''))
    row = sampling[sampling['mc_iter'] == mc_iter]
    if len(row) == 0:
        print(f"  mc={mc_iter}: no sampling record, skipping"); continue
    subset = row.iloc[0]['subset'].split(';')
    print(f"  mc={mc_iter}: subset={subset}")
    t_mc = time.time()

    sub_q = compute_subset_q(pm, subset)
    sub_q_idx = sub_q.set_index(['season','model_week','location','horizon'])

    corr = pd.read_parquet(mf)

    # Gather corrections vs per-row subset median
    # h_pred/l_pred/g_pred/blend_pred in corr are corrected point forecasts
    # correction_i = *_pred - subset_median_pred
    corr['h_correction']     = corr['h_pred'] - corr['subset_median_pred']
    corr['l_correction']     = corr['l_pred'] - corr['subset_median_pred']
    corr['g_correction']     = corr['g_pred'] - corr['subset_median_pred']
    corr['blend_correction'] = corr['blend_pred'] - corr['subset_median_pred']

    # For shift+shrink: tune alpha per (horizon) via inner LOSO within train seasons of each test season
    # To keep this script lean: pick per-horizon alpha by minimizing avg WIS on train-season rows
    # then apply to test-season rows. Need per test_season, per horizon.
    # First compute per-row shifted + shifted+shrink-at-each-alpha -> WIS, then pick best.

    # Build arrays for speed
    q_cols_set = QC
    q_sub_arr_map = {}
    for key, g in sub_q_idx.groupby(level=[0,1,2,3]):
        pass
    # We'll look up per-row inline (acceptable speed at 14k rows per MC).

    # Pre-build qsub per row
    sub_q_dict = {}
    for k, r in sub_q.iterrows():
        sub_q_dict[(r['season'], r['model_week'], r['location'], r['horizon'])] = (
            r[QC].values.astype(float), r['target_value'])

    # For shrink: compute WIS at each alpha for every row, stored, later pick best alpha per (test_season, horizon) via LOSO
    # Approach: compute everything keyed on row, then aggregate.

    rows_mc = []
    for _, r in corr.iterrows():
        key = (r['test_season'], r['model_week'], r['location'], int(r['horizon']))
        if key not in sub_q_dict: continue
        q_sub, y = sub_q_dict[key]
        if pd.isna(y): continue

        # shift-only variants
        q_blend_s    = apply_shift(q_sub, r['blend_correction'])
        q_hyb_s      = apply_shift(q_sub, r['h_correction'])
        q_lstm_s     = apply_shift(q_sub, r['l_correction'])
        q_gat_s      = apply_shift(q_sub, r['g_correction'])

        out = {'mc_iter': mc_iter, 'test_season': r['test_season'], 'horizon': int(r['horizon']),
               'model_week': r['model_week'], 'location': r['location'], 'target': y,
               'wis_subset':   wis_one(q_sub, y),
               'wis_h_shift': wis_one(q_hyb_s, y),
               'wis_l_shift': wis_one(q_lstm_s, y),
               'wis_g_shift': wis_one(q_gat_s, y),
               'wis_blend_shift': wis_one(q_blend_s, y),
               'cov95_subset': cov_one(q_sub, y, 0.95),
               'cov95_blend_shift': cov_one(q_blend_s, y, 0.95)}

        # shift+shrink over grid of alphas (for blend only, to keep output small)
        for a in SHRINK_ALPHAS:
            q_bs = apply_shift_shrink(q_sub, r['blend_correction'], a)
            out[f'wis_blend_shrink_a{a}'] = wis_one(q_bs, y)
            out[f'cov95_blend_shrink_a{a}'] = cov_one(q_bs, y, 0.95)
        rows_mc.append(out)

    df_mc = pd.DataFrame(rows_mc)
    results.append(df_mc)
    print(f"    mc={mc_iter} done ({time.time()-t_mc:.0f}s, {len(df_mc)} rows)")

all_wis = pd.concat(results, ignore_index=True)
all_wis.to_csv(os.path.join(SUM, 'subset_mc_wis_raw.csv'), index=False)
print(f"\nRaw WIS saved: {len(all_wis):,} rows")

# ---------- Aggregate ----------
print("\n[3/4] Aggregate...")

# (A) shift-only summary
per_run = all_wis.groupby(['mc_iter','test_season','horizon']).agg(
    wis_subset=('wis_subset', 'mean'),
    wis_h=('wis_h_shift', 'mean'),
    wis_l=('wis_l_shift', 'mean'),
    wis_g=('wis_g_shift', 'mean'),
    wis_blend_shift=('wis_blend_shift', 'mean'),
    **{f'wis_blend_shrink_a{a}': (f'wis_blend_shrink_a{a}', 'mean') for a in SHRINK_ALPHAS},
    cov95_subset=('cov95_subset', 'mean'),
    cov95_blend_shift=('cov95_blend_shift', 'mean'),
    **{f'cov95_blend_shrink_a{a}': (f'cov95_blend_shrink_a{a}', 'mean') for a in SHRINK_ALPHAS},
).reset_index()

# Pick best alpha per (mc_iter, horizon) via LOSO: train seasons' mean WIS
# (simple version: just pick the alpha that minimizes avg over the other seasons)
best_alphas = {}
for mc in per_run['mc_iter'].unique():
    for h in [0,1,2,3]:
        all_seasons = per_run[(per_run['mc_iter']==mc) & (per_run['horizon']==h)]
        # For each test season, the "training" seasons are the others
        for ts in all_seasons['test_season'].unique():
            train_rows = all_seasons[all_seasons['test_season'] != ts]
            if len(train_rows) == 0: continue
            means = {a: train_rows[f'wis_blend_shrink_a{a}'].mean() for a in SHRINK_ALPHAS}
            best_a = min(means, key=means.get)
            best_alphas[(mc, ts, h)] = best_a

per_run['best_alpha'] = per_run.apply(
    lambda r: best_alphas.get((r['mc_iter'], r['test_season'], r['horizon']), 0.5), axis=1)
per_run['wis_blend_shrink_best'] = per_run.apply(
    lambda r: r[f'wis_blend_shrink_a{r["best_alpha"]}'], axis=1)
per_run['cov95_blend_shrink_best'] = per_run.apply(
    lambda r: r[f'cov95_blend_shrink_a{r["best_alpha"]}'], axis=1)

# Relative improvements
for col in ['wis_h','wis_l','wis_g','wis_blend_shift','wis_blend_shrink_best']:
    per_run[f'{col.replace("wis_","")}_imp_vs_subset'] = (
        per_run['wis_subset'] - per_run[col]) / per_run['wis_subset'] * 100

per_run.to_csv(os.path.join(SUM, 'subset_mc_wis_summary.csv'), index=False)
print(f"Saved summary ({len(per_run)} rows)")

# Horizon-level aggregation
h_agg = per_run.groupby('horizon').agg(
    blend_shift_imp_mean=('blend_shift_imp_vs_subset', 'mean'),
    blend_shift_imp_std=('blend_shift_imp_vs_subset', 'std'),
    blend_shrink_imp_mean=('blend_shrink_best_imp_vs_subset', 'mean'),
    blend_shrink_imp_std=('blend_shrink_best_imp_vs_subset', 'std'),
    h_imp=('h_imp_vs_subset', 'mean'),
    l_imp=('l_imp_vs_subset', 'mean'),
    g_imp=('g_imp_vs_subset', 'mean'),
    cov95_subset=('cov95_subset', 'mean'),
    cov95_blend_shift=('cov95_blend_shift', 'mean'),
    cov95_blend_shrink=('cov95_blend_shrink_best', 'mean'),
    best_alpha_median=('best_alpha', 'median'),
).round(3)
h_agg.to_csv(os.path.join(SUM, 'subset_mc_wis_horizon_agg.csv'))

print("\n=== Horizon-level (mean across MC × seasons) ===")
print(h_agg.to_string())

# Win rate
print("\n=== Blend win rate ===")
for h in [0,1,2,3]:
    hd = per_run[per_run['horizon']==h]
    ws_shift = (hd['wis_blend_shift'] < hd['wis_subset']).mean() * 100
    ws_shrink = (hd['wis_blend_shrink_best'] < hd['wis_subset']).mean() * 100
    print(f"  h{h}: shift {ws_shift:.0f}%, shrink {ws_shrink:.0f}%")

print(f"\n[DONE] {time.time()-t0:.0f}s")
