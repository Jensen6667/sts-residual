# -*- coding: utf-8 -*-
"""
20_blend_hybrid_lstm.py
Blend Hybrid C correction (epiweek + recent error) with LSTM correction.

final_correction = (1-alpha) * hybrid_correction + alpha * lstm_correction
"""

import os, sys, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from epiweeks import Week

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, DATA_DIR, assign_scale

OUT_DIR = os.path.join(os.path.dirname(__file__), 'correction')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
print("[1/4] Loading data...")
t0 = time.time()

df = pd.read_parquet(os.path.join(DATA_DIR, 'all_forecasts_with_errors.parquet'))
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)

def assign_season(date):
    if date.month >= 10: return f"{date.year}-{date.year+1-2000:02d}"
    elif date.month <= 5: return f"{date.year-1}-{date.year-2000:02d}"
    else: return f"{date.year}-{date.year-2000:02d}"

df['season'] = df['reference_date'].apply(assign_season)
seasons = sorted(df['season'].unique())

ens = df.groupby(['reference_date', 'horizon', 'location', 'season']).agg(
    ensemble_mean=('forecast_median', 'mean'),
    target_value=('target_value', 'first'),
    epiweek=('epiweek', 'first'),
).reset_index()
ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
ens = assign_scale(ens)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']

# Load LSTM
tuned_path = os.path.join(OUT_DIR, 'best_tuned_results.csv')
lstm_df = pd.read_csv(tuned_path)
lstm_df['reference_date'] = pd.to_datetime(lstm_df['reference_date'])
print(f"  LSTM: {len(lstm_df)} rows")

fe = df[df['model'] == 'FluSight-ensemble'].copy()

# ============================================================
# 2. Hybrid C correction (re-compute per LOSO fold)
# ============================================================
def compute_rolling_error(data, lookback):
    h0_data = data[data['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].copy()
    h0_data = h0_data.sort_values(['location', 'reference_date'])
    pieces = []
    for loc, g in h0_data.groupby('location'):
        g = g.set_index('reference_date').sort_index()
        rolled = g['ensemble_error'].rolling(f'{lookback * 7}D', min_periods=1).mean().shift(1)
        rolled_df = rolled.reset_index()
        rolled_df.columns = ['reference_date', 'recent_avg_error']
        rolled_df['location'] = loc
        pieces.append(rolled_df)
    rolled_h0 = pd.concat(pieces, ignore_index=True)
    all_pieces = []
    for h in data['horizon'].unique():
        h_roll = rolled_h0.copy()
        h_roll['horizon'] = h
        all_pieces.append(h_roll)
    return pd.concat(all_pieces, ignore_index=True)

def get_hybrid_correction(ens_data, test_season, h, seasons_list):
    """Compute Hybrid C correction for test_season, horizon h."""
    train_seasons = [s for s in seasons_list if s != test_season]
    train = ens_data[ens_data['season'] != test_season]
    test = ens_data[(ens_data['season'] == test_season) & (ens_data['horizon'] == h)].copy()
    if len(test) == 0:
        return pd.DataFrame()

    ew_avg_rel = train.groupby(['epiweek', 'horizon'])['rel_error'].mean()

    LOOKBACK_CANDIDATES = [1, 2, 3, 4, 6, 8]
    ALPHA_HYB_CANDIDATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    best_alpha_h, best_lb, best_mae = None, None, float('inf')
    for lb in LOOKBACK_CANDIDATES:
        rolling = compute_rolling_error(ens_data, lb)
        for alpha_h in ALPHA_HYB_CANDIDATES:
            inner_maes = []
            for iv in train_seasons:
                iv_data = ens_data[(ens_data['season'] == iv) & (ens_data['horizon'] == h)].copy()
                it_data = ens_data[~ens_data['season'].isin([test_season, iv])]
                ew_rel = it_data.groupby(['epiweek', 'horizon'])['rel_error'].mean()
                iv_data['ew_counter'] = iv_data.apply(
                    lambda r: -ew_rel.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
                iv_data = iv_data.merge(rolling, on=['location', 'horizon', 'reference_date'], how='left')
                iv_data['recent_counter'] = -iv_data['recent_avg_error'].fillna(0)
                iv_data['correction'] = (1-alpha_h)*iv_data['ew_counter'] + alpha_h*iv_data['recent_counter']
                iv_data['corrected'] = (iv_data['ensemble_mean'] + iv_data['correction']).clip(lower=0)
                iv_data['corr_err'] = iv_data['corrected'] - iv_data['target_value']
                inner_maes.append(iv_data.groupby('location')['corr_err'].apply(lambda x: x.abs().mean()).mean())
            avg = np.mean(inner_maes)
            if avg < best_mae:
                best_mae, best_alpha_h, best_lb = avg, alpha_h, lb

    test['ew_counter'] = test.apply(
        lambda r: -ew_avg_rel.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
    rolling = compute_rolling_error(ens_data, best_lb)
    test = test.merge(rolling, on=['location', 'horizon', 'reference_date'], how='left')
    test['recent_counter'] = -test['recent_avg_error'].fillna(0)
    test['hybrid_correction'] = (1-best_alpha_h)*test['ew_counter'] + best_alpha_h*test['recent_counter']
    return test


# ============================================================
# 3. Blend Hybrid C + LSTM with alpha
# ============================================================
print("\n[2/4] Computing Hybrid C + LSTM blend...")

ALPHA_CANDIDATES = np.arange(0, 1.05, 0.05)
all_results = []
best_alphas = {}

for test_season in seasons:
    train_seasons = [s for s in seasons if s != test_season]

    for h in [0, 1, 2, 3]:
        # Get Hybrid C correction
        hybrid_h = get_hybrid_correction(ens, test_season, h, seasons)
        if len(hybrid_h) == 0:
            continue

        # Get LSTM correction
        lstm_h = lstm_df[(lstm_df['season'] == test_season) & (lstm_df['horizon'] == h)][
            ['reference_date', 'location', 'counter_raw']].copy()
        lstm_h.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)

        merged = hybrid_h.merge(lstm_h, on=['reference_date', 'location'], how='inner')
        if len(merged) == 0:
            continue

        # Inner CV to tune alpha
        best_alpha, best_inner_mae = None, float('inf')
        for alpha in ALPHA_CANDIDATES:
            inner_maes = []
            for val_season in train_seasons:
                # Hybrid for val
                hyb_val = get_hybrid_correction(ens, val_season, h, [s for s in seasons if s != test_season])
                if len(hyb_val) == 0:
                    continue
                # LSTM for val
                lstm_val = lstm_df[(lstm_df['season'] == val_season) & (lstm_df['horizon'] == h)][
                    ['reference_date', 'location', 'counter_raw']].copy()
                lstm_val.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)
                val_merged = hyb_val.merge(lstm_val, on=['reference_date', 'location'], how='inner')
                if len(val_merged) == 0:
                    continue

                val_merged['blend'] = (1-alpha)*val_merged['hybrid_correction'] + alpha*val_merged['lstm_correction']
                val_merged['corrected'] = (val_merged['ensemble_mean'] + val_merged['blend']).clip(lower=0)
                val_merged['err'] = val_merged['corrected'] - val_merged['target_value']
                inner_maes.append(val_merged.groupby('location')['err'].apply(lambda x: x.abs().mean()).mean())

            if len(inner_maes) > 0 and np.mean(inner_maes) < best_inner_mae:
                best_inner_mae = np.mean(inner_maes)
                best_alpha = alpha

        if best_alpha is None:
            best_alpha = 0.5

        best_alphas[(test_season, h)] = best_alpha

        merged['blend_correction'] = (1-best_alpha)*merged['hybrid_correction'] + best_alpha*merged['lstm_correction']
        merged['corrected'] = (merged['ensemble_mean'] + merged['blend_correction']).clip(lower=0)
        merged['corrected_error'] = merged['corrected'] - merged['target_value']
        merged['blend_alpha'] = best_alpha
        all_results.append(merged)

    print(f"  {test_season}: done")

blend_df = pd.concat(all_results, ignore_index=True)
blend_df.to_csv(os.path.join(OUT_DIR, 'blend_hybrid_lstm_results.csv'), index=False)
print(f"  Saved blend_hybrid_lstm_results.csv ({len(blend_df)} rows)")

# Print alphas
print(f"\n  Best alphas (0=Hybrid, 1=LSTM):")
for (season, h), alpha in sorted(best_alphas.items()):
    print(f"    {season} h{h}: alpha={alpha:.2f}")


# ============================================================
# 4. Evaluation
# ============================================================
print("\n[3/4] MAE evaluation...")

print(f"\n  {'Horizon':<10s} {'Blend MAE':>10s} {'FE MAE':>10s} {'vs FE':>10s} {'avg alpha':>10s}")
print("  " + "-" * 52)

for h in [0, 1, 2, 3]:
    hd = blend_df[blend_df['horizon'] == h]
    if len(hd) == 0:
        continue
    loc_mae = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()

    fe_h = fe[fe['horizon'] == h]
    fe_matched = fe_h.merge(hd[['reference_date', 'location']].drop_duplicates(),
                             on=['reference_date', 'location'])
    fe_mae = fe_matched.groupby('location')['error'].apply(
        lambda x: x.abs().mean()).mean() if len(fe_matched) > 0 else float('nan')
    imp = (fe_mae - loc_mae) / fe_mae * 100
    avg_alpha = hd['blend_alpha'].mean()

    print(f"  h{h:<9d} {loc_mae:>10.1f} {fe_mae:>10.1f} {imp:>+9.1f}% {avg_alpha:>10.2f}")

# Comparison
print(f"\n  Comparison (vs FluSight-ensemble, WIS):")
print(f"  {'Method':<28s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 60)

prev_path = os.path.join(OUT_DIR, 'wis_summary.csv')
if os.path.exists(prev_path):
    prev = pd.read_csv(prev_path)
    for method in prev['method'].unique():
        vals = []
        for h_i in [0, 1, 2, 3]:
            row = prev[(prev['method'] == method) & (prev['horizon'] == h_i)]
            vals.append(f"{row['wis_imp%'].values[0]:+.1f}%" if len(row) > 0 else "N/A")
        print(f"  {method:<28s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

# Current blend MAE improvement
vals = []
for h_i in [0, 1, 2, 3]:
    hd = blend_df[blend_df['horizon'] == h_i]
    if len(hd) == 0:
        vals.append("N/A")
        continue
    loc_mae = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()
    fe_h = fe[fe['horizon'] == h_i]
    fe_matched = fe_h.merge(hd[['reference_date', 'location']].drop_duplicates(),
                             on=['reference_date', 'location'])
    fe_mae = fe_matched.groupby('location')['error'].apply(lambda x: x.abs().mean()).mean()
    vals.append(f"{(fe_mae - loc_mae)/fe_mae*100:+.1f}%")
print(f"  {'Blend Hybrid+LSTM (MAE)':<28s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")


# ============================================================
# 5. WIS evaluation for Blend
# ============================================================
print("\n[4/4] WIS evaluation for Blend...")

QUANTILE_LEVELS = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
                   0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                   0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
Q_COL_NAMES = [f"q{q}" for q in QUANTILE_LEVELS]

def compute_wis(quantiles, quantile_levels, observed):
    median_idx = np.argmin(np.abs(np.array(quantile_levels) - 0.5))
    ae_median = abs(quantiles[median_idx] - observed)
    alphas_wis, is_scores = [], []
    ql = np.array(quantile_levels)
    for i in range(len(ql)):
        for j in range(i+1, len(ql)):
            alpha_w = round(2 * min(ql[i], 1 - ql[j]), 4)
            if abs(ql[i] - alpha_w/2) < 1e-6 and abs(ql[j] - (1 - alpha_w/2)) < 1e-6:
                lower, upper = quantiles[i], quantiles[j]
                width = upper - lower
                pen_l = (2/alpha_w) * max(0, lower - observed)
                pen_u = (2/alpha_w) * max(0, observed - upper)
                alphas_wis.append(alpha_w)
                is_scores.append(width + pen_l + pen_u)
    if not is_scores:
        return ae_median
    wis = 0.5 * ae_median
    for a, s in zip(alphas_wis, is_scores):
        wis += (a / 2) * s
    return wis / (len(alphas_wis) + 0.5)

def compute_coverage(quantiles, quantile_levels, observed, ci_level=0.95):
    alpha_c = 1 - ci_level
    ql = np.array(quantile_levels)
    li = np.argmin(np.abs(ql - alpha_c/2))
    ui = np.argmin(np.abs(ql - (1 - alpha_c/2)))
    return 1 if quantiles[li] <= observed <= quantiles[ui] else 0

qf_path = os.path.join(DATA_DIR, 'all_quantile_forecasts.parquet')
qf = pd.read_parquet(qf_path)
qf['reference_date'] = pd.to_datetime(qf['reference_date'])
qf['target_end_date'] = pd.to_datetime(qf['target_end_date'])

def assign_season_qf(date):
    if date.month >= 10: return f"{date.year}-{date.year+1-2000:02d}"
    elif date.month <= 5: return f"{date.year-1}-{date.year-2000:02d}"
    else: return f"{date.year}-{date.year-2000:02d}"
qf['season'] = qf['reference_date'].apply(assign_season_qf)

avail_q_cols = [c for c in Q_COL_NAMES if c in qf.columns]
avail_q_levels = [float(c[1:]) for c in avail_q_cols]

blend_corr = blend_df[['reference_date', 'location', 'horizon', 'blend_correction']].copy()
blend_corr.rename(columns={'blend_correction': 'correction'}, inplace=True)

qf_merged = qf.merge(blend_corr, on=['reference_date', 'location', 'horizon'], how='inner')

for qc in avail_q_cols:
    qf_merged[f'{qc}_corrected'] = (qf_merged[qc] + qf_merged['correction']).clip(lower=0)

wis_rows = []
for _, row in qf_merged.iterrows():
    obs = row['target_value']
    q_orig = [row[qc] for qc in avail_q_cols]
    q_corr = [row[f'{qc}_corrected'] for qc in avail_q_cols]
    wis_rows.append({
        'horizon': row['horizon'], 'location': row['location'],
        'season': row['season'],
        'wis_orig': compute_wis(q_orig, avail_q_levels, obs),
        'wis_corr': compute_wis(q_corr, avail_q_levels, obs),
        'cov95_orig': compute_coverage(q_orig, avail_q_levels, obs, 0.95),
        'cov95_corr': compute_coverage(q_corr, avail_q_levels, obs, 0.95),
    })

wis_blend = pd.DataFrame(wis_rows)
wis_blend.to_csv(os.path.join(OUT_DIR, 'blend_hybrid_lstm_wis.csv'), index=False)

print(f"\n  {'Horizon':<8s} {'WIS orig':>10s} {'WIS corr':>10s} {'WIS imp%':>10s} {'Cov95 orig':>12s} {'Cov95 corr':>12s}")
print("  " + "-" * 64)

for h in [0, 1, 2, 3]:
    sub = wis_blend[wis_blend['horizon'] == h]
    if len(sub) == 0:
        continue
    wo = sub.groupby('location')['wis_orig'].mean().mean()
    wc = sub.groupby('location')['wis_corr'].mean().mean()
    wi = (wo - wc) / wo * 100
    co = sub['cov95_orig'].mean() * 100
    cc = sub['cov95_corr'].mean() * 100
    print(f"  h{h:<7d} {wo:>10.1f} {wc:>10.1f} {wi:>+9.1f}% {co:>11.0f}% {cc:>11.0f}%")

# Final comparison
print(f"\n  FINAL COMPARISON (WIS improvement %):")
print(f"  {'Method':<28s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 60)

if os.path.exists(prev_path):
    prev = pd.read_csv(prev_path)
    for method in ['Combined_best']:
        vals = []
        for h_i in [0, 1, 2, 3]:
            row = prev[(prev['method'] == method) & (prev['horizon'] == h_i)]
            vals.append(f"{row['wis_imp%'].values[0]:+.1f}%" if len(row) > 0 else "N/A")
        print(f"  {method:<28s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

vals_b = []
for h_i in [0, 1, 2, 3]:
    sub = wis_blend[wis_blend['horizon'] == h_i]
    wo = sub.groupby('location')['wis_orig'].mean().mean()
    wc = sub.groupby('location')['wis_corr'].mean().mean()
    vals_b.append(f"{(wo-wc)/wo*100:+.1f}%")
print(f"  {'Blend Hybrid+LSTM':<28s} {vals_b[0]:>8s} {vals_b[1]:>8s} {vals_b[2]:>8s} {vals_b[3]:>8s}")

print(f"\n[DONE] {time.time()-t0:.1f}s")
