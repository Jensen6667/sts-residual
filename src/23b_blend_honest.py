# -*- coding: utf-8 -*-
"""
23_blend_with_gat.py
Blend three correction sources: Hybrid C, LSTM tuned, and GAT.

Tests multiple blend strategies:
  A. Blend (Hybrid + GAT): like script 20 but replacing LSTM with GAT
  B. Blend (LSTM + GAT): combine temporal-only and spatial models
  C. Blend (Hybrid + LSTM + GAT): three-way blend with 2 alphas

All use inner CV within LOSO to tune blend weights.

Kept for the control run of Table S13 (GAT architecture selected as in the first version); every other result uses
23c_blend_cv.py, which gives the same numbers in a fraction of the time. The blend written here is the blend of the raw
components: the safeguard of the paper (each component clipped to one scale unit) is applied by the scoring scripts.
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
from config import MODELS, TARGET_MODELS, TARGET_POOL, DATA_DIR, assign_scale

OUT_DIR = os.path.join(os.path.dirname(__file__), 'correction')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load data
# ============================================================
print("[1/5] Loading data...")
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

print(f"  [target pool] {TARGET_POOL}: base = mean of {len(TARGET_MODELS)} models")
ens = df[df['model'].isin(TARGET_MODELS)].groupby(['reference_date', 'horizon', 'location', 'season']).agg(
    ensemble_mean=('forecast_median', 'mean'),
    target_value=('target_value', 'first'),
    epiweek=('epiweek', 'first'),
).reset_index()
ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
ens = assign_scale(ens)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']

fe = df[df['model'] == 'FluSight-ensemble'].copy()

# Load corrections
lstm_df = pd.read_csv(os.path.join(OUT_DIR, 'best_tuned_results_h0lookback.csv'))
lstm_df['reference_date'] = pd.to_datetime(lstm_df['reference_date'])

gat_df = pd.read_csv(os.path.join(OUT_DIR, 'gnn_results_leakfree.csv'))
gat_df['reference_date'] = pd.to_datetime(gat_df['reference_date'])

# Load previous blend results for comparison
prev_blend = pd.read_csv(os.path.join(OUT_DIR, 'blend_hybrid_lstm_results.csv'))
prev_blend['reference_date'] = pd.to_datetime(prev_blend['reference_date'])

print(f"  LSTM: {len(lstm_df)} rows, GAT: {len(gat_df)} rows")


# ============================================================
# 2. Hybrid C correction (same as script 20)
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
# 3. Experiment A: Blend (Hybrid + GAT)
# ============================================================
print("\n[2/5] Experiment A: Blend (Hybrid + GAT)...")

ALPHA_CANDIDATES = np.arange(0, 1.05, 0.05)

def run_two_way_blend(corr_df, corr_col, label):
    """Blend Hybrid with another correction source."""
    all_results = []
    best_alphas = {}

    for test_season in seasons:
        train_seasons = [s for s in seasons if s != test_season]
        for h in [0, 1, 2, 3]:
            hybrid_h = get_hybrid_correction(ens, test_season, h, seasons)
            if len(hybrid_h) == 0:
                continue
            other_h = corr_df[(corr_df['season'] == test_season) & (corr_df['horizon'] == h)][
                ['reference_date', 'location', corr_col]].copy()
            other_h.rename(columns={corr_col: 'other_correction'}, inplace=True)
            m = hybrid_h.merge(other_h, on=['reference_date', 'location'], how='inner')
            if len(m) == 0:
                continue

            # Inner CV
            best_alpha, best_inner = None, float('inf')
            for alpha in ALPHA_CANDIDATES:
                inner_maes = []
                for val_season in train_seasons:
                    hyb_val = get_hybrid_correction(ens, val_season, h,
                                                     [s for s in seasons if s != test_season])
                    if len(hyb_val) == 0:
                        continue
                    other_val = corr_df[(corr_df['season'] == val_season) & (corr_df['horizon'] == h)][
                        ['reference_date', 'location', corr_col]].copy()
                    other_val.rename(columns={corr_col: 'other_correction'}, inplace=True)
                    vm = hyb_val.merge(other_val, on=['reference_date', 'location'], how='inner')
                    if len(vm) == 0:
                        continue
                    vm['blend'] = (1-alpha)*vm['hybrid_correction'] + alpha*vm['other_correction']
                    vm['corrected'] = (vm['ensemble_mean'] + vm['blend']).clip(lower=0)
                    vm['err'] = vm['corrected'] - vm['target_value']
                    inner_maes.append(vm.groupby('location')['err'].apply(lambda x: x.abs().mean()).mean())
                if len(inner_maes) > 0 and np.mean(inner_maes) < best_inner:
                    best_inner = np.mean(inner_maes)
                    best_alpha = alpha
            if best_alpha is None:
                best_alpha = 0.5

            best_alphas[(test_season, h)] = best_alpha
            m['blend_correction'] = (1-best_alpha)*m['hybrid_correction'] + best_alpha*m['other_correction']
            m['corrected'] = (m['ensemble_mean'] + m['blend_correction']).clip(lower=0)
            m['corrected_error'] = m['corrected'] - m['target_value']
            m['blend_alpha'] = best_alpha
            all_results.append(m)
        print(f"  {label} {test_season}: done")

    result_df = pd.concat(all_results, ignore_index=True)
    return result_df, best_alphas

blend_hyb_gat, alphas_hyb_gat = run_two_way_blend(gat_df, 'counter_raw', 'Hybrid+GAT')


# ============================================================
# 4. Experiment B: Blend (LSTM + GAT)
# ============================================================
print("\n[3/5] Experiment B: Blend (LSTM + GAT)...")

all_results_lg = []
best_alphas_lg = {}

for test_season in seasons:
    train_seasons = [s for s in seasons if s != test_season]
    for h in [0, 1, 2, 3]:
        lstm_h = lstm_df[(lstm_df['season'] == test_season) & (lstm_df['horizon'] == h)][
            ['reference_date', 'location', 'horizon', 'season', 'counter_raw', 'ensemble_mean', 'target_value', 'scale']].copy()
        lstm_h.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)

        gat_h = gat_df[(gat_df['season'] == test_season) & (gat_df['horizon'] == h)][
            ['reference_date', 'location', 'counter_raw']].copy()
        gat_h.rename(columns={'counter_raw': 'gat_correction'}, inplace=True)

        m = lstm_h.merge(gat_h, on=['reference_date', 'location'], how='inner')
        if len(m) == 0:
            continue

        # Inner CV
        best_alpha, best_inner = None, float('inf')
        for alpha in ALPHA_CANDIDATES:
            inner_maes = []
            for val_season in train_seasons:
                lstm_val = lstm_df[(lstm_df['season'] == val_season) & (lstm_df['horizon'] == h)][
                    ['reference_date', 'location', 'counter_raw', 'ensemble_mean', 'target_value']].copy()
                lstm_val.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)
                gat_val = gat_df[(gat_df['season'] == val_season) & (gat_df['horizon'] == h)][
                    ['reference_date', 'location', 'counter_raw']].copy()
                gat_val.rename(columns={'counter_raw': 'gat_correction'}, inplace=True)
                vm = lstm_val.merge(gat_val, on=['reference_date', 'location'], how='inner')
                if len(vm) == 0:
                    continue
                vm['blend'] = (1-alpha)*vm['lstm_correction'] + alpha*vm['gat_correction']
                vm['corrected'] = (vm['ensemble_mean'] + vm['blend']).clip(lower=0)
                vm['err'] = vm['corrected'] - vm['target_value']
                inner_maes.append(vm.groupby('location')['err'].apply(lambda x: x.abs().mean()).mean())
            if len(inner_maes) > 0 and np.mean(inner_maes) < best_inner:
                best_inner = np.mean(inner_maes)
                best_alpha = alpha
        if best_alpha is None:
            best_alpha = 0.5

        best_alphas_lg[(test_season, h)] = best_alpha
        m['blend_correction'] = (1-best_alpha)*m['lstm_correction'] + best_alpha*m['gat_correction']
        m['corrected'] = (m['ensemble_mean'] + m['blend_correction']).clip(lower=0)
        m['corrected_error'] = m['corrected'] - m['target_value']
        m['blend_alpha'] = best_alpha
        all_results_lg.append(m)
    print(f"  LSTM+GAT {test_season}: done")

blend_lstm_gat = pd.concat(all_results_lg, ignore_index=True)


# ============================================================
# 5. Experiment C: Three-way Blend (Hybrid + LSTM + GAT)
# ============================================================
print("\n[4/5] Experiment C: Three-way Blend (Hybrid + LSTM + GAT)...")

# Use two weights: w_hyb, w_lstm, w_gat = (1 - w_lstm - w_gat), w_lstm, w_gat
# Grid search over w_lstm and w_gat in [0, 1] with w_hyb = 1 - w_lstm - w_gat >= 0
W_CANDIDATES = np.arange(0, 1.05, 0.1)

all_results_3 = []
best_weights_3 = {}

for test_season in seasons:
    train_seasons = [s for s in seasons if s != test_season]
    for h in [0, 1, 2, 3]:
        hybrid_h = get_hybrid_correction(ens, test_season, h, seasons)
        if len(hybrid_h) == 0:
            continue

        lstm_h = lstm_df[(lstm_df['season'] == test_season) & (lstm_df['horizon'] == h)][
            ['reference_date', 'location', 'counter_raw']].copy()
        lstm_h.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)

        gat_h = gat_df[(gat_df['season'] == test_season) & (gat_df['horizon'] == h)][
            ['reference_date', 'location', 'counter_raw']].copy()
        gat_h.rename(columns={'counter_raw': 'gat_correction'}, inplace=True)

        m = hybrid_h.merge(lstm_h, on=['reference_date', 'location'], how='inner')
        m = m.merge(gat_h, on=['reference_date', 'location'], how='inner')
        if len(m) == 0:
            continue

        # Inner CV: grid search (w_lstm, w_gat)
        best_wl, best_wg, best_inner = None, None, float('inf')
        for wl in W_CANDIDATES:
            for wg in W_CANDIDATES:
                wh = 1.0 - wl - wg
                if wh < -0.01:
                    continue
                wh = max(wh, 0.0)
                inner_maes = []
                for val_season in train_seasons:
                    hyb_val = get_hybrid_correction(ens, val_season, h,
                                                     [s for s in seasons if s != test_season])
                    if len(hyb_val) == 0:
                        continue
                    lstm_val = lstm_df[(lstm_df['season'] == val_season) & (lstm_df['horizon'] == h)][
                        ['reference_date', 'location', 'counter_raw']].copy()
                    lstm_val.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)
                    gat_val = gat_df[(gat_df['season'] == val_season) & (gat_df['horizon'] == h)][
                        ['reference_date', 'location', 'counter_raw']].copy()
                    gat_val.rename(columns={'counter_raw': 'gat_correction'}, inplace=True)
                    vm = hyb_val.merge(lstm_val, on=['reference_date', 'location'], how='inner')
                    vm = vm.merge(gat_val, on=['reference_date', 'location'], how='inner')
                    if len(vm) == 0:
                        continue
                    vm['blend'] = wh*vm['hybrid_correction'] + wl*vm['lstm_correction'] + wg*vm['gat_correction']
                    vm['corrected'] = (vm['ensemble_mean'] + vm['blend']).clip(lower=0)
                    vm['err'] = vm['corrected'] - vm['target_value']
                    inner_maes.append(vm.groupby('location')['err'].apply(lambda x: x.abs().mean()).mean())
                if len(inner_maes) > 0 and np.mean(inner_maes) < best_inner:
                    best_inner = np.mean(inner_maes)
                    best_wl, best_wg = wl, wg

        if best_wl is None:
            best_wl, best_wg = 0.4, 0.3
        best_wh = max(0, 1.0 - best_wl - best_wg)

        best_weights_3[(test_season, h)] = (best_wh, best_wl, best_wg)
        m['blend_correction'] = best_wh*m['hybrid_correction'] + best_wl*m['lstm_correction'] + best_wg*m['gat_correction']
        m['corrected'] = (m['ensemble_mean'] + m['blend_correction']).clip(lower=0)
        m['corrected_error'] = m['corrected'] - m['target_value']
        m['w_hybrid'] = best_wh
        m['w_lstm'] = best_wl
        m['w_gat'] = best_wg
        all_results_3.append(m)
    print(f"  3-way {test_season}: done")

blend_3way = pd.concat(all_results_3, ignore_index=True)


# ============================================================
# 6. Evaluation and comparison
# ============================================================
print("\n[5/5] Evaluation...")

def eval_method(rdf, label):
    """Compute MAE and % improvement vs FE for each horizon."""
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        if len(hd) == 0:
            vals.append(('N/A', float('nan'), float('nan')))
            continue
        loc_mae = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()
        fe_h = fe[fe['horizon'] == h].merge(
            hd[['reference_date', 'location']].drop_duplicates(),
            on=['reference_date', 'location'])
        fe_mae = fe_h.groupby('location')['error'].apply(lambda x: x.abs().mean()).mean()
        imp = (fe_mae - loc_mae) / fe_mae * 100
        vals.append((f"{imp:+.1f}%", loc_mae, fe_mae))
    return vals

# Find common rows across all methods for fair comparison
all_methods = {
    'Blend(Hyb+LSTM)': prev_blend,
    'Blend(Hyb+GAT)': blend_hyb_gat,
    'Blend(LSTM+GAT)': blend_lstm_gat,
    'Blend(Hyb+LSTM+GAT)': blend_3way,
}

print(f"\n  === Per-method evaluation (each on own rows) ===")
print(f"  {'Method':<25s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 65)

for label, rdf in all_methods.items():
    vals = eval_method(rdf, label)
    print(f"  {label:<25s} {vals[0][0]:>10s} {vals[1][0]:>10s} {vals[2][0]:>10s} {vals[3][0]:>10s}")

# Also show absolute MAE
print(f"\n  === Absolute MAE ===")
print(f"  {'Method':<25s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 65)
for label, rdf in all_methods.items():
    vals = eval_method(rdf, label)
    maes = [f"{v[1]:.1f}" if not np.isnan(v[1]) else "N/A" for v in vals]
    print(f"  {label:<25s} {maes[0]:>10s} {maes[1]:>10s} {maes[2]:>10s} {maes[3]:>10s}")

# Common rows comparison
print(f"\n  === Common rows comparison ===")
common_keys = {}
for h in [0, 1, 2, 3]:
    keys = None
    for rdf in all_methods.values():
        hd = rdf[rdf['horizon'] == h][['reference_date', 'location']].drop_duplicates()
        if keys is None:
            keys = set(zip(hd['reference_date'], hd['location']))
        else:
            keys &= set(zip(hd['reference_date'], hd['location']))
    common_keys[h] = pd.DataFrame(list(keys), columns=['reference_date', 'location'])
    print(f"  h{h}: {len(common_keys[h])} common rows")

print(f"\n  {'Method':<25s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 65)

for label, rdf in all_methods.items():
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h].merge(common_keys[h], on=['reference_date', 'location'])
        loc_mae = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()
        fe_h = fe[fe['horizon'] == h].merge(common_keys[h], on=['reference_date', 'location'])
        fe_mae = fe_h.groupby('location')['error'].apply(lambda x: x.abs().mean()).mean()
        imp = (fe_mae - loc_mae) / fe_mae * 100
        vals.append(f"{imp:+.1f}%")
    print(f"  {label:<25s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Show best weights for 3-way blend
print(f"\n  === Three-way blend weights ===")
print(f"  {'Season':<12s} {'h':>3s} {'w_hyb':>8s} {'w_lstm':>8s} {'w_gat':>8s}")
print("  " + "-" * 45)
for (season, h), (wh, wl, wg) in sorted(best_weights_3.items()):
    print(f"  {season:<12s} h{h:<2d} {wh:>8.2f} {wl:>8.2f} {wg:>8.2f}")

# Show 2-way alphas
print(f"\n  === Hybrid+GAT blend alphas ===")
for (season, h), alpha in sorted(alphas_hyb_gat.items()):
    print(f"  {season} h{h}: alpha={alpha:.2f}")

print(f"\n  === LSTM+GAT blend alphas ===")
for (season, h), alpha in sorted(best_alphas_lg.items()):
    print(f"  {season} h{h}: alpha={alpha:.2f}")


# ============================================================
# Save results
# ============================================================
blend_hyb_gat.to_csv(os.path.join(OUT_DIR, 'blend_hybrid_gat_results.csv'), index=False)
blend_lstm_gat.to_csv(os.path.join(OUT_DIR, 'blend_lstm_gat_results.csv'), index=False)
blend_3way.to_csv(os.path.join(OUT_DIR, 'blend_3way_results_honest.csv'), index=False)
print(f"\n  Saved blend CSVs")

print(f"\n[DONE] {time.time()-t0:.1f}s")
