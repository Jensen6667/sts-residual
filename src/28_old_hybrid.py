# -*- coding: utf-8 -*-
"""
28_old_hybrid.py
Hybrid correction (epiweek lookup + recent error) on old FluSight data (2010-2017).

Same approach as 09_counter_error.py but adapted for old FluSight format.
Evaluation: 7-fold LOSO.
"""

import os, sys, json, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load prepared data
# ============================================================
print("[1/3] Loading data...")
t0 = time.time()

merged = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)

MODELS = config['models']
SEASONS = config['seasons']
LOCATIONS = config['locations']
FEATURE_COLS = config['feature_cols']

ens = merged[['season', 'model_week', 'calendar_week', 'epiweek', 'location',
              'horizon', 'Year', 'ensemble_value', 'target_value', 'n_models',
              'ensemble_error', 'scale', 'rel_error']].copy()

print(f"  {len(ens):,} rows, {len(SEASONS)} seasons, {len(LOCATIONS)} locations")


# ============================================================
# Helpers
# ============================================================
def compute_rolling_error(data, lookback):
    """Compute rolling mean of h0 ensemble error, shifted by 1 week.
    Uses model_week ordering within each (location, season).
    Broadcasts h0 signal to all horizons.
    """
    h0 = data[data['horizon'] == 0][['location', 'season', 'model_week', 'ensemble_error']].copy()
    h0 = h0.sort_values(['location', 'season', 'model_week'])

    pieces = []
    for (loc, season), g in h0.groupby(['location', 'season']):
        g = g.sort_values('model_week').reset_index(drop=True)
        rolled = g['ensemble_error'].rolling(lookback, min_periods=1).mean().shift(1)
        g['recent_avg_error'] = rolled
        pieces.append(g[['location', 'season', 'model_week', 'recent_avg_error']])

    rolled_h0 = pd.concat(pieces, ignore_index=True)

    # Broadcast to all horizons
    all_pieces = []
    for h in data['horizon'].unique():
        h_roll = rolled_h0.copy()
        h_roll['horizon'] = h
        all_pieces.append(h_roll)
    return pd.concat(all_pieces, ignore_index=True)


def apply_epiweek_correction(train_data, test_data):
    """Epiweek-based counter-error using relative errors."""
    ew_avg_rel = train_data.groupby(['epiweek', 'horizon'])['rel_error'].mean()
    test = test_data.copy()
    test['counter_rel'] = test.apply(
        lambda r: -ew_avg_rel.get((r['epiweek'], r['horizon']), 0), axis=1)
    test['ew_counter_raw'] = test['counter_rel'] * test['scale']
    return test


def locavg_mae(data, err_col='corrected_error'):
    """Per-location MAE, averaged across locations."""
    return data.groupby('location')[err_col].apply(lambda x: x.abs().mean()).mean()


# ============================================================
# 2. Approach A: Epiweek lookup (no tunable params)
# ============================================================
print("\n[2/3] Running LOSO evaluation...")
print(f"\n{'='*60}")
print("Approach A: Epiweek average error lookup")
print(f"{'='*60}")

results_a = []
for test_season in SEASONS:
    train = ens[ens['season'] != test_season]
    test = ens[ens['season'] == test_season].copy()
    test = apply_epiweek_correction(train, test)
    test['counter_error'] = test['ew_counter_raw']
    test['corrected'] = (test['ensemble_value'] + test['counter_error']).clip(lower=0)
    test['corrected_error'] = test['corrected'] - test['target_value']
    results_a.append(test)

results_a = pd.concat(results_a, ignore_index=True)

print(f"\n  Approach A: Epiweek lookup")
print(f"  {'Horizon':<10s} {'Ens MAE':>10s} {'Corr MAE':>10s} {'Improve':>10s}")
print("  " + "-" * 42)
for h in [0, 1, 2, 3]:
    hd = results_a[results_a['horizon'] == h]
    orig = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
    corr = locavg_mae(hd)
    imp = (orig - corr) / orig * 100
    print(f"  h{h:<9d} {orig:>10.3f} {corr:>10.3f} {imp:>+9.1f}%")


# ============================================================
# Approach B: Recent error persistence (nested CV)
# ============================================================
print(f"\n{'='*60}")
print("Approach B: Recent error persistence (lookback via nested CV)")
print(f"{'='*60}")

LOOKBACK_CANDIDATES = [1, 2, 3, 4, 6, 8]

results_b = []
for test_season in SEASONS:
    train_seasons = [s for s in SEASONS if s != test_season]
    test = ens[ens['season'] == test_season].copy()

    test_pieces = []
    for h in [0, 1, 2, 3]:
        best_lookback, best_inner_mae = None, float('inf')

        for lb in LOOKBACK_CANDIDATES:
            rolling = compute_rolling_error(ens, lb)
            inner_maes = []
            for iv in train_seasons:
                iv_data = ens[(ens['season'] == iv) & (ens['horizon'] == h)].copy()
                iv_data = iv_data.merge(rolling, on=['location', 'season', 'model_week', 'horizon'], how='left')
                iv_data['counter_error'] = -iv_data['recent_avg_error'].fillna(0)
                iv_data['corrected'] = (iv_data['ensemble_value'] + iv_data['counter_error']).clip(lower=0)
                iv_data['corrected_error'] = iv_data['corrected'] - iv_data['target_value']
                inner_maes.append(locavg_mae(iv_data))
            avg = np.mean(inner_maes)
            if avg < best_inner_mae:
                best_inner_mae = avg
                best_lookback = lb

        test_h = test[test['horizon'] == h].copy()
        rolling = compute_rolling_error(ens, best_lookback)
        test_h = test_h.merge(rolling, on=['location', 'season', 'model_week', 'horizon'], how='left')
        test_h['counter_error'] = -test_h['recent_avg_error'].fillna(0)
        test_h['corrected'] = (test_h['ensemble_value'] + test_h['counter_error']).clip(lower=0)
        test_h['corrected_error'] = test_h['corrected'] - test_h['target_value']
        test_pieces.append(test_h)

    results_b.append(pd.concat(test_pieces, ignore_index=True))

results_b = pd.concat(results_b, ignore_index=True)

print(f"\n  Approach B: Recent error")
print(f"  {'Horizon':<10s} {'Ens MAE':>10s} {'Corr MAE':>10s} {'Improve':>10s}")
print("  " + "-" * 42)
for h in [0, 1, 2, 3]:
    hd = results_b[results_b['horizon'] == h]
    orig = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
    corr = locavg_mae(hd)
    imp = (orig - corr) / orig * 100
    print(f"  h{h:<9d} {orig:>10.3f} {corr:>10.3f} {imp:>+9.1f}%")


# ============================================================
# Approach C: Hybrid (epiweek + recent, nested CV)
# ============================================================
print(f"\n{'='*60}")
print("Approach C: Hybrid (epiweek + recent, per-horizon nested CV)")
print(f"{'='*60}")

ALPHA_CANDIDATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

results_c = []
hybrid_params = {}

for test_season in SEASONS:
    train_seasons = [s for s in SEASONS if s != test_season]
    train = ens[ens['season'] != test_season]
    test = ens[ens['season'] == test_season].copy()

    test_pieces = []
    for h in [0, 1, 2, 3]:
        best_alpha, best_lookback, best_inner_mae = None, None, float('inf')

        for lb in LOOKBACK_CANDIDATES:
            rolling = compute_rolling_error(ens, lb)
            for alpha in ALPHA_CANDIDATES:
                inner_maes = []
                for iv in train_seasons:
                    inner_train = ens[~ens['season'].isin([test_season, iv])]
                    iv_data = ens[(ens['season'] == iv) & (ens['horizon'] == h)].copy()

                    if len(inner_train) > 0:
                        iv_data = apply_epiweek_correction(inner_train, iv_data)
                    else:
                        iv_data['ew_counter_raw'] = 0

                    iv_data = iv_data.merge(rolling,
                        on=['location', 'season', 'model_week', 'horizon'], how='left')
                    iv_data['recent_counter_raw'] = -iv_data['recent_avg_error'].fillna(0)
                    iv_data['counter_error'] = (
                        (1-alpha)*iv_data['ew_counter_raw'] + alpha*iv_data['recent_counter_raw'])
                    iv_data['corrected'] = (iv_data['ensemble_value'] + iv_data['counter_error']).clip(lower=0)
                    iv_data['corrected_error'] = iv_data['corrected'] - iv_data['target_value']
                    inner_maes.append(locavg_mae(iv_data))

                avg = np.mean(inner_maes)
                if avg < best_inner_mae:
                    best_inner_mae = avg
                    best_alpha = alpha
                    best_lookback = lb

        # Apply to test
        test_h = test[test['horizon'] == h].copy()
        test_h = apply_epiweek_correction(train, test_h)
        rolling = compute_rolling_error(ens, best_lookback)
        test_h = test_h.merge(rolling, on=['location', 'season', 'model_week', 'horizon'], how='left')
        test_h['recent_counter_raw'] = -test_h['recent_avg_error'].fillna(0)
        test_h['hybrid_correction'] = (
            (1-best_alpha)*test_h['ew_counter_raw'] + best_alpha*test_h['recent_counter_raw'])
        test_h['corrected'] = (test_h['ensemble_value'] + test_h['hybrid_correction']).clip(lower=0)
        test_h['corrected_error'] = test_h['corrected'] - test_h['target_value']
        test_pieces.append(test_h)
        hybrid_params[(test_season, h)] = {'alpha': best_alpha, 'lookback': best_lookback}

    results_c.append(pd.concat(test_pieces, ignore_index=True))
    print(f"  Test={test_season}: " +
          ", ".join(f"h{h} a={hybrid_params[(test_season,h)]['alpha']:.1f}/lb={hybrid_params[(test_season,h)]['lookback']}"
                    for h in [0,1,2,3]))

results_c = pd.concat(results_c, ignore_index=True)

# Save hybrid results (needed for blend later)
save_cols = ['season', 'model_week', 'location', 'horizon', 'ensemble_value',
             'target_value', 'ensemble_error', 'scale', 'hybrid_correction',
             'corrected', 'corrected_error', 'epiweek']
results_c[save_cols].to_csv(os.path.join(OUT_DIR, 'hybrid_results.csv'), index=False)
print(f"\n  Saved hybrid_results.csv ({len(results_c)} rows)")

# ============================================================
# 3. Summary
# ============================================================
print(f"\n{'='*60}")
print("[3/3] SUMMARY: MAE improvement vs uncorrected ensemble (loc-avg)")
print(f"{'='*60}")

print(f"\n  {'Method':<25s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 58)

for label, rdf in [('A: Epiweek lookup', results_a),
                    ('B: Recent error', results_b),
                    ('C: Hybrid', results_c)]:
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        orig = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
        corr = locavg_mae(hd)
        imp = (orig - corr) / orig * 100
        vals.append(f"{imp:+.1f}%")
    print(f"  {label:<25s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Per-season breakdown for Hybrid
print(f"\n  Per-season breakdown (Hybrid C):")
print(f"  {'Season':<12s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 50)
for s in SEASONS:
    vals = []
    for h in [0, 1, 2, 3]:
        hd = results_c[(results_c['season'] == s) & (results_c['horizon'] == h)]
        orig = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
        corr = locavg_mae(hd)
        imp = (orig - corr) / orig * 100
        vals.append(f"{imp:+.1f}%")
    print(f"  {s:<12s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Absolute MAE
print(f"\n  Absolute MAE (loc-avg wILI%):")
print(f"  {'Method':<25s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 58)
for label, rdf in [('Uncorrected ensemble', ens), ('Hybrid C', results_c)]:
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        if label == 'Uncorrected ensemble':
            mae = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
        else:
            mae = locavg_mae(hd)
        vals.append(f"{mae:.3f}")
    print(f"  {label:<25s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

print(f"\n[DONE] {time.time()-t0:.1f}s")
