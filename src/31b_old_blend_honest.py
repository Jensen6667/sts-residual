# -*- coding: utf-8 -*-
"""
31_old_blend.py
Blend correction sources on old FluSight data (2010-2017).

Same progression as 20_blend_hybrid_lstm.py + 23_blend_with_gat.py:
  A. Blend (Hybrid + LSTM)
  B. Blend (Hybrid + GAT)
  C. Blend (LSTM + GAT)
  D. Blend (Hybrid + LSTM + GAT)

All use inner CV within LOSO to tune blend weights.

The three-way blend (D, blend_3way_honest.csv) is written with the overcorrection
safeguard of the paper unless STS_CLIP=0: each branch's correction divided by the
scale is limited to [-1, 1] before blending. The file of the paper's run in the data
archive stores the blend of the unclipped branches; the scoring scripts apply the
safeguard when they read a blend file (_ili_blend.py).
"""

import os, sys, json, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')
os.makedirs(OUT_DIR, exist_ok=True)
CLIP = os.environ.get('STS_CLIP', '1') == '1'

# ============================================================
# 1. Load data
# ============================================================
print("[1/4] Loading data...")
t0 = time.time()

merged = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)

SEASONS = config['seasons']

ens = merged[['season', 'model_week', 'location', 'horizon', 'ensemble_value',
              'target_value', 'ensemble_error', 'scale', 'epiweek', 'rel_error']].copy()

# Load individual corrections
hybrid_df = pd.read_csv(os.path.join(OUT_DIR, 'hybrid_results.csv'))
lstm_df = pd.read_csv(os.path.join(OUT_DIR, 'lstm_best_results_leakfree.csv'))
gat_df = pd.read_csv(os.path.join(OUT_DIR, 'gat_results_leakfree.csv'))

print(f"  Hybrid: {len(hybrid_df)} rows, LSTM: {len(lstm_df)} rows, GAT: {len(gat_df)} rows")


# ============================================================
# Helpers
# ============================================================
def locavg_mae(data, err_col='corrected_error'):
    return data.groupby('location')[err_col].apply(lambda x: x.abs().mean()).mean()


def compute_rolling_error(data, lookback):
    """Same as 28_old_hybrid.py"""
    h0 = data[data['horizon'] == 0][['location', 'season', 'model_week', 'ensemble_error']].copy()
    h0 = h0.sort_values(['location', 'season', 'model_week'])
    pieces = []
    for (loc, season), g in h0.groupby(['location', 'season']):
        g = g.sort_values('model_week').reset_index(drop=True)
        rolled = g['ensemble_error'].rolling(lookback, min_periods=1).mean().shift(1)
        g['recent_avg_error'] = rolled
        pieces.append(g[['location', 'season', 'model_week', 'recent_avg_error']])
    rolled_h0 = pd.concat(pieces, ignore_index=True)
    all_pieces = []
    for h in data['horizon'].unique():
        h_roll = rolled_h0.copy()
        h_roll['horizon'] = h
        all_pieces.append(h_roll)
    return pd.concat(all_pieces, ignore_index=True)


def get_hybrid_correction(ens_data, test_season, h, seasons_list):
    """Recompute Hybrid C correction for a given fold."""
    train_seasons = [s for s in seasons_list if s != test_season]
    train = ens_data[ens_data['season'] != test_season]
    test = ens_data[(ens_data['season'] == test_season) & (ens_data['horizon'] == h)].copy()
    if len(test) == 0:
        return pd.DataFrame()

    ew_avg_rel = train.groupby(['epiweek', 'horizon'])['rel_error'].mean()
    LOOKBACK_CANDIDATES = [1, 2, 3, 4, 6, 8]
    ALPHA_HYB_CANDIDATES = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]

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
                iv_data = iv_data.merge(rolling, on=['location', 'season', 'model_week', 'horizon'], how='left')
                iv_data['recent_counter'] = -iv_data['recent_avg_error'].fillna(0)
                iv_data['correction'] = (1-alpha_h)*iv_data['ew_counter'] + alpha_h*iv_data['recent_counter']
                iv_data['corrected'] = (iv_data['ensemble_value'] + iv_data['correction']).clip(lower=0)
                iv_data['corr_err'] = iv_data['corrected'] - iv_data['target_value']
                inner_maes.append(iv_data.groupby('location')['corr_err'].apply(lambda x: x.abs().mean()).mean())
            avg = np.mean(inner_maes)
            if avg < best_mae:
                best_mae, best_alpha_h, best_lb = avg, alpha_h, lb

    test['ew_counter'] = test.apply(
        lambda r: -ew_avg_rel.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
    rolling = compute_rolling_error(ens_data, best_lb)
    test = test.merge(rolling, on=['location', 'season', 'model_week', 'horizon'], how='left')
    test['recent_counter'] = -test['recent_avg_error'].fillna(0)
    test['hybrid_correction'] = (1-best_alpha_h)*test['ew_counter'] + best_alpha_h*test['recent_counter']
    return test


# ============================================================
# 2. Two-way blends
# ============================================================
ALPHA_CANDIDATES = np.arange(0, 1.05, 0.1)

def run_two_way_blend(corr1_df, corr1_col, corr2_df, corr2_col, label,
                      merge_keys=['season', 'model_week', 'location', 'horizon']):
    """Blend two correction sources with inner CV alpha tuning."""
    all_results = []
    for test_season in SEASONS:
        train_seasons = [s for s in SEASONS if s != test_season]
        for h in [0, 1, 2, 3]:
            c1 = corr1_df[(corr1_df['season'] == test_season) & (corr1_df['horizon'] == h)].copy()
            c2 = corr2_df[(corr2_df['season'] == test_season) & (corr2_df['horizon'] == h)].copy()
            if len(c1) == 0 or len(c2) == 0:
                continue

            c1_cols = merge_keys + [corr1_col, 'ensemble_value', 'target_value', 'ensemble_error', 'scale']
            c1_cols = [c for c in c1_cols if c in c1.columns]
            c2_cols = merge_keys + [corr2_col]
            c2_cols = [c for c in c2_cols if c in c2.columns]

            m = c1[c1_cols].merge(c2[c2_cols], on=merge_keys, how='inner')
            if len(m) == 0:
                continue

            # Inner CV
            best_alpha, best_inner = None, float('inf')
            for alpha in ALPHA_CANDIDATES:
                inner_maes = []
                for val_season in train_seasons:
                    v1 = corr1_df[(corr1_df['season'] == val_season) & (corr1_df['horizon'] == h)]
                    v2 = corr2_df[(corr2_df['season'] == val_season) & (corr2_df['horizon'] == h)]
                    vm = v1[c1_cols].merge(v2[c2_cols], on=merge_keys, how='inner')
                    if len(vm) == 0:
                        continue
                    vm['blend'] = (1-alpha)*vm[corr1_col] + alpha*vm[corr2_col]
                    vm['corrected'] = (vm['ensemble_value'] + vm['blend']).clip(lower=0)
                    vm['err'] = vm['corrected'] - vm['target_value']
                    inner_maes.append(vm.groupby('location')['err'].apply(lambda x: x.abs().mean()).mean())
                if len(inner_maes) > 0 and np.mean(inner_maes) < best_inner:
                    best_inner = np.mean(inner_maes)
                    best_alpha = alpha

            if best_alpha is None:
                best_alpha = 0.5

            m['blend_correction'] = (1-best_alpha)*m[corr1_col] + best_alpha*m[corr2_col]
            m['corrected'] = (m['ensemble_value'] + m['blend_correction']).clip(lower=0)
            m['corrected_error'] = m['corrected'] - m['target_value']
            m['blend_alpha'] = best_alpha
            all_results.append(m)

        print(f"  {label} {test_season}: done")

    if not all_results:
        return pd.DataFrame()
    return pd.concat(all_results, ignore_index=True)


# A. Hybrid + LSTM
print("\n[2/4] Blend A: Hybrid + LSTM...")
blend_hl = run_two_way_blend(hybrid_df, 'hybrid_correction', lstm_df, 'counter_raw', 'Hyb+LSTM')

# B. Hybrid + GAT
print("\n  Blend B: Hybrid + GAT...")
blend_hg = run_two_way_blend(hybrid_df, 'hybrid_correction', gat_df, 'counter_raw', 'Hyb+GAT')

# C. LSTM + GAT
print("\n  Blend C: LSTM + GAT...")
# Rename counter_raw to avoid collision when both have same column name
lstm_for_blend = lstm_df.copy()
lstm_for_blend.rename(columns={'counter_raw': 'lstm_correction'}, inplace=True)
gat_for_blend = gat_df.copy()
gat_for_blend.rename(columns={'counter_raw': 'gat_correction'}, inplace=True)
blend_lg = run_two_way_blend(lstm_for_blend, 'lstm_correction', gat_for_blend, 'gat_correction', 'LSTM+GAT')


# ============================================================
# 3. Three-way blend (Hybrid + LSTM + GAT)
# ============================================================
print("\n[3/4] Blend D: Three-way (Hybrid + LSTM + GAT)...")

W_CANDIDATES = np.arange(0, 1.05, 0.1)
all_results_3 = []
best_weights_3 = {}

for test_season in SEASONS:
    train_seasons = [s for s in SEASONS if s != test_season]
    for h in [0, 1, 2, 3]:
        hyb_h = hybrid_df[(hybrid_df['season'] == test_season) & (hybrid_df['horizon'] == h)].copy()
        lstm_h = lstm_df[(lstm_df['season'] == test_season) & (lstm_df['horizon'] == h)].copy()
        gat_h = gat_df[(gat_df['season'] == test_season) & (gat_df['horizon'] == h)].copy()

        if len(hyb_h) == 0 or len(lstm_h) == 0 or len(gat_h) == 0:
            continue

        mk = ['season', 'model_week', 'location', 'horizon']
        m = hyb_h[mk + ['hybrid_correction', 'ensemble_value', 'target_value', 'ensemble_error', 'scale']].merge(
            lstm_h[mk + ['counter_raw']].rename(columns={'counter_raw': 'lstm_correction'}), on=mk, how='inner')
        m = m.merge(gat_h[mk + ['counter_raw']].rename(columns={'counter_raw': 'gat_correction'}), on=mk, how='inner')
        if len(m) == 0:
            continue

        # Inner CV: grid search
        best_wl, best_wg, best_inner = None, None, float('inf')
        for wl in W_CANDIDATES:
            for wg in W_CANDIDATES:
                wh = 1.0 - wl - wg
                if wh < -0.01:
                    continue
                wh = max(wh, 0.0)
                inner_maes = []
                for val_season in train_seasons:
                    hyb_v = hybrid_df[(hybrid_df['season'] == val_season) & (hybrid_df['horizon'] == h)]
                    lstm_v = lstm_df[(lstm_df['season'] == val_season) & (lstm_df['horizon'] == h)]
                    gat_v = gat_df[(gat_df['season'] == val_season) & (gat_df['horizon'] == h)]
                    vm = hyb_v[mk + ['hybrid_correction', 'ensemble_value', 'target_value']].merge(
                        lstm_v[mk + ['counter_raw']].rename(columns={'counter_raw': 'lstm_correction'}), on=mk, how='inner')
                    vm = vm.merge(gat_v[mk + ['counter_raw']].rename(columns={'counter_raw': 'gat_correction'}), on=mk, how='inner')
                    if len(vm) == 0:
                        continue
                    vm['blend'] = wh*vm['hybrid_correction'] + wl*vm['lstm_correction'] + wg*vm['gat_correction']
                    vm['corrected'] = (vm['ensemble_value'] + vm['blend']).clip(lower=0)
                    vm['err'] = vm['corrected'] - vm['target_value']
                    inner_maes.append(vm.groupby('location')['err'].apply(lambda x: x.abs().mean()).mean())
                if len(inner_maes) > 0 and np.mean(inner_maes) < best_inner:
                    best_inner = np.mean(inner_maes)
                    best_wl, best_wg = wl, wg

        if best_wl is None:
            best_wl, best_wg = 0.4, 0.3
        best_wh = max(0, 1.0 - best_wl - best_wg)

        best_weights_3[(test_season, h)] = (best_wh, best_wl, best_wg)
        if CLIP:  # overcorrection safeguard: c / scale of each branch limited to [-1, 1] before blending (weights selected on the unclipped branches)
            S = m['scale'].values
            m['blend_correction'] = (best_wh * np.clip(m['hybrid_correction'].values / S, -1, 1) + best_wl * np.clip(m['lstm_correction'].values / S, -1, 1)
                                     + best_wg * np.clip(m['gat_correction'].values / S, -1, 1)) * S
        else:
            m['blend_correction'] = best_wh*m['hybrid_correction'] + best_wl*m['lstm_correction'] + best_wg*m['gat_correction']
        m['corrected'] = (m['ensemble_value'] + m['blend_correction']).clip(lower=0)
        m['corrected_error'] = m['corrected'] - m['target_value']
        m['w_hybrid'] = best_wh
        m['w_lstm'] = best_wl
        m['w_gat'] = best_wg
        all_results_3.append(m)

    print(f"  3-way {test_season}: done")

blend_3way = pd.concat(all_results_3, ignore_index=True) if all_results_3 else pd.DataFrame()


# ============================================================
# 4. Summary
# ============================================================
print(f"\n{'='*60}")
print("[4/4] FINAL RESULTS: MAE improvement vs uncorrected ensemble")
print(f"{'='*60}")

all_methods = {}
if len(hybrid_df) > 0:
    all_methods['Hybrid'] = hybrid_df
if len(blend_hl) > 0:
    all_methods['Blend(Hyb+LSTM)'] = blend_hl
if len(blend_hg) > 0:
    all_methods['Blend(Hyb+GAT)'] = blend_hg
if len(blend_lg) > 0:
    all_methods['Blend(LSTM+GAT)'] = blend_lg
if len(blend_3way) > 0:
    all_methods['Blend(H+L+G)'] = blend_3way

# Also add standalone methods
lstm_standalone = lstm_df.merge(
    ens[['season', 'model_week', 'location', 'horizon', 'ensemble_value', 'target_value', 'ensemble_error']].drop_duplicates(),
    on=['season', 'model_week', 'location', 'horizon'], how='left'
) if 'ensemble_error' not in lstm_df.columns else lstm_df
if len(lstm_df) > 0:
    all_methods['LSTM (best)'] = lstm_standalone
gat_standalone = gat_df.copy()
if len(gat_df) > 0:
    all_methods['GAT (best)'] = gat_standalone

# Per-method evaluation (own rows)
print(f"\n  === Per-method evaluation (each on own rows) ===")
print(f"  {'Method':<22s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 58)

for label, rdf in all_methods.items():
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        if len(hd) == 0 or 'corrected_error' not in hd.columns:
            vals.append("N/A")
            continue
        loc_corr = locavg_mae(hd)
        err_col = 'ensemble_error'
        if err_col not in hd.columns:
            vals.append("N/A")
            continue
        loc_orig = hd.groupby('location')[err_col].apply(lambda x: x.abs().mean()).mean()
        imp = (loc_orig - loc_corr) / loc_orig * 100
        vals.append(f"{imp:+.1f}%")
    print(f"  {label:<22s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Common rows comparison
print(f"\n  === Common rows comparison ===")
blend_methods = {k: v for k, v in all_methods.items()
                 if 'Blend' in k or k in ['Hybrid', 'LSTM (best)', 'GAT (best)']}

common_keys = {}
for h in [0, 1, 2, 3]:
    keys = None
    for rdf in blend_methods.values():
        hd = rdf[rdf['horizon'] == h]
        mk = ['season', 'model_week', 'location']
        hd_keys = hd[mk].drop_duplicates()
        k_set = set(hd_keys.itertuples(index=False, name=None))
        if keys is None:
            keys = k_set
        else:
            keys &= k_set
    if keys:
        common_keys[h] = pd.DataFrame(list(keys), columns=['season', 'model_week', 'location'])
        print(f"  h{h}: {len(common_keys[h])} common rows")

if common_keys:
    print(f"\n  {'Method':<22s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
    print("  " + "-" * 58)

    for label, rdf in blend_methods.items():
        vals = []
        for h in [0, 1, 2, 3]:
            if h not in common_keys:
                vals.append("N/A")
                continue
            hd = rdf[rdf['horizon'] == h].merge(common_keys[h], on=['season', 'model_week', 'location'])
            if len(hd) == 0 or 'corrected_error' not in hd.columns:
                vals.append("N/A")
                continue
            loc_corr = locavg_mae(hd)
            loc_orig = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
            imp = (loc_orig - loc_corr) / loc_orig * 100
            vals.append(f"{imp:+.1f}%")
        print(f"  {label:<22s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Absolute MAE
print(f"\n  === Absolute MAE (loc-avg wILI%) ===")
print(f"  {'Method':<22s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 58)

# Uncorrected baseline
vals = []
for h in [0, 1, 2, 3]:
    hd = ens[ens['horizon'] == h]
    mae = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
    vals.append(f"{mae:.3f}")
print(f"  {'Uncorrected':<22s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

for label, rdf in all_methods.items():
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        if len(hd) == 0 or 'corrected_error' not in hd.columns:
            vals.append("N/A")
            continue
        mae = locavg_mae(hd)
        vals.append(f"{mae:.3f}")
    print(f"  {label:<22s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Three-way weights
if best_weights_3:
    print(f"\n  === Three-way blend weights ===")
    print(f"  {'Season':<12s} {'h':>3s} {'w_hyb':>8s} {'w_lstm':>8s} {'w_gat':>8s}")
    print("  " + "-" * 40)
    for (season, h), (wh, wl, wg) in sorted(best_weights_3.items()):
        print(f"  {season:<12s} h{h:<2d} {wh:>8.2f} {wl:>8.2f} {wg:>8.2f}")

# Save
for label, rdf, fname in [
    ('Blend(Hyb+LSTM)', blend_hl, 'blend_hybrid_lstm.csv'),
    ('Blend(Hyb+GAT)', blend_hg, 'blend_hybrid_gat.csv'),
    ('Blend(LSTM+GAT)', blend_lg, 'blend_lstm_gat.csv'),
    ('Blend(H+L+G)', blend_3way, 'blend_3way_honest.csv'),
]:
    if len(rdf) > 0:
        rdf.to_csv(os.path.join(OUT_DIR, fname), index=False)
        print(f"\n  Saved {fname} ({len(rdf)} rows)")

print(f"\n[DONE] {time.time()-t0:.1f}s")
