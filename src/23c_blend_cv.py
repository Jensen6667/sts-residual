# -*- coding: utf-8 -*-
"""
23c_blend_cv.py - three-way blend (Seasonal + LSTM + GAT), fast re-implementation of 23b experiment C with two
cross-validation modes (Nature Communications revision, 2026-10-26).

Same maths as 23b_blend_honest.py (experiment C): per test season and horizon, the Seasonal correction is
(1-alpha)*ew_counter + alpha*recent_counter with (lookback, alpha) chosen by inner CV, and the blend weights
(w_hybrid, w_lstm, w_gat) are chosen on a 0.1 grid by inner CV over validation seasons. 23b recomputed the Seasonal
correction of every validation fold inside the 66-point weight grid; here it is computed once per fold, which cuts the
runtime from ~1.5 h to under a minute without changing a single number (STS_INNER_HONEST=0 reproduces 23b exactly).

env
  STS_CV_MODE      loso (default) | forward
                   loso:    test season s, training = all other seasons (manuscript v1).
                   forward: test season s, training = seasons before s (expanding window, R1#2 / R2#8). The first
                            season has no training data and is skipped; the LSTM/GAT files must come from 16c/22b run
                            with the same STS_CV_MODE.
  STS_INNER_HONEST 1 (default) | 0
                   1: the Seasonal lookup used inside the inner validation folds is built from the outer training
                      seasons only. 0: as in 23b, the lookup of a validation fold also used the held-out test season
                      (a selection leak into the blend weights; kept for reproducibility).
                   When only one season is available to build a lookup, the inner CV for (lookback, alpha) uses two
                   location halves of that season (lookup from one half, validation on the other).
  STS_CLIP         1 (default) | 0
                   1: the per-branch safeguard of the paper - each component's relative correction c/scale is clipped to
                      [-1, 1] before blending (the weights are selected on the raw components). 0: blend of the raw
                      components, as written by 23b_blend_honest.py and stored in the files of the final run; the scoring
                      scripts apply the safeguard when they read such files (`_reblend_clip.py` rewrites one with it).
  STS_LSTM_FILE / STS_GAT_FILE   inputs (default correction/best_tuned_results_h0lookback.csv, gnn_results_leakfree.csv)
  STS_BLEND_OUT                  output (default correction/blend_3way_results_honest.csv; same columns as 23b)
  STS_TARGET_POOL / STS_SCALE_MODE as in config.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from epiweeks import Week

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_MODELS, TARGET_POOL, DATA_DIR, assign_scale  # noqa: E402
from config import BASE_MODELS, EXTRA_LAG, CORR_DIR, to_space, time_key, DATA_FILE  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = CORR_DIR
CV_MODE = os.environ.get('STS_CV_MODE', 'loso')
INNER_HONEST = os.environ.get('STS_INNER_HONEST', '1') == '1'
LSTM_FILE = os.environ.get('STS_LSTM_FILE', os.path.join(OUT_DIR, 'best_tuned_results_h0lookback.csv'))
GAT_FILE = os.environ.get('STS_GAT_FILE', os.path.join(OUT_DIR, 'gnn_results_leakfree.csv'))
BLEND_OUT = os.environ.get('STS_BLEND_OUT', os.path.join(OUT_DIR, 'blend_3way_results_honest.csv'))
CLIP = os.environ.get('STS_CLIP', '1') == '1'
# Ablation (revision 2026-11-17): STS_BLEND_BRANCHES restricts the branches the blend may use, e.g. "S,T" (default all three).
ALLOW = set(b.strip().upper() for b in os.environ.get('STS_BLEND_BRANCHES', 'S,T,G').split(',') if b.strip())
assert ALLOW and ALLOW <= {'S', 'T', 'G'}, ALLOW
assert CV_MODE in ('loso', 'forward'), CV_MODE

LOOKBACKS = [1, 2, 3, 4, 6, 8]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# Revision 2026-11-25: STS_FIX_SEASONAL="<lookback>,<alpha>" fixes the two parameters of the Seasonal branch instead of
# selecting them by inner CV ("2,0.5" = the fixed two-term shift); the blend weights are still chosen by inner CV.
if os.environ.get('STS_FIX_SEASONAL'):
    _lb, _al = os.environ['STS_FIX_SEASONAL'].split(',')
    LOOKBACKS, ALPHAS = [int(_lb)], [float(_al)]
    print(f"[23c] Seasonal branch fixed: lookback {LOOKBACKS[0]}, alpha {ALPHAS[0]}")
W_CANDIDATES = np.arange(0, 1.05, 0.1)
KEYS = ['reference_date', 'location']
t0 = time.time()
print(f"[23c] cv_mode={CV_MODE} inner_honest={INNER_HONEST} clip={CLIP} target_pool={TARGET_POOL} scale={os.environ.get('STS_SCALE_MODE', 'pop')}")
print(f"      lstm={LSTM_FILE}\n      gat={GAT_FILE}\n      out={BLEND_OUT}")

# ------------------------------------------------------------------ data (identical to 23b)
df = pd.read_parquet(os.path.join(DATA_DIR, DATA_FILE))
df = to_space(df)
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)


def assign_season(date):
    if date.month >= 10:
        return f"{date.year}-{date.year + 1 - 2000:02d}"
    elif date.month <= 5:
        return f"{date.year - 1}-{date.year - 2000:02d}"
    return f"{date.year}-{date.year - 2000:02d}"


df['season'] = df['reference_date'].apply(assign_season)
df = time_key(df)
SEASONS = sorted(df['season'].unique())
ens = df[df['model'].isin(BASE_MODELS)].groupby(['reference_date', 'horizon', 'location', 'season']).agg(
    ensemble_mean=('forecast_median', 'mean'), target_value=('target_value', 'first'), epiweek=('epiweek', 'first')).reset_index()
ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
ens = assign_scale(ens)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']
LOCATIONS = sorted(ens['location'].unique())
print(f"      base = mean of {len(BASE_MODELS)} model(s); extra lag {EXTRA_LAG}; seasons {SEASONS}; {len(ens)} ensemble rows")

lstm_df = pd.read_csv(LSTM_FILE, dtype={'location': str})
lstm_df['reference_date'] = pd.to_datetime(lstm_df['reference_date'])
gat_df = pd.read_csv(GAT_FILE, dtype={'location': str})
gat_df['reference_date'] = pd.to_datetime(gat_df['reference_date'])
ens['location'] = ens['location'].astype(str)
print(f"      LSTM rows {len(lstm_df)} (seasons {sorted(lstm_df['season'].unique())}); GAT rows {len(gat_df)} (seasons {sorted(gat_df['season'].unique())})")


# ------------------------------------------------------------------ rolling recent h0 error (as 23b.compute_rolling_error)
def rolling_recent_error(lookback):
    """Per location: mean h0 ensemble error over the previous `lookback` weeks (time window, shifted by one week).
    Uses only past errors, so it is computed once on the full series. Returns Series indexed by (location, reference_date)."""
    h0 = ens[ens['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].sort_values(['location', 'reference_date'])
    pieces = []
    for loc, g in h0.groupby('location'):
        g = g.set_index('reference_date').sort_index()
        r = g['ensemble_error'].rolling(f'{lookback * 7}D', min_periods=1).mean().shift(1 + EXTRA_LAG)
        pieces.append(pd.DataFrame({'location': loc, 'reference_date': r.index, 'recent_avg_error': r.values}))
    out = pd.concat(pieces, ignore_index=True)
    return out.set_index(['location', 'reference_date'])['recent_avg_error']


ROLL = {lb: rolling_recent_error(lb) for lb in LOOKBACKS}


def ew_lookup(seasons):
    """Mean relative error by (epiweek, horizon) over the given seasons (the Seasonal lookup table)."""
    return ens[ens['season'].isin(seasons)].groupby(['epiweek', 'horizon'])['rel_error'].mean()


def apply_lookup(rows, table):
    idx = pd.MultiIndex.from_arrays([rows['epiweek'].values, rows['horizon'].values])
    return -pd.Series(idx.map(table).values, index=rows.index).fillna(0.0).values * rows['scale'].values


def loc_mae(err, loc):
    """Mean over locations of the per-location mean absolute error (23b's inner criterion)."""
    return pd.Series(np.abs(err)).groupby(loc.values).mean().mean()


def hybrid_correction(target_season, h, lookup_seasons, iv_seasons=None):
    """Seasonal correction for the rows of `target_season` at horizon h.
    Final lookup: lookup_seasons minus target. (lookback, alpha) by inner CV: for iv in iv_seasons (default: the lookup
    seasons other than the target), lookup from lookup_seasons minus {target, iv}, validation on iv. If only one season
    is available for the lookup, inner CV uses two location halves of that season instead.
    Returns (test rows with ew_counter / recent_avg_error / recent_counter / hybrid_correction, lookback, alpha)."""
    train_seasons = [s for s in lookup_seasons if s != target_season]
    test = ens[(ens['season'] == target_season) & (ens['horizon'] == h)].copy()
    if len(test) == 0 or len(train_seasons) == 0:
        return pd.DataFrame(), None, None
    if iv_seasons is None:
        iv_seasons = list(train_seasons)
    folds = []  # (validation rows, lookup table)
    if len(train_seasons) == 1:
        s = train_seasons[0]
        rows_s = ens[(ens['season'] == s) & (ens['horizon'] == h)]
        half_a, half_b = LOCATIONS[0::2], LOCATIONS[1::2]
        for val_locs, fit_locs in ((half_a, half_b), (half_b, half_a)):
            fit = ens[(ens['season'] == s) & ens['location'].isin(fit_locs)]
            folds.append((rows_s[rows_s['location'].isin(val_locs)].copy(), fit.groupby(['epiweek', 'horizon'])['rel_error'].mean()))
    else:
        for iv in iv_seasons:
            rows_iv = ens[(ens['season'] == iv) & (ens['horizon'] == h)].copy()
            if len(rows_iv) == 0:
                continue
            folds.append((rows_iv, ew_lookup([s for s in lookup_seasons if s not in (target_season, iv)])))
    best = (None, None, float('inf'))
    for lb in LOOKBACKS:
        fold_parts = []
        for rows, table in folds:
            ew = apply_lookup(rows, table)
            rec = -pd.Series(pd.MultiIndex.from_arrays([rows['location'].values, rows['reference_date'].values]).map(ROLL[lb]).values).fillna(0.0).values
            fold_parts.append((rows, ew, rec))
        for alpha in ALPHAS:
            maes = []
            for rows, ew, rec in fold_parts:
                corrected = np.clip(rows['ensemble_mean'].values + (1 - alpha) * ew + alpha * rec, 0, None)
                maes.append(loc_mae(corrected - rows['target_value'].values, rows['location']))
            avg = np.mean(maes) if maes else np.nan
            if avg < best[2]:
                best = (lb, alpha, avg)
    lb, alpha, _ = best
    if lb is None:  # no usable inner fold: fall back to 23b's first grid point
        lb, alpha = LOOKBACKS[0], ALPHAS[0]
    test['ew_counter'] = apply_lookup(test, ew_lookup(train_seasons))
    test['recent_avg_error'] = pd.MultiIndex.from_arrays([test['location'].values, test['reference_date'].values]).map(ROLL[lb]).values
    test['recent_counter'] = -test['recent_avg_error'].fillna(0)
    test['hybrid_correction'] = (1 - alpha) * test['ew_counter'] + alpha * test['recent_counter']
    return test, lb, alpha


def component_rows(src, season, h, name):
    r = src[(src['season'] == season) & (src['horizon'] == h)][KEYS + ['counter_raw']].copy()
    return r.rename(columns={'counter_raw': name})


# ------------------------------------------------------------------ outer loop
results, weights_log = [], []
for T in SEASONS:
    train_seasons = [s for s in SEASONS if s != T] if CV_MODE == 'loso' else [s for s in SEASONS if s < T]
    if not train_seasons:
        print(f"  {T}: no training season in {CV_MODE} mode, skipped")
        continue
    for h in [0, 1, 2, 3]:
        hyb_T, lb_T, alpha_T = hybrid_correction(T, h, lookup_seasons=SEASONS if CV_MODE == 'loso' else train_seasons)
        if len(hyb_T) == 0:
            continue
        m = hyb_T.merge(component_rows(lstm_df, T, h, 'lstm_correction'), on=KEYS, how='inner')
        m = m.merge(component_rows(gat_df, T, h, 'gat_correction'), on=KEYS, how='inner')
        if len(m) == 0:
            print(f"  {T} h{h}: no LSTM/GAT rows, skipped")
            continue
        # validation folds for the blend weights: one per training season with LSTM/GAT predictions
        vals = []
        for V in train_seasons:
            if INNER_HONEST:
                hyb_V, _, _ = hybrid_correction(V, h, lookup_seasons=train_seasons)
            else:  # 23b: lookup from all seasons but V (includes T); inner iv = the other training seasons
                hyb_V, _, _ = hybrid_correction(V, h, lookup_seasons=SEASONS, iv_seasons=[s for s in train_seasons if s != V])
            if len(hyb_V) == 0:
                continue
            vm = hyb_V.merge(component_rows(lstm_df, V, h, 'lstm_correction'), on=KEYS, how='inner')
            vm = vm.merge(component_rows(gat_df, V, h, 'gat_correction'), on=KEYS, how='inner')
            if len(vm) == 0:
                continue
            vals.append((vm['ensemble_mean'].values, vm['target_value'].values, vm['location'],
                         vm['hybrid_correction'].values, vm['lstm_correction'].values, vm['gat_correction'].values))
        best_wl, best_wg, best_inner = None, None, float('inf')
        for wl in W_CANDIDATES:
            for wg in W_CANDIDATES:
                wh = 1.0 - wl - wg
                if wh < -0.01:
                    continue
                wh = max(wh, 0.0)
                if ('S' not in ALLOW and wh > 1e-6) or ('T' not in ALLOW and wl > 1e-6) or ('G' not in ALLOW and wg > 1e-6):
                    continue
                maes = []
                for em, y, loc, hy, ls, ga in vals:
                    corrected = np.clip(em + wh * hy + wl * ls + wg * ga, 0, None)
                    maes.append(loc_mae(corrected - y, loc))
                if maes and np.mean(maes) < best_inner:
                    best_inner, best_wl, best_wg = np.mean(maes), wl, wg
        source = f"inner CV on {len(vals)} validation season(s)"
        if best_wl is None:
            best_wl, best_wg, source = 0.0, 0.0, 'no validation season available: Seasonal only'
        best_wh = max(0.0, 1.0 - best_wl - best_wg)
        if CLIP:  # per-branch safeguard: clip c/scale to [-1, 1] before blending (weights were selected on the raw components)
            S = m['scale'].values
            m['blend_correction'] = (best_wh * np.clip(m['hybrid_correction'].values / S, -1, 1) + best_wl * np.clip(m['lstm_correction'].values / S, -1, 1)
                                     + best_wg * np.clip(m['gat_correction'].values / S, -1, 1)) * S
        else:
            m['blend_correction'] = best_wh * m['hybrid_correction'] + best_wl * m['lstm_correction'] + best_wg * m['gat_correction']
        m['corrected'] = (m['ensemble_mean'] + m['blend_correction']).clip(lower=0)
        m['corrected_error'] = m['corrected'] - m['target_value']
        m['w_hybrid'], m['w_lstm'], m['w_gat'] = best_wh, best_wl, best_wg
        results.append(m)
        weights_log.append({'test_season': T, 'horizon': h, 'train_seasons': '+'.join(train_seasons), 'lookback': lb_T, 'alpha': alpha_T,
                            'w_hybrid': round(best_wh, 2), 'w_lstm': round(best_wl, 2), 'w_gat': round(best_wg, 2), 'weights_from': source, 'n_rows': len(m)})
        print(f"  {T} h{h}: lookback {lb_T} alpha {alpha_T:.1f} | w = {best_wh:.1f}/{best_wl:.1f}/{best_wg:.1f} ({source}) | {len(m)} rows")

cols = ['reference_date', 'horizon', 'location', 'season', 'ensemble_mean', 'target_value', 'epiweek', 'ensemble_error', 'scale',
        'rel_error', 'ew_counter', 'recent_avg_error', 'recent_counter', 'hybrid_correction', 'lstm_correction', 'gat_correction',
        'blend_correction', 'corrected', 'corrected_error', 'w_hybrid', 'w_lstm', 'w_gat']
out = pd.concat(results, ignore_index=True)[cols]
out.to_csv(BLEND_OUT, index=False)
wl_path = BLEND_OUT.replace('.csv', '_weights.csv')
pd.DataFrame(weights_log).to_csv(wl_path, index=False)
print(f"[23c] saved {BLEND_OUT} ({len(out)} rows) and {wl_path}; {time.time() - t0:.0f}s")
