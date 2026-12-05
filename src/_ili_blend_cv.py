# -*- coding: utf-8 -*-
"""ILI three-way blend (Seasonal + LSTM + GAT) with LOSO and forward modes (revision batch 3, 2026-11-11).
LOSO reproduces 31b_old_blend_honest.py's three-way blend exactly (Seasonal branch = old_flusight/hybrid_results.csv; blend
weights on a 0.1 grid by inner CV over the training seasons, location-averaged MAE). Forward (expanding window): for test season T
everything uses only the seasons before T: the Seasonal lookup, its (lookback, alpha) chosen by inner CV over the earlier seasons
(two location halves when only one earlier season exists), and the blend weights chosen on the earlier seasons that have forward
LSTM/GAT predictions (none for the second season -> Seasonal only). The first season is skipped.
The blend is written with the overcorrection safeguard of the paper (each branch's correction / scale limited to [-1, 1] before
blending; weights selected on the unclipped branches) unless STS_CLIP=0. The archived runs of Table S28 store the blend of the
unclipped branches; the scoring scripts apply the safeguard when they read a blend file (_ili_blend.py).
env: STS_CV_MODE=loso|forward, STS_ILI_DIR (directory with lstm_best_results_leakfree.csv / gat_results_leakfree.csv and for the
output blend_3way_honest.csv; default old_flusight), STS_ILI_BLEND_OUT (output file name override), STS_CLIP=1|0."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)
BASE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(BASE, 'old_flusight')
RES = os.environ.get('STS_ILI_DIR') or OLD
MODE = os.environ.get('STS_CV_MODE', 'loso')
CLIP = os.environ.get('STS_CLIP', '1') == '1'
OUTF = os.environ.get('STS_ILI_BLEND_OUT') or os.path.join(RES, 'blend_3way_honest.csv')
MK = ['season', 'model_week', 'location', 'horizon']
LBS = [1, 2, 3, 4, 6, 8]
ALPHAS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
W = np.arange(0, 1.05, 0.1)
prep = pd.read_parquet(os.path.join(OLD, 'old_flusight_prepared.parquet'))
SEASONS = json.load(open(os.path.join(OLD, 'old_config.json')))['seasons']
ens = prep[MK + ['ensemble_value', 'target_value', 'ensemble_error', 'scale', 'epiweek', 'rel_error']].copy()
LOCS = sorted(ens['location'].unique())
lstm = pd.read_csv(os.path.join(RES, 'lstm_best_results_leakfree.csv'))
gat = pd.read_csv(os.path.join(RES, 'gat_results_leakfree.csv'))
print(f"[ili blend] mode={MODE} results={RES} LSTM rows {len(lstm)} GAT rows {len(gat)}")


def locavg(err, loc):
    return pd.Series(np.abs(np.asarray(err))).groupby(np.asarray(loc)).mean().mean()


# rolling mean of the h0 ensemble error within (location, season), shifted by one week, for every lookback
h0 = ens[ens['horizon'] == 0].sort_values(['location', 'season', 'model_week'])
ROLL = {}
for lb in LBS:
    r = h0.groupby(['location', 'season'])['ensemble_error'].transform(lambda s: s.rolling(lb, min_periods=1).mean().shift(1))
    ROLL[lb] = pd.Series(r.values, index=pd.MultiIndex.from_arrays([h0['location'], h0['season'], h0['model_week']]))


def recent(rows, lb):
    v = ROLL[lb].reindex(pd.MultiIndex.from_arrays([rows['location'], rows['season'], rows['model_week']])).values
    return -np.nan_to_num(v, nan=0.0)


def lookup(rows, src):
    t = src.groupby(['epiweek', 'horizon'])['rel_error'].mean()
    v = pd.Series(pd.MultiIndex.from_arrays([rows['epiweek'], rows['horizon']]).map(t), index=rows.index).fillna(0).values
    return -v * rows['scale'].values


def forward_hybrid(T, h):
    """Seasonal correction for season T, horizon h, from the seasons before T only."""
    earlier = [s for s in SEASONS if s < T]
    test = ens[(ens['season'] == T) & (ens['horizon'] == h)].copy()
    if not earlier or test.empty:
        return pd.DataFrame()
    folds = []
    if len(earlier) == 1:
        s = earlier[0]
        for a, b in ((LOCS[0::2], LOCS[1::2]), (LOCS[1::2], LOCS[0::2])):
            vr = ens[(ens['season'] == s) & (ens['horizon'] == h) & ens['location'].isin(b)]
            folds.append((vr, lookup(vr, ens[(ens['season'] == s) & ens['location'].isin(a)])))
    else:
        for iv in earlier:
            vr = ens[(ens['season'] == iv) & (ens['horizon'] == h)]
            folds.append((vr, lookup(vr, ens[ens['season'].isin([s for s in earlier if s != iv])])))
    best = (None, None, float('inf'))
    for lb in LBS:
        recs = [recent(vr, lb) for vr, _ in folds]
        for al in ALPHAS:
            maes = [locavg(np.clip(vr['ensemble_value'].values + (1 - al) * ew + al * rc, 0, None) - vr['target_value'].values, vr['location']) for (vr, ew), rc in zip(folds, recs)]
            if np.mean(maes) < best[2]:
                best = (lb, al, np.mean(maes))
    lb, al, _ = best
    test['hybrid_correction'] = (1 - al) * lookup(test, ens[ens['season'].isin(earlier)]) + al * recent(test, lb)
    test['lb'], test['alpha'] = lb, al
    return test


if MODE == 'loso':
    hyb_all = pd.read_csv(os.path.join(OLD, 'hybrid_results.csv'))
else:
    parts = [forward_hybrid(T, h) for T in SEASONS for h in range(4)]
    hyb_all = pd.concat([p for p in parts if len(p)], ignore_index=True)


def fold(season, h):
    a = hyb_all[(hyb_all['season'] == season) & (hyb_all['horizon'] == h)][MK + ['hybrid_correction', 'ensemble_value', 'target_value', 'ensemble_error', 'scale']]
    m = a.merge(lstm[(lstm['season'] == season) & (lstm['horizon'] == h)][MK + ['counter_raw']].rename(columns={'counter_raw': 'lstm_correction'}), on=MK, how='inner')
    return m.merge(gat[(gat['season'] == season) & (gat['horizon'] == h)][MK + ['counter_raw']].rename(columns={'counter_raw': 'gat_correction'}), on=MK, how='inner')


out, wlog = [], []
for T in SEASONS:
    train = [s for s in SEASONS if s != T] if MODE == 'loso' else [s for s in SEASONS if s < T]
    if not train:
        continue
    for h in range(4):
        m = fold(T, h)
        if MODE == 'forward' and m.empty:      # the neural branches may be missing for a fold: keep the Seasonal rows
            m = hyb_all[(hyb_all['season'] == T) & (hyb_all['horizon'] == h)][MK + ['hybrid_correction', 'ensemble_value', 'target_value', 'ensemble_error', 'scale']].copy()
            m['lstm_correction'] = 0.0
            m['gat_correction'] = 0.0
        if m.empty:
            continue
        vals = [v for v in (fold(V, h) for V in train) if len(v)]
        best_wl, best_wg, best_inner = None, None, float('inf')
        for wl in W:
            for wg in W:
                wh = 1.0 - wl - wg
                if wh < -0.01:
                    continue
                wh = max(wh, 0.0)
                maes = [locavg(np.clip(v['ensemble_value'].values + wh * v['hybrid_correction'].values + wl * v['lstm_correction'].values + wg * v['gat_correction'].values, 0, None)
                               - v['target_value'].values, v['location']) for v in vals]
                if maes and np.mean(maes) < best_inner:
                    best_inner, best_wl, best_wg = np.mean(maes), wl, wg
        if best_wl is None:
            best_wl, best_wg = (0.4, 0.3) if MODE == 'loso' else (0.0, 0.0)
        wh = max(0.0, 1.0 - best_wl - best_wg)
        m = m.copy()
        if CLIP:  # overcorrection safeguard: c / scale of each branch limited to [-1, 1] before blending (weights selected on the unclipped branches)
            S = m['scale'].values
            m['blend_correction'] = (wh * np.clip(m['hybrid_correction'].values / S, -1, 1) + best_wl * np.clip(m['lstm_correction'].values / S, -1, 1)
                                     + best_wg * np.clip(m['gat_correction'].values / S, -1, 1)) * S
        else:
            m['blend_correction'] = wh * m['hybrid_correction'] + best_wl * m['lstm_correction'] + best_wg * m['gat_correction']
        m['corrected'] = (m['ensemble_value'] + m['blend_correction']).clip(lower=0)
        m['corrected_error'] = m['corrected'] - m['target_value']
        m['w_hybrid'], m['w_lstm'], m['w_gat'] = wh, best_wl, best_wg
        out.append(m)
        wlog.append({'test_season': T, 'horizon': h, 'w_hybrid': round(wh, 2), 'w_lstm': round(best_wl, 2), 'w_gat': round(best_wg, 2), 'n_val': len(vals), 'rows': len(m)})
res = pd.concat(out, ignore_index=True)
res.to_csv(OUTF, index=False)
pd.DataFrame(wlog).to_csv(OUTF.replace('.csv', '_weights.csv'), index=False)
print(f"[ili blend] saved {OUTF} ({len(res)} rows)")
