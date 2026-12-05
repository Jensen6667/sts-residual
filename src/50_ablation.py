# -*- coding: utf-8 -*-
"""S7 Ablation - 6 + 1 configs of STS-Residual (leak-free, perf-table-consistent).

For each config we re-blend the cached per-branch corrections (Seasonal
c_S = hybrid_correction, Temporal c_T = lstm_correction, Spatial
c_G = gat_correction) with restricted weights chosen by inner LOSO CV on a
0.05 simplex, apply the blended correction to the OFFICIAL ensemble's full
23-quantile vector (FluSight-ensemble for hospi, CW for ILI), clip >= 0 and
monotonise, and score MAE on the corrected median -- exactly the evaluation
used in 53_honest_blend_eval.py, pooled over all location-weeks. The "Full"
config therefore reproduces the headline perf tables S4/S5.

Leak-free sources: correction/blend_3way_results_honest.csv (hospi),
old_flusight/blend_3way_honest.csv (ILI). The ILI block applies the overcorrection
safeguard of the paper (_ili_blend.py): weights are selected on the unclipped
branches and every configuration is scored with the branches limited to +-1.

Output: report/ablation_results.csv + printout.
"""
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from _ili_blend import load_ili_blend

BASE = os.path.dirname(__file__)
OUT_CSV = os.path.join(BASE, 'report', 'ablation_results.csv')

QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
               0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
               0.95, 0.975, 0.99])
QCOLS = [f'q{q}' for q in QL]
MED = 11  # QL[11] == 0.5

CONFIGS = ['S only', 'T only', 'G only', 'S+T', 'S+G', 'T+G', 'Full (paper)']
GRID = np.arange(0, 1.001, 0.05)


def _candidate_weights(cfg):
    if cfg == 'S only': return [(1.0, 0.0, 0.0)]
    if cfg == 'T only': return [(0.0, 1.0, 0.0)]
    if cfg == 'G only': return [(0.0, 0.0, 1.0)]
    if cfg == 'S+T':    return [(w, 1.0 - w, 0.0) for w in GRID]
    if cfg == 'S+G':    return [(w, 0.0, 1.0 - w) for w in GRID]
    if cfg == 'T+G':    return [(0.0, w, 1.0 - w) for w in GRID]
    if cfg == 'Full (paper)':
        return [(a, b, 1.0 - a - b) for a in GRID for b in GRID
                if -1e-9 <= 1.0 - a - b <= 1 + 1e-9]
    raise ValueError(cfg)


def run_dataset(tag, merged, season_col):
    """merged: QCOLS + hybrid/lstm/gat_correction + target_value + season +
    horizon, already merged with the official ensemble's quantiles."""
    seasons = sorted(merged[season_col].unique())
    horizons = sorted(merged['horizon'].unique())
    Q = merged[QCOLS].values.astype(float)
    cS = merged['hybrid_correction'].fillna(0).values.astype(float)
    cT = merged['lstm_correction'].fillna(0).values.astype(float)
    cG = merged['gat_correction'].fillna(0).values.astype(float)
    cB = merged['blend_correction'].fillna(0).values.astype(float)
    # With the overcorrection safeguard (ILI block) the weights are selected on the unclipped branches (columns *_raw)
    # and the test season is scored with the clipped ones, as in the main pipeline.
    raw = {c: merged[c + '_raw'].fillna(0).values.astype(float) if c + '_raw' in merged.columns else v
           for c, v in [('hybrid_correction', cS), ('lstm_correction', cT), ('gat_correction', cG)]}
    y = merged['target_value'].values.astype(float)
    seas = merged[season_col].values
    hor = merged['horizon'].values
    mae_orig_all = np.abs(Q[:, MED] - y)

    def corr_mae(idx, w, select=False):
        b = (raw['hybrid_correction'], raw['lstm_correction'], raw['gat_correction']) if select else (cS, cT, cG)
        c = w[0] * b[0][idx] + w[1] * b[1][idx] + w[2] * b[2][idx]
        Qc = np.maximum.accumulate(np.clip(Q[idx] + c[:, None], 0, None), axis=1)
        return np.abs(Qc[:, MED] - y[idx])

    rows = []
    for cfg in CONFIGS:
        if cfg == 'Full (paper)':
            # deployed paper blend (blend_correction is already LOSO-selected);
            # evaluate exactly like 53_honest_blend_eval.py -> reproduces S4/S5.
            for h in horizons:
                idx = np.where(hor == h)[0]
                if idx.size == 0:
                    continue
                Qc = np.maximum.accumulate(
                    np.clip(Q[idx] + cB[idx][:, None], 0, None), axis=1)
                mc = np.abs(Qc[:, MED] - y[idx]).mean()
                mo = mae_orig_all[idx].mean()
                rows.append({'dataset': tag, 'config': cfg, 'horizon': int(h),
                             'mae_imp%': (1 - mc / mo) * 100 if mo > 0 else 0.0})
            continue
        cand = _candidate_weights(cfg)
        per_h_corr = {h: [] for h in horizons}
        per_h_orig = {h: [] for h in horizons}
        for test_s in seasons:                       # outer LOSO
            for h in horizons:
                test_idx = np.where((seas == test_s) & (hor == h))[0]
                if test_idx.size == 0:
                    continue
                best_w = cand[0]
                if len(cand) > 1:                    # inner-CV weight pick
                    val_idx = np.where((seas != test_s) & (hor == h))[0]
                    if val_idx.size:
                        best = np.inf
                        for w in cand:
                            mm = corr_mae(val_idx, w, select=True).mean()
                            if mm < best:
                                best, best_w = mm, w
                per_h_corr[h].extend(corr_mae(test_idx, best_w))
                per_h_orig[h].extend(mae_orig_all[test_idx])
        for h in horizons:
            if not per_h_corr[h]:
                continue
            mc, mo = np.mean(per_h_corr[h]), np.mean(per_h_orig[h])
            rows.append({'dataset': tag, 'config': cfg, 'horizon': int(h),
                         'mae_imp%': (1 - mc / mo) * 100 if mo > 0 else 0.0})
    return rows


# -- Hospi: official ensemble = FluSight-ensemble ----------------------------
# First-version block. In the revised paper the hospitalization block of the ablation table comes from
# _r4_ablation.sh + _r4_ablation_score.py; this block runs only if a blend file is placed at the path below.
HOSPI_BLEND = os.path.join(BASE, 'correction', 'blend_3way_results_honest.csv')
all_rows = []
if os.path.exists(HOSPI_BLEND):
    print('=== HOSPI ===')
    bh = pd.read_csv(HOSPI_BLEND)
    bh['reference_date'] = pd.to_datetime(bh['reference_date'])
    bh['location'] = bh['location'].astype(str).str.zfill(2)
    pmq = pd.read_parquet(os.path.join(BASE, 'data', 'per_model_quantiles.parquet'))
    fe = pmq[pmq['model'] == 'FluSight-ensemble'].copy()
    fe['reference_date'] = pd.to_datetime(fe['reference_date'])
    fe['location'] = fe['location'].astype(str).str.zfill(2)
    mh = bh[['reference_date', 'horizon', 'location', 'season', 'target_value',
             'hybrid_correction', 'lstm_correction', 'gat_correction',
             'blend_correction']].merge(
        fe[['reference_date', 'horizon', 'location'] + QCOLS],
        on=['reference_date', 'horizon', 'location'], how='inner')
    all_rows += run_dataset('Hospi', mh, 'season')
else:
    print('=== HOSPI === skipped (no correction/blend_3way_results_honest.csv); ILI block only')

# -- ILI: official ensemble = CW ---------------------------------------------
print('=== ILI ===')
bi = load_ili_blend(os.path.join(BASE, 'old_flusight', 'blend_3way_honest.csv'))   # with the overcorrection safeguard
cw = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))
cwq = cw[['season', 'model_week', 'location', 'horizon'] + QCOLS].drop_duplicates(
    ['season', 'model_week', 'location', 'horizon'])
mi = bi[['season', 'model_week', 'location', 'horizon', 'target_value',
         'hybrid_correction', 'lstm_correction', 'gat_correction',
         'hybrid_correction_raw', 'lstm_correction_raw', 'gat_correction_raw',
         'blend_correction']].merge(
    cwq, on=['season', 'model_week', 'location', 'horizon'], how='inner')

all_rows += run_dataset('ILI', mi, 'season')
df_out = pd.DataFrame(all_rows)
df_out.to_csv(OUT_CSV, index=False)
print('Saved', OUT_CSV)

pv = df_out.pivot_table(index=['dataset', 'config'], columns='horizon',
                        values='mae_imp%').round(1)
pv.columns = [f'h={h}' for h in pv.columns]
pv['mean'] = pv.mean(axis=1).round(1)
print()
print(pv.to_string())
