# -*- coding: utf-8 -*-
"""Evaluate honest leak-free STS-Residual blend.

Loads the honest blend correction (LSTM h0-lookback + GAT shift-h+1 +
Seasonal) and applies it to the OFFICIAL ensemble (FluSight-ensemble for
hospi, CW for ILI); computes WIS, MAE, and 50/80/95% coverage vs the
official ensemble.

Compares directly with the leaky main paper numbers.

Output: report/honest_blend_eval.csv  + printout.
"""
import os
import numpy as np
import pandas as pd

from _ili_blend import load_ili_blend

BASE = os.path.dirname(__file__)
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
               0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
               0.95, 0.975, 0.99])
QCOLS = [f'q{q}' for q in QL]
MED = 11
PAIRS = [(i, 22 - i) for i in range(11)]


def wis_vec(Q, y):
    ae = np.abs(Q[:, MED] - y)
    w = 0.5 * ae
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, j]
        w = w + (a / 2) * ((hi - lo)
                          + (2 / a) * np.maximum(0, lo - y)
                          + (2 / a) * np.maximum(0, y - hi))
    return w / (len(PAIRS) + 0.5)


# -- Hospi -----------------------------------------------------------
def eval_hospi(blend_csv, tag):
    blend = pd.read_csv(os.path.join(BASE, 'correction', blend_csv))
    blend['reference_date'] = pd.to_datetime(blend['reference_date'])
    blend['location'] = blend['location'].astype(str).str.zfill(2)

    pmq = pd.read_parquet(os.path.join(BASE, 'data', 'per_model_quantiles.parquet'))
    fe = pmq[pmq['model'] == 'FluSight-ensemble'].copy()
    fe['reference_date'] = pd.to_datetime(fe['reference_date'])
    fe['location'] = fe['location'].astype(str).str.zfill(2)

    m = blend[['reference_date', 'horizon', 'location', 'target_value',
               'blend_correction']].merge(
        fe[['reference_date', 'horizon', 'location'] + QCOLS],
        on=['reference_date', 'horizon', 'location'], how='inner')

    Q_orig = m[QCOLS].values.astype(float)
    Q_corr = np.maximum.accumulate(
        (Q_orig + m['blend_correction'].values.reshape(-1, 1)).clip(min=0), axis=1)
    y = m['target_value'].values.astype(float)
    m['wis_orig'] = wis_vec(Q_orig, y)
    m['wis_corr'] = wis_vec(Q_corr, y)
    m['mae_orig'] = np.abs(Q_orig[:, MED] - y)
    m['mae_corr'] = np.abs(Q_corr[:, MED] - y)
    for cv_name, lo_i, hi_i in [('cov50', 6, 16), ('cov80', 3, 19), ('cov95', 1, 21)]:
        m[f'{cv_name}_orig'] = ((Q_orig[:, lo_i] <= y) & (y <= Q_orig[:, hi_i])).astype(float)
        m[f'{cv_name}_corr'] = ((Q_corr[:, lo_i] <= y) & (y <= Q_corr[:, hi_i])).astype(float)

    # Pooled + National
    rows = []
    for scope_name, scope_df in [('Pooled', m), ('National', m[m['location'] == 'US']), ('Sub-national', m[m['location'] != 'US'])]:
        g = scope_df.groupby('horizon').agg(
            wis_orig=('wis_orig', 'mean'), wis_corr=('wis_corr', 'mean'),
            mae_orig=('mae_orig', 'mean'), mae_corr=('mae_corr', 'mean'),
            cov50_orig=('cov50_orig', 'mean'), cov50_corr=('cov50_corr', 'mean'),
            cov80_orig=('cov80_orig', 'mean'), cov80_corr=('cov80_corr', 'mean'),
            cov95_orig=('cov95_orig', 'mean'), cov95_corr=('cov95_corr', 'mean'),
        ).reset_index()
        g['wis_imp%'] = (1 - g['wis_corr'] / g['wis_orig']) * 100
        g['mae_imp%'] = (1 - g['mae_corr'] / g['mae_orig']) * 100
        g['scope'] = scope_name
        g['tag'] = tag
        g['dataset'] = 'hospi'
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


# -- ILI -------------------------------------------------------------
def eval_ili(blend_csv, tag):
    blend = load_ili_blend(os.path.join(BASE, 'old_flusight', blend_csv))   # with the overcorrection safeguard
    cw = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))
    keep = ['season', 'model_week', 'location', 'horizon'] + QCOLS
    cw_q = cw[keep].drop_duplicates(['season', 'model_week', 'location', 'horizon'])

    m = blend[['season', 'model_week', 'location', 'horizon', 'target_value',
               'blend_correction']].merge(
        cw_q, on=['season', 'model_week', 'location', 'horizon'], how='inner')

    Q_orig = m[QCOLS].values.astype(float)
    Q_corr = np.maximum.accumulate(
        (Q_orig + m['blend_correction'].values.reshape(-1, 1)).clip(min=0), axis=1)
    y = m['target_value'].values.astype(float)
    m['wis_orig'] = wis_vec(Q_orig, y)
    m['wis_corr'] = wis_vec(Q_corr, y)
    m['mae_orig'] = np.abs(Q_orig[:, MED] - y)
    m['mae_corr'] = np.abs(Q_corr[:, MED] - y)
    for cv_name, lo_i, hi_i in [('cov50', 6, 16), ('cov80', 3, 19), ('cov95', 1, 21)]:
        m[f'{cv_name}_orig'] = ((Q_orig[:, lo_i] <= y) & (y <= Q_orig[:, hi_i])).astype(float)
        m[f'{cv_name}_corr'] = ((Q_corr[:, lo_i] <= y) & (y <= Q_corr[:, hi_i])).astype(float)

    rows = []
    for scope_name, scope_df in [('Pooled', m), ('National', m[m['location'] == 'US National']), ('Sub-national', m[m['location'] != 'US National'])]:
        g = scope_df.groupby('horizon').agg(
            wis_orig=('wis_orig', 'mean'), wis_corr=('wis_corr', 'mean'),
            mae_orig=('mae_orig', 'mean'), mae_corr=('mae_corr', 'mean'),
            cov50_orig=('cov50_orig', 'mean'), cov50_corr=('cov50_corr', 'mean'),
            cov80_orig=('cov80_orig', 'mean'), cov80_corr=('cov80_corr', 'mean'),
            cov95_orig=('cov95_orig', 'mean'), cov95_corr=('cov95_corr', 'mean'),
        ).reset_index()
        g['wis_imp%'] = (1 - g['wis_corr'] / g['wis_orig']) * 100
        g['mae_imp%'] = (1 - g['mae_corr'] / g['mae_orig']) * 100
        g['scope'] = scope_name
        g['tag'] = tag
        g['dataset'] = 'ili'
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


# Run both leaky (existing) and honest comparisons
results = []
print('=== HOSPI ===')
try:
    results.append(eval_hospi('blend_3way_results.csv', 'leaky'))
except FileNotFoundError as e:
    print('  skipping leaky:', e)
try:
    results.append(eval_hospi('blend_3way_results_honest.csv', 'honest'))
except FileNotFoundError as e:
    print('  skipping honest:', e)

print('\n=== ILI ===')
try:
    results.append(eval_ili('blend_3way.csv', 'leaky'))
except FileNotFoundError as e:
    print('  skipping leaky:', e)
try:
    results.append(eval_ili('blend_3way_honest.csv', 'honest'))
except FileNotFoundError as e:
    print('  skipping honest:', e)
try:
    results.append(eval_ili('blend_3way_9m.csv', '9m (cleaner pool)'))
except FileNotFoundError as e:
    print('  skipping 9m:', e)

if results:
    all_df = pd.concat(results, ignore_index=True)
    print('\n=== FULL BLEND WIS/MAE imp% (correction applied to OFFICIAL ensemble) ===')
    pv = all_df.pivot_table(
        index=['dataset', 'scope', 'horizon'], columns='tag',
        values=['wis_imp%', 'mae_imp%']
    ).round(2)
    print(pv.to_string())
    all_df.to_csv(os.path.join(BASE, 'report', 'honest_blend_eval.csv'), index=False)
    print('\nSaved report/honest_blend_eval.csv')
