# -*- coding: utf-8 -*-
"""Revision 2026-11-17 (R2#12): two-sided Wilcoxon signed-rank p-values for the ILI rows of Table 1 (the hospitalization
rows come from _table1_rows_twosided.py). Same pairing as the submitted table: sub-national = per-region mean
scores (n = 10), national = per-week scores. The one-sided values are printed too, as a check against the submitted table.
usage: python _r4_ili_tests.py"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _ili_blend import load_ili_blend

BASE = os.path.dirname(os.path.abspath(__file__))
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QC = [f"q{q}" for q in QL]
MK = ['season', 'model_week', 'location', 'horizon']


def wis(Q, y):
    w = 0.5 * np.abs(Q[:, 11] - y)
    for i in range(11):
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, 22 - i]
        w = w + (a / 2) * ((hi - lo) + (2 / a) * np.maximum(0, lo - y) + (2 / a) * np.maximum(0, y - hi))
    return w / 11.5


b = load_ili_blend(os.path.join(BASE, 'old_flusight', 'blend_3way_honest.csv'))   # with the overcorrection safeguard
cw = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))[MK + QC].drop_duplicates(MK)
m = b.merge(cw, on=MK, how='inner')
Q = m[QC].values.astype(float)
Qc = np.maximum.accumulate(np.clip(Q + m['blend_correction'].values[:, None], 0, None), axis=1)
y = m['target_value'].values.astype(float)
m['wis_b'], m['wis_s'] = wis(Q, y), wis(Qc, y)
m['mae_b'], m['mae_s'] = np.abs(Q[:, 11] - y), np.abs(Qc[:, 11] - y)


def pf(p):
    return '$<$0.001' if p < 0.001 else f"{p:.3f}"


for scope in ['Sub-national', 'National']:
    for h in range(4):
        d = m[(m['horizon'] == h) & ((m['location'] != 'US National') if scope == 'Sub-national' else (m['location'] == 'US National'))]
        out = []
        for met in ['wis', 'mae']:
            if scope == 'Sub-national':
                g = d.groupby('location')[[met + '_b', met + '_s']].mean()
                x, z = g[met + '_b'].values, g[met + '_s'].values
            else:
                x, z = d[met + '_b'].values, d[met + '_s'].values
            p1 = wilcoxon(x, z, alternative='greater').pvalue
            p2 = wilcoxon(x, z, alternative='two-sided').pvalue
            out.append(f"{met.upper()} imp {100 * (1 - d[met + '_s'].sum() / d[met + '_b'].sum()):5.1f}% n={len(x)} one-sided {pf(p1)} two-sided {pf(p2)}")
        print(f"ILI {scope:12s} h{h}: " + ' | '.join(out))
