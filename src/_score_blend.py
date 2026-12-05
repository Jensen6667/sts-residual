# -*- coding: utf-8 -*-
"""Score one or more blend files like 53_honest_blend_eval.py (correction added to the FluSight-ensemble quantiles):
WIS improvement % vs FE by horizon, Pooled / National / Sub-national, overall and per season; optionally for the
Seasonal part alone (--hybrid).
usage: python _score_blend.py [--hybrid] [--window 2026-03-07] file1.csv [file2.csv ...]
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
               0.9, 0.95, 0.975, 0.99])
QCOLS = [f'q{q}' for q in QL]
MED = 11
PAIRS = [(i, 22 - i) for i in range(11)]
KEY = ['reference_date', 'horizon', 'location']


def wis_vec(Q, y):
    w = 0.5 * np.abs(Q[:, MED] - y)
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, j]
        w = w + (a / 2) * ((hi - lo) + (2 / a) * np.maximum(0, lo - y) + (2 / a) * np.maximum(0, y - hi))
    return w / (len(PAIRS) + 0.5)


_FE = None


def fe_quantiles():
    global _FE
    if _FE is None:
        pmq = pd.read_parquet(os.path.join(BASE, 'data', 'per_model_quantiles.parquet'))
        fe = pmq[pmq['model'] == 'FluSight-ensemble'].copy()
        fe['reference_date'] = pd.to_datetime(fe['reference_date'])
        fe['location'] = fe['location'].astype(str).str.zfill(2)
        _FE = fe[KEY + QCOLS].drop_duplicates(KEY)
    return _FE


def score_file(path, col='blend_correction', window=None):
    b = pd.read_csv(path)
    b['reference_date'] = pd.to_datetime(b['reference_date'])
    b['location'] = b['location'].astype(str).str.zfill(2)
    if window:
        b = b[b['reference_date'] <= window]
    m = b[KEY + ['season', 'target_value', col]].merge(fe_quantiles(), on=KEY, how='inner')
    Q = m[QCOLS].values.astype(float)
    y = m['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + m[col].values[:, None]).clip(min=0), axis=1)
    m['wis_o'] = wis_vec(Q, y)
    m['wis_c'] = wis_vec(Qc, y)
    return m


def imp(m, scope, by):
    d = {'Pooled': m, 'National': m[m['location'] == 'US'], 'Sub-national': m[m['location'] != 'US']}[scope]
    g = d.groupby(by).agg(o=('wis_o', 'mean'), c=('wis_c', 'mean'))
    return (1 - g['c'] / g['o']) * 100


def fmt(s):
    return ' / '.join(f"{v:5.1f}" for v in s.values)


def report(path, col='blend_correction', window=None, label=None):
    m = score_file(path, col, window)
    name = label or os.path.relpath(path, BASE)
    print(f"{name}  [{col}{', <= ' + window if window else ''}]  n(h0)={int((m['horizon'] == 0).sum())}")
    print(f"   all      Pooled {fmt(imp(m, 'Pooled', 'horizon'))} | National {fmt(imp(m, 'National', 'horizon'))} | Sub {fmt(imp(m, 'Sub-national', 'horizon'))}")
    for se in sorted(m['season'].unique()):
        p = imp(m, 'Pooled', ['season', 'horizon']).loc[se]
        n = imp(m, 'National', ['season', 'horizon']).loc[se]
        print(f"   {se}  Pooled {fmt(p)} | National {fmt(n)}")
    return m


if __name__ == '__main__':
    args = sys.argv[1:]
    col = 'blend_correction'
    window = None
    if '--hybrid' in args:
        args.remove('--hybrid')
        col = 'hybrid_correction'
    if '--window' in args:
        i = args.index('--window')
        window = args[i + 1]
        del args[i:i + 2]
    print('WIS improvement % vs FluSight-ensemble, h0 / h1 / h2 / h3')
    for p in args:
        report(p, col, window)
