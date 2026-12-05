# -*- coding: utf-8 -*-
"""Revision 2026-11-17: score the re-run of the subset-transfer experiment (SI Table S10) on the refreshed data
(correction/subset_mc_transfer_r1, written by 37b with SUBSET_MC_CUTOFF=none). Same computation as
compute_transfer_wis_clip.py (safeguard = each branch's c / S_l clipped to [-1, 1] before the blend; corrected subset
ensemble scored against the uncorrected subset ensemble), with MAE and the win rate added.
usage: python _r4_subset_score.py [dir]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import STATE_POP  # noqa: E402

B = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(B, sys.argv[1] if len(sys.argv) > 1 else os.path.join('correction', 'subset_mc_transfer_r1'))
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QC = [f'q{q}' for q in QL]
MED = 11


def wis(Q, y):
    w = 0.5 * np.abs(Q[:, MED] - y)
    for i in range(11):
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, 22 - i]
        w = w + (a / 2) * ((hi - lo) + (2 / a) * np.maximum(0, lo - y) + (2 / a) * np.maximum(0, y - hi))
    return w / 11.5


def zf(l):
    return l if str(l) == 'US' else str(l).zfill(2)


slog = pd.read_csv(os.path.join(D, 'logs', 'sampling_log.csv'))
scols = [c for c in slog.columns if c.startswith('season::')]
comp = {(int(r['mc_iter']), c.split('::')[1]): str(r[c]).split(';') for _, r in slog.iterrows() for c in scols}
pmq = pd.read_parquet(os.path.join(B, 'data', 'per_model_quantiles.parquet'))
pmq['reference_date'] = pd.to_datetime(pmq['reference_date'])
pmq['location'] = pmq['location'].apply(zf)
files = sorted(glob.glob(os.path.join(D, 'raw', 'mc*.parquet')))
raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
raw['reference_date'] = pd.to_datetime(raw['reference_date'])
raw['location'] = raw['location'].apply(zf)
raw['S'] = raw['location'].map(lambda l: STATE_POP.get(l, 1e5) / 1e5)
print(f"{len(files)} iteration files, {len(raw)} rows; reference dates {raw['reference_date'].min().date()} .. {raw['reference_date'].max().date()}")
recs, chk = [], []
for (mc, season), models in comp.items():
    sr = raw[(raw['mc_iter'] == mc) & (raw['test_season'] == season)]
    if len(sr) == 0:
        continue
    sub_q = pmq[pmq['model'].isin(models)].groupby(['reference_date', 'horizon', 'location'])[QC].mean().reset_index()
    m = sr.merge(sub_q, on=['reference_date', 'horizon', 'location'], how='inner')
    if len(m) == 0:
        continue
    Qb = m[QC].values.astype(float)
    y = m['target'].values.astype(float)
    S = m['S'].values
    base = m['subset_mean_pred'].values
    chk.append(np.nanmean(np.abs(Qb[:, MED] - base)))

    def cK(c):
        return np.clip(c / S, -1, 1) * S
    corr = m['w_hybrid'].values * cK(m['h_pred'].values - base) + m['w_lstm'].values * cK(m['l_pred'].values - base) + m['w_gat'].values * cK(m['g_pred'].values - base)
    Qc = np.maximum.accumulate(np.clip(Qb + corr[:, None], 0, None), axis=1)
    t = m[['mc_iter', 'test_season', 'horizon', 'location']].copy()
    t['wis_b'], t['wis_c'] = wis(Qb, y), wis(Qc, y)
    t['ae_b'], t['ae_c'] = np.abs(Qb[:, MED] - y), np.abs(Qc[:, MED] - y)
    recs.append(t)
R = pd.concat(recs, ignore_index=True)
print(f"self-check |rebuilt subset median - stored subset mean| = {np.mean(chk):.4f} (should be ~0); runs: {R.groupby(['mc_iter', 'test_season']).ngroups}")
# as in the submitted table: location-averaged scores per run, improvement per run, then mean over runs and win rate
g = R.groupby(['mc_iter', 'test_season', 'horizon', 'location'])[['wis_b', 'wis_c', 'ae_b', 'ae_c']].mean().groupby(['mc_iter', 'test_season', 'horizon']).mean().reset_index()
g['wis_imp'] = (1 - g['wis_c'] / g['wis_b']) * 100
g['mae_imp'] = (1 - g['ae_c'] / g['ae_b']) * 100
out = g.groupby('horizon').agg(wis=('wis_imp', 'mean'), mae=('mae_imp', 'mean'), win=('wis_imp', lambda s: 100 * (s > 0).mean()), win_mae=('mae_imp', lambda s: 100 * (s > 0).mean()), n=('wis_imp', 'size'),
                               wis_min=('wis_imp', 'min'), wis_max=('wis_imp', 'max'))
print(out.round(1).to_string())
print('by test season (mean WIS imp %):')
print(g.pivot_table(index='test_season', columns='horizon', values='wis_imp').round(1).to_string())
g.to_csv(os.path.join(B, 'report', 'r4', 'subset_transfer_r1_runs.csv'), index=False)
