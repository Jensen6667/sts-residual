# -*- coding: utf-8 -*-
"""Simple non-neural correction baselines (R2#6 / R2#19) on the same folds and rows as the STS blend (hospi), scored
like 53_honest_blend_eval.py (shift applied to the FluSight-ensemble quantiles). Deterministic; no seeds.

Baselines per test season (training = the other seasons in loso, the earlier seasons in forward):
  const_h      constant bias per horizon (pooled over locations, population-scaled)
  const_hl     constant bias per horizon and location
  epiweek      epiweek x horizon mean relative error lookup (the Seasonal component's first term)
  ma2 / ma4    shift by minus the mean h0 error of the previous 2 / 4 weeks (per location, one-week lag)
  0.5ma2       the same, halved
  ewma0.5      exponentially weighted h0 error (alpha 0.5, one-week lag); 0.5ewma0.5 halved
  ew+0.5ma2    (epiweek + ma2) / 2 with fixed hyperparameters (the Seasonal component without its inner CV)
usage: STS_TARGET_POOL=team9 STS_SCALE_MODE=pop python _simple_baselines.py
       -> prints + report/simple_baselines_<pool>.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from epiweeks import Week

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_MODELS, TARGET_POOL, DATA_DIR, assign_scale  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
               0.9, 0.95, 0.975, 0.99])
QCOLS = [f'q{q}' for q in QL]
MED = 11
PAIRS = [(i, 22 - i) for i in range(11)]
KEY = ['reference_date', 'horizon', 'location']
BASELINES = ['const_h', 'const_hl', 'epiweek', 'ma2', 'ma4', '0.5ma2', 'ewma0.5', '0.5ewma0.5', 'ew+0.5ma2']


def wis_vec(Q, y):
    w = 0.5 * np.abs(Q[:, MED] - y)
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, j]
        w = w + (a / 2) * ((hi - lo) + (2 / a) * np.maximum(0, lo - y) + (2 / a) * np.maximum(0, y - hi))
    return w / (len(PAIRS) + 0.5)


def assign_season(d):
    if d.month >= 10:
        return f"{d.year}-{d.year + 1 - 2000:02d}"
    if d.month <= 5:
        return f"{d.year - 1}-{d.year - 2000:02d}"
    return f"{d.year}-{d.year - 2000:02d}"


df = pd.read_parquet(os.path.join(DATA_DIR, 'all_forecasts_with_errors.parquet'))
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)
df['season'] = df['reference_date'].apply(assign_season)
SEASONS = sorted(df['season'].unique())
ens = df[df['model'].isin(TARGET_MODELS)].groupby(['reference_date', 'horizon', 'location', 'season']).agg(
    ensemble_mean=('forecast_median', 'mean'), target_value=('target_value', 'first'), epiweek=('epiweek', 'first')).reset_index()
ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
ens = assign_scale(ens)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']
ens['location'] = ens['location'].astype(str).str.zfill(2)

pmq = pd.read_parquet(os.path.join(BASE, 'data', 'per_model_quantiles.parquet'))
fe = pmq[pmq['model'] == 'FluSight-ensemble'].copy()
fe['reference_date'] = pd.to_datetime(fe['reference_date'])
fe['location'] = fe['location'].astype(str).str.zfill(2)
fe = fe[KEY + QCOLS].drop_duplicates(KEY)
rows_ref = pd.read_csv(os.path.join(BASE, 'correction', '_team9_seed0', 'blend_3way_results_honest.csv'), usecols=KEY)
rows_ref['reference_date'] = pd.to_datetime(rows_ref['reference_date'])
rows_ref['location'] = rows_ref['location'].astype(str).str.zfill(2)

# lagged h0-error summaries per location (past weeks only)
h0 = ens[ens['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].sort_values(['location', 'reference_date'])
lag = []
for loc, g in h0.groupby('location'):
    g = g.set_index('reference_date').sort_index()['ensemble_error']
    d = pd.DataFrame({'location': loc, 'reference_date': g.index})
    d['ma2'] = g.rolling('14D', min_periods=1).mean().shift(1).values
    d['ma4'] = g.rolling('28D', min_periods=1).mean().shift(1).values
    d['ewma0.5'] = g.ewm(alpha=0.5).mean().shift(1).values
    lag.append(d)
ens = ens.merge(pd.concat(lag, ignore_index=True), on=['location', 'reference_date'], how='left')

out_rows = []
for mode in ['loso', 'forward']:
    parts = []
    for T in SEASONS:
        train_s = [s for s in SEASONS if s != T] if mode == 'loso' else [s for s in SEASONS if s < T]
        if not train_s:
            continue
        tr = ens[ens['season'].isin(train_s)]
        te = ens[ens['season'] == T].copy()
        bh = tr.groupby('horizon')['rel_error'].mean()
        bhl = tr.groupby(['horizon', 'location'])['rel_error'].mean()
        ew = tr.groupby(['epiweek', 'horizon'])['rel_error'].mean()
        te['const_h'] = -te['horizon'].map(bh).fillna(0) * te['scale']
        te['const_hl'] = -pd.Series(pd.MultiIndex.from_arrays([te['horizon'], te['location']]).map(bhl), index=te.index).fillna(0) * te['scale']
        te['epiweek'] = -pd.Series(pd.MultiIndex.from_arrays([te['epiweek'], te['horizon']]).map(ew), index=te.index).fillna(0) * te['scale']
        for c in ['ma2', 'ma4', 'ewma0.5']:
            te[c] = -te[c].fillna(0)
        te['0.5ma2'] = 0.5 * te['ma2']
        te['0.5ewma0.5'] = 0.5 * te['ewma0.5']
        te['ew+0.5ma2'] = 0.5 * te['epiweek'] + 0.5 * te['ma2']
        for c in BASELINES:  # manuscript safeguard: relative correction clipped to [-1, 1]
            te[c] = te[c].clip(lower=-te['scale'], upper=te['scale'])
        parts.append(te)
    allt = pd.concat(parts, ignore_index=True).merge(rows_ref, on=KEY, how='inner').merge(fe, on=KEY, how='inner')
    Q = allt[QCOLS].values.astype(float)
    y = allt['target_value'].values.astype(float)
    base = wis_vec(Q, y)
    print(f"\n=== {mode}: WIS improvement % vs FE (rows of the team9 blend), h0 / h1 / h2 / h3 ===")
    for c in BASELINES:
        Qc = np.maximum.accumulate((Q + allt[c].values[:, None]).clip(min=0), axis=1)
        w = wis_vec(Qc, y)
        line = f"  {c:12s}"
        for scope, mask in [('Pooled', np.ones(len(allt), bool)), ('National', (allt['location'] == 'US').values), ('Sub-national', (allt['location'] != 'US').values)]:
            vals = []
            for h in range(4):
                mk = mask & (allt['horizon'].values == h)
                v = (1 - w[mk].mean() / base[mk].mean()) * 100
                vals.append(v)
                out_rows.append({'mode': mode, 'baseline': c, 'scope': scope, 'season': 'all', 'horizon': h, 'wis_imp%': v})
            line += f" {scope} " + ' / '.join(f"{v:5.1f}" for v in vals) + " |"
        for se in sorted(allt['season'].unique()):
            for h in range(4):
                mk = (allt['season'].values == se) & (allt['horizon'].values == h)
                out_rows.append({'mode': mode, 'baseline': c, 'scope': 'Pooled', 'season': se, 'horizon': h,
                                 'wis_imp%': (1 - w[mk].mean() / base[mk].mean()) * 100})
        print(line)
    print("  per season (Pooled):")
    o = pd.DataFrame(out_rows)
    o = o[(o['mode'] == mode) & (o['scope'] == 'Pooled') & (o['season'] != 'all')]
    for c in ['const_hl', 'epiweek', '0.5ma2', 'ew+0.5ma2']:
        s = o[o['baseline'] == c].pivot(index='season', columns='horizon', values='wis_imp%')
        print(f"  {c:12s} " + ' | '.join(f"{se}: " + '/'.join(f"{v:.1f}" for v in s.loc[se].values) for se in s.index))

pd.DataFrame(out_rows).to_csv(os.path.join(BASE, 'report', f'simple_baselines_{TARGET_POOL}.csv'), index=False)
print(f"saved report/simple_baselines_{TARGET_POOL}.csv")
