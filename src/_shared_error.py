# -*- coding: utf-8 -*-
"""Direct evidence of shared forecast errors among the nine team models (R2#1-3): pairwise correlation of signed
errors, the share of error variance carried by the first principal component (common component), the implied
equicorrelation rho, the error variance that survives equal-weight averaging, and sign agreement across models.

Rows: hospitalization data, the evaluation window of the final run (reference weeks present in the seed-0 blend file),
h = 0..3, locations as in the paper (Sub-national = 52 without US; National = US), complete cases only (all nine
models submitted). Errors are signed log-scale errors log(f+1) - log(y+1) ('log'); the population-scaled error
(f-y)/(pop/1e5) used by the method ('rel') is computed alongside.

usage: STS_TARGET_POOL=team9 STS_SCALE_MODE=pop python _shared_error.py correction/_team9_gat1l_seed0/blend_3way_results_honest.csv
outputs: report/shared_error_team9.csv, report/tab_shared_error_rows.tex
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import TARGET_MODELS  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
blend = pd.read_csv(sys.argv[1], dtype={'location': str})
blend['reference_date'] = pd.to_datetime(blend['reference_date'])
blend['location'] = blend['location'].str.zfill(2)
window = blend[['reference_date', 'season']].drop_duplicates()
scale = blend.groupby('location')['scale'].first()

f = pd.read_parquet(os.path.join(BASE, 'data', 'all_forecasts_with_errors.parquet'))
f['reference_date'] = pd.to_datetime(f['reference_date'])
f['location'] = f['location'].astype(str).str.zfill(2)
f = f[f['model'].isin(TARGET_MODELS) & f['horizon'].between(0, 3) & f['location'].isin(scale.index)]
f = f.merge(window, on='reference_date', how='inner')
f['log'] = np.log1p(f['forecast_median']) - np.log1p(f['target_value'])
f['rel'] = (f['forecast_median'] - f['target_value']) / f['location'].map(scale)
M = len(TARGET_MODELS)
print(f"{M} team models; window {window['reference_date'].min().date()} .. {window['reference_date'].max().date()}; rows {len(f)}")


def analyse(sub, col):
    W = sub.pivot_table(index=['reference_date', 'location'], columns='model', values=col)
    W = W.dropna()
    X = W.values
    n = len(W)
    C = np.corrcoef(X, rowvar=False)
    iu = np.triu_indices(M, 1)
    pair = C[iu]
    lam = np.sort(np.linalg.eigvalsh(C))[::-1]
    pc1 = lam[0] / M
    rho_eq = (lam[0] - 1) / (M - 1)
    common = X.mean(axis=1)
    surv = common.var() / X.var(axis=0).mean()
    sgn = np.sign(X)
    unan = ((sgn > 0).all(axis=1) | (sgn < 0).all(axis=1)).mean()
    p_pos = (X > 0).mean(axis=0)
    unan_ind = np.prod(p_pos) + np.prod(1 - p_pos)
    return {'n': n, 'rho_mean': pair.mean(), 'rho_median': np.median(pair), 'rho_min': pair.min(), 'rho_max': pair.max(),
            'pc1_share': pc1, 'rho_equicorr': rho_eq, 'var_surviving': surv, 'var_surviving_indep': 1 / M,
            'unanimous_sign': unan, 'unanimous_sign_indep': unan_ind}


rows = []
for scope, sub in [('Sub-national', f[f['location'] != 'US']), ('National', f[f['location'] == 'US'])]:
    for season in ['all'] + sorted(sub['season'].unique()):
        ss = sub if season == 'all' else sub[sub['season'] == season]
        for h in range(4):
            for col in ['log', 'rel']:
                r = analyse(ss[ss['horizon'] == h], col)
                r.update({'scope': scope, 'season': season, 'horizon': h, 'error': col})
                rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(BASE, 'report', 'shared_error_team9.csv'), index=False)

print("\nscope / season / h / error: n | pairwise rho mean (median, min-max) | PC1 share | equicorr rho | var surviving averaging (indep 1/M) | unanimous sign (indep)")
for _, r in res.iterrows():
    if r['error'] == 'log' or r['season'] == 'all':
        print(f"  {r['scope']:13s} {r['season']:8s} h{int(r['horizon'])} {r['error']:3s}: n={int(r['n']):5d} | rho {r['rho_mean']:.2f} ({r['rho_median']:.2f}, {r['rho_min']:.2f}-{r['rho_max']:.2f}) | "
              f"PC1 {100*r['pc1_share']:4.1f}% | rho_eq {r['rho_equicorr']:.2f} | surv {r['var_surviving']:.2f} ({r['var_surviving_indep']:.2f}) | unan {100*r['unanimous_sign']:4.1f}% ({100*r['unanimous_sign_indep']:4.1f}%)")

tex = []
for scope in ['Sub-national', 'National']:
    for season in ['all'] + sorted(f['season'].unique()):
        for h in range(4):
            r = res[(res['scope'] == scope) & (res['season'] == season) & (res['horizon'] == h) & (res['error'] == 'log')].iloc[0]
            lead = f"\\multirow{{16}}{{*}}{{{scope}}}" if (season == 'all' and h == 0) else ""
            slab = f"\\multirow{{4}}{{*}}{{{'All seasons' if season == 'all' else season.replace('-', '--')}}}" if h == 0 else ""
            tex.append(f"{lead} & {slab} & {h} & {int(r['n'])} & {r['rho_mean']:.2f} & {r['rho_min']:.2f}--{r['rho_max']:.2f} & {100*r['pc1_share']:.0f} & "
                       f"{r['rho_equicorr']:.2f} & {r['var_surviving']:.2f} & {100*r['unanimous_sign']:.0f} ({100*r['unanimous_sign_indep']:.1f}) \\\\")
    if scope == 'Sub-national':
        tex.append("\\midrule")
open(os.path.join(BASE, 'report', 'tab_shared_error_rows.tex'), 'w', encoding='utf-8').write("\n".join(tex))
print("\nwritten: report/shared_error_team9.csv, report/tab_shared_error_rows.tex")
