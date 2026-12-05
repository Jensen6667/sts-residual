# -*- coding: utf-8 -*-
"""Batch 3: four-season forecast table (2022-23 added) for the models of the nine-team pool that already submitted to the first
FluSight hub in 2022-23: CMU-TimeSeries, CU-ensemble, MIGHTE-Nsemble, SigSci-TSENS, UVAFluX-Ensemble, CEPH-Rtrend_fluH (the last
from 2022-11-07), plus the FluSight-ensemble of that season. Old format (k wk ahead, Monday forecast_date) -> reference date =
Saturday of that week, horizon = k-1; truth of 2022-23 = the first hub's final values.
Outputs: data/all_forecasts_4s.parquet (same columns as all_forecasts_with_errors.parquet) and data/per_model_quantiles_4s.parquet.
usage: python _b3_build_4s.py"""
import io
import os
import subprocess

import numpy as np
import pandas as pd

import _common_b3 as C

from config import HUB1_CLONE as REPO  # noqa: E402  (clone of the first FluSight hub, see SNAPSHOTS.md)
POOL = ['CMU-TimeSeries', 'CU-ensemble', 'MIGHTE-Nsemble', 'SigSci-TSENS', 'UVAFluX-Ensemble', 'CEPH-Rtrend_fluH']
OLDNAME = {m: m for m in POOL}
OLDNAME['FluSight-ensemble'] = 'Flusight-ensemble'


def git(*a):
    r = subprocess.run(['git', '-C', REPO] + list(a), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace')[:300])
    return r.stdout


truth = pd.read_csv(os.path.join(REPO, 'data-truth', 'truth-Incident Hospitalizations.csv'), dtype={'location': str})
truth['date'] = pd.to_datetime(truth['date'])
truth = truth.rename(columns={'date': 'target_end_date', 'value': 'target_value'})[['target_end_date', 'location', 'target_value']]
wide = []
for new, oldn in OLDNAME.items():
    files = [p for p in git('ls-tree', '--name-only', 'HEAD', f'data-forecasts/{oldn}/').decode().splitlines() if p.endswith('.csv')]
    n = 0
    for p in files:
        d0 = os.path.basename(p)[:10]
        if not ('2022-10-01' <= d0 <= '2023-06-30'):
            continue
        d = pd.read_csv(io.BytesIO(git('show', 'HEAD:' + p)), dtype={'location': str})
        d = d[(d['type'] == 'quantile') & d['target'].astype(str).str.contains('wk ahead inc flu hosp')]
        if d.empty:
            continue
        k = d['target'].str.extract(r'^(\d+) wk')[0].astype(int)
        ted = pd.to_datetime(d['target_end_date'])
        d = pd.DataFrame({'horizon': (k - 1).values, 'target_end_date': ted.values, 'location': d['location'].str.zfill(2).values,
                          'tau': d['quantile'].astype(float).round(3).values, 'value': d['value'].astype(float).values})
        d['reference_date'] = d['target_end_date'] - pd.to_timedelta(7 * d['horizon'], unit='D')
        d = d[d['horizon'].between(0, 3) & d['location'].isin(C.STATE_POP)]
        w = d.pivot_table(index=['reference_date', 'horizon', 'target_end_date', 'location'], columns='tau', values='value', aggfunc='first').reindex(columns=list(C.QL))
        w.columns = C.QCOLS
        w = w.dropna().reset_index()
        w.insert(0, 'model', new)
        wide.append(w)
        n += 1
    print(f"{new}: {n} files of 2022-23", flush=True)
old = pd.concat(wide, ignore_index=True)
assert old['reference_date'].dt.dayofweek.eq(5).all(), 'reference dates must be Saturdays'
old = old.merge(truth, on=['target_end_date', 'location'], how='inner')
p3 = pd.read_parquet(os.path.join(C.BASE, 'data', 'per_model_quantiles.parquet'))
p3['reference_date'] = pd.to_datetime(p3['reference_date'])
p3['target_end_date'] = pd.to_datetime(p3['target_end_date'])
p3['location'] = p3['location'].astype(str).str.zfill(2)
p3 = p3[p3['model'].isin(POOL + ['FluSight-ensemble'])]
pq = pd.concat([old[['model', 'reference_date', 'horizon', 'target_end_date', 'location'] + C.QCOLS], p3[['model', 'reference_date', 'horizon', 'target_end_date', 'location'] + C.QCOLS]], ignore_index=True)
pq.to_parquet(os.path.join(C.BASE, 'data', 'per_model_quantiles_4s.parquet'), index=False)
f3 = C.forecasts()
f3 = f3[f3['model'].isin(POOL + ['FluSight-ensemble'])][['model', 'reference_date', 'horizon', 'target_end_date', 'location', 'forecast_median', 'target_value', 'error']]
o = old[['model', 'reference_date', 'horizon', 'target_end_date', 'location']].copy()
o['forecast_median'] = old['q0.5'].values
o['target_value'] = old['target_value'].values
o['error'] = o['forecast_median'] - o['target_value']
allf = pd.concat([o, f3], ignore_index=True)
allf['horizon'] = allf['horizon'].astype(int)
allf.to_parquet(os.path.join(C.BASE, 'data', 'all_forecasts_4s.parquet'), index=False)
allf['season'] = allf['reference_date'].apply(C.assign_season)
print(allf.groupby(['season', 'model']).agg(rows=('error', 'size'), weeks=('reference_date', 'nunique'), locs=('location', 'nunique')).unstack(0)['weeks'].to_string())
print('saved data/all_forecasts_4s.parquet', len(allf), 'rows; data/per_model_quantiles_4s.parquet', len(pq), 'rows')
