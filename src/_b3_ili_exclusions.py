# -*- coding: utf-8 -*-
"""Batch 3 (R2#21, R4#5): how many ILI forecasts the preprocessing removes. Same file scan as 27c_per_model_quantiles_ili.py:
criterion 1 = the binned distribution's total probability outside [0.9, 1.1]; criterion 2 = season x location x horizon cells of a
model with fewer than five valid weekly submissions. Also the number of missing weeks per model-season.
Outputs report/batch3/ili_exclusions_by_model.csv, ili_exclusions_by_season.csv."""
import glob
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
COMP = os.environ.get("STS_ILI_COMPONENT_DIR", os.path.join(os.environ.get("STS_ILI_ARCHIVE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cdc-flusight-ensemble")), "model-forecasts", "component-models"))
cfg = json.load(open(os.path.join(BASE, 'old_flusight', 'old_config.json')))
MODELS, SEASONS, LOCS = cfg['models'], cfg['seasons'], cfg['locations']
TM = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}
rows = []
for model in MODELS:
    for fp in sorted(glob.glob(os.path.join(COMP, model, '*.csv'))):
        b = os.path.basename(fp).split('-')
        ew, year = int(b[0].replace('EW', '')), int(b[1])
        s = f"{year}/{year + 1}" if ew >= 40 else f"{year - 1}/{year}" if ew <= 20 else None
        if s not in SEASONS:
            continue
        try:
            df = pd.read_csv(fp, low_memory=False)
        except Exception:
            rows.append({'model': model, 'season': s, 'ew': ew, 'location': '(file unreadable)', 'horizon': -1, 'psum': np.nan})
            continue
        df.columns = [c.lower() for c in df.columns]
        d = df[(df['type'] == 'Bin') & df['target'].isin(TM) & df['location'].isin(LOCS)].copy()
        d['value'] = pd.to_numeric(d['value'], errors='coerce')
        g = d.groupby(['location', 'target'])['value'].sum().reset_index()
        for loc, t, ps in zip(g['location'], g['target'], g['value']):
            rows.append({'model': model, 'season': s, 'ew': ew, 'location': loc, 'horizon': TM[t], 'psum': ps})
R = pd.DataFrame(rows)
R = R[R['horizon'] >= 0]
R['bad_mass'] = (R['psum'] < 0.9) | (R['psum'] > 1.1)
valid = R[~R['bad_mass']]
cell = valid.groupby(['model', 'season', 'location', 'horizon']).size().rename('n_valid').reset_index()
R = R.merge(cell, on=['model', 'season', 'location', 'horizon'], how='left')
R['n_valid'] = R['n_valid'].fillna(0)
R['thin_cell'] = (~R['bad_mass']) & (R['n_valid'] < 5)
weeks_in_season = R.groupby('season')['ew'].nunique()
print(f"forecast distributions scanned: {len(R):,} (21 models x 7 seasons x 11 locations x 4 horizons x weeks)")
print(f"criterion 1 (probability mass outside [0.9, 1.1]): {int(R['bad_mass'].sum()):,} = {100 * R['bad_mass'].mean():.2f}%")
print(f"criterion 2 (cell with < 5 valid weeks): {int(R['thin_cell'].sum()):,} forecasts in {int((cell['n_valid'] < 5).sum())} of {len(cell)} model-season-location-horizon cells")
bm = R.groupby('model').agg(n=('psum', 'size'), bad_mass=('bad_mass', 'sum'), thin=('thin_cell', 'sum')).reset_index()
bm['kept'] = bm['n'] - bm['bad_mass'] - bm['thin']
bs = R.groupby('season').agg(n=('psum', 'size'), bad_mass=('bad_mass', 'sum'), thin=('thin_cell', 'sum')).reset_index()
bm.to_csv(os.path.join(BASE, 'report', 'batch3', 'ili_exclusions_by_model.csv'), index=False)
bs.to_csv(os.path.join(BASE, 'report', 'batch3', 'ili_exclusions_by_season.csv'), index=False)
print('by season:'); print(bs.to_string(index=False))
print('models with any exclusion:'); print(bm[(bm['bad_mass'] > 0) | (bm['thin'] > 0)].to_string(index=False))
# missing weekly submissions per model-season (R4#5)
wk = R.groupby(['model', 'season'])['ew'].nunique().unstack('season').reindex(index=MODELS, columns=SEASONS).fillna(0)
miss = (weeks_in_season.reindex(SEASONS).values[None, :] - wk.values)
print(f"weeks per season with any submission: {weeks_in_season.reindex(SEASONS).to_dict()}")
print(f"missing weeks per model-season: mean {miss.mean():.2f}, median {np.median(miss):.0f}, IQR {np.percentile(miss, 25):.0f}-{np.percentile(miss, 75):.0f}, max {miss.max():.0f}; model-seasons with no submission at all: {int((wk.values == 0).sum())} of {wk.size}")
