# -*- coding: utf-8 -*-
"""Three numbers quoted in the text that no other script prints (final run, leave-one-season-out, five seeds).
1. How often the overcorrection safeguard changes the blended correction, by horizon and by population tercile, and by
   how much it reduces the shift where it is active (Methods).
2. In what share of location-weeks all nine team models, or at least eight of them, submitted a forecast (Supporting
   Information, input features of the networks).
3. By how much the full blend improves on the seasonal branch applied alone, across the sub-national locations, in
   all seasons together and in each season, and in how many of the seeds the difference is positive (Results,
   contribution of the components).
Output: report/text_numbers.csv and a print-out."""
import os

import numpy as np
import pandas as pd

import _common_b3 as C

rows = []

# 1. safeguard: blend of the clipped branches against the blend of the unclipped branches, same weights
per_seed = []
for f in C.LOSO_FILES:
    b = C.load_blend(f)
    raw = b['w_hybrid'] * b['hybrid_correction_raw'] + b['w_lstm'] * b['lstm_correction_raw'] + b['w_gat'] * b['gat_correction_raw']
    b['changed'] = (raw - b['blend_correction']).abs() > 1e-9
    b['reduction'] = (raw.abs() - b['blend_correction'].abs()) / b['scale']
    per_seed.append(b)
sub = per_seed[0][per_seed[0]['location'] != 'US'][['location']].drop_duplicates()
sub['pop'] = sub['location'].map(C.STATE_POP).astype(float)
sub['tercile'] = pd.qcut(sub['pop'], 3, labels=['small', 'medium', 'large']).astype(str)
terc = dict(zip(sub['location'], sub['tercile']))


def seed_mean(fn):
    return float(np.mean([fn(b) for b in per_seed]))


print(f"Safeguard, {len(per_seed)} seeds, {len(per_seed[0])} rows per seed")
v = seed_mean(lambda b: 100 * b['changed'].mean())
rows.append(('safeguard: rows changed, %', 'all', v))
print(f"  rows changed: {v:.1f} %")
for h in range(4):
    v = seed_mean(lambda b: 100 * b.loc[b['horizon'] == h, 'changed'].mean())
    rows.append(('safeguard: rows changed, %', f'h={h}', v))
    print(f"    h={h}: {v:.1f} %")
for t in ['small', 'medium', 'large']:
    v = seed_mean(lambda b: 100 * b.loc[b['location'].map(terc) == t, 'changed'].mean())
    rows.append(('safeguard: rows changed, %', f'population tercile: {t}', v))
    print(f"    population tercile {t}: {v:.1f} %")
v = seed_mean(lambda b: b.loc[b['changed'], 'reduction'].median())
rows.append(('safeguard: median reduction of the shift where active, scale units', 'all', v))
print(f"  median reduction of the shift where active: {v:.2f} scale units")

# 2. number of team models behind each FluSight-ensemble forecast (reference date x horizon x location)
fe = C.model_quantiles('FluSight-ensemble')[C.KEY]
fe = fe[fe['horizon'].isin([0, 1, 2, 3])]
n = pd.Series(0, index=pd.MultiIndex.from_frame(fe))
for m in C.TEAM9:
    k = C.model_quantiles(m)[C.KEY]
    n = n.add(pd.Series(1, index=pd.MultiIndex.from_frame(k)).reindex(n.index).fillna(0))
print(f"\nTeam models per forecast, {len(n)} location-weeks (reference date x horizon x location)")
for label, share in [('all nine', 100 * (n == 9).mean()), ('at least eight', 100 * (n >= 8).mean())]:
    rows.append(('team models available, % of location-weeks', label, float(share)))
    print(f"  {label}: {share:.1f} %")

# 3. full blend against the seasonal branch alone: difference of the two WIS improvements over the FluSight-ensemble
#    (percentage points), sub-national locations, computed in each seed
seasons = ['all'] + sorted(per_seed[0]['season'].unique())
diff = []
for b in per_seed:
    sc = [C.apply_and_score(b[C.KEY + ['season', 'target_value', c]], c) for c in ['blend_correction', 'hybrid_correction']]
    d = {}
    for se in seasons:
        for h in range(4):
            v = [C.imp(m, C.sub(m) & (m['horizon'] == h) & ((m['season'] == se) | (se == 'all'))) for m in sc]
            d[(se, h)] = v[0] - v[1]
    diff.append(d)
diff = pd.DataFrame(diff)
print(f"\nBlend minus seasonal branch alone, WIS improvement in percentage points, sub-national, {len(diff)} seeds")
for se in seasons:
    cells = []
    for h in range(4):
        x = diff[(se, h)]
        rows.append(('blend minus seasonal branch alone, percentage points', f'season {se}, h={h}', float(x.mean())))
        rows.append(('blend minus seasonal branch alone, seeds with a positive difference', f'season {se}, h={h}', float((x > 0).sum())))
        cells.append(f"{x.mean():+5.2f} ({int((x > 0).sum())}/{len(x)})")
    print(f"  {se:8s} h0 to h3 (seeds with a positive difference): " + ' / '.join(cells))

out = os.path.join(C.BASE, 'report', 'text_numbers.csv')
pd.DataFrame(rows, columns=['quantity', 'subset', 'value']).to_csv(out, index=False)
print(f"\nsaved {out}")
