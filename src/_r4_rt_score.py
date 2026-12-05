# -*- coding: utf-8 -*-
"""Revision 2026-11-17: real-time (backfill) robustness re-run with the final configuration (nine-team target, GAT fixed,
five seeds, 2025-26 to its end). Chains rt2425 / rt2526 (variants/rt.txt): the held-out season's residual features are
computed against FIRST-RELEASED observations, the training seasons keep finalized values. The corrected FluSight-ensemble
of each held-out season is scored against first-released and against finalized targets (SI Table S11).
usage: python _r4_rt_score.py"""
import glob
import os

import numpy as np
import pandas as pd

import _common_b3 as C

BS = chr(92)
obs = pd.read_parquet(os.path.join(C.BASE, 'data', 'realtime_obs.parquet'))[['location', 'target_end_date', 'first_release']]
obs['target_end_date'] = pd.to_datetime(obs['target_end_date'])
obs['location'] = obs['location'].astype(str).str.zfill(2)
fin = C.forecasts()[['location', 'target_end_date', 'target_value']].drop_duplicates(['location', 'target_end_date']).rename(columns={'target_value': 'final'})
tdate = C.forecasts()[C.KEY + ['target_end_date']].drop_duplicates(C.KEY)

res = {}
for tag, season in [('rt2425', '2024-25'), ('rt2526', '2025-26')]:
    files = sorted(glob.glob(os.path.join(C.BASE, 'correction', f'v_{tag}_loso_s[0-4]', 'blend_3way_results_honest.csv')))
    print(tag, season, 'seeds:', len(files))
    for si, f in enumerate(files):
        b = C.load_blend(f)
        b = b[b['season'] == season].merge(tdate, on=C.KEY, how='left').merge(obs, on=['location', 'target_end_date'], how='left').merge(fin, on=['location', 'target_end_date'], how='left')
        b['first_release'] = b['first_release'].fillna(b['final'])
        for truth in ['first_release', 'final']:
            r = b[C.KEY + ['season', 'blend_correction', 'first_release', 'final']].copy()
            r['target_value'] = r[truth]
            res.setdefault((si, truth), []).append(C.apply_and_score(r, 'blend_correction'))
nseed = len({k[0] for k in res})
main = [C.apply_and_score(f[f['season'].isin(['2024-25', '2025-26'])], 'blend_correction') for f in [C.load_blend(x) for x in C.LOSO_FILES]]


def summarise(ms, lab):
    out = {}
    for scope, fn in [('All 53', lambda m: m['location'].notna()), ('Sub', C.sub), ('Nat', C.nat)]:
        for met, o, c in [('WIS', 'wis_o', 'wis_c'), ('MAE', 'ae_o', 'ae_c')]:
            v = np.array([C.by_h(m, fn(m), o, c) for m in ms])
            out[(scope, met)] = v.mean(0)
            print(f"  {lab:34s} {scope:6s} {met}: {C.fmt(v.mean(0))}   (seed SD {C.fmt(v.std(0, ddof=1) if len(ms) > 1 else np.zeros(4))})")
    return out


R = {}
for truth, lab in [('first_release', 'first-released truth'), ('final', 'finalized truth')]:
    ms = [pd.concat(res[(si, truth)], ignore_index=True) for si in range(nseed)]
    R[truth] = summarise(ms, f'real-time features, {lab}')
print('  reference: main run (finalized features and truth) on the same two seasons')
summarise(main, 'main run, 2024-25 + 2025-26')
m0 = pd.concat(res[(0, 'final')], ignore_index=True)
print(f"  scored rows per seed {len(m0)}; first release differs from the finalized value on {100 * (m0['first_release'] != m0['final']).mean():.0f}% of them; "
      f"median |relative revision| among changed rows {100 * ((m0['first_release'] - m0['final']).abs() / m0['final'].clip(lower=1))[m0['first_release'] != m0['final']].median():.1f}%")


def sg(v):
    return '$' + ('+' if v >= 0 else '-') + f"{abs(v):.1f}$"


lines = []
for truth, lab in [('first_release', 'First-released'), ('final', 'Finalized')]:
    for met in ['WIS', 'MAE']:
        lines.append(f"    {(BS + 'multirow{2}{*}{' + lab + '}') if met == 'WIS' else ''}" + (" & " if met == 'MAE' else "\n    & ") + f"{met} imp." + BS + ",\\% & " + ' & '.join(sg(x) for x in R[truth][('All 53', met)]) + ' ' + BS + BS)
    lines.append('    ' + BS + 'midrule')
TEX = os.path.join(C.BASE, 'report', 'r4_tables')
os.makedirs(TEX, exist_ok=True)
open(os.path.join(TEX, 'backfill.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(lines[:-1]) + '\n')
print('\n'.join(lines[:-1]))
