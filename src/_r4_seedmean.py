# -*- coding: utf-8 -*-
"""Revision 2026-11-17: one row per (reference date, horizon, location) of the final run (nine-team target, GAT fixed) with
the correction and the corrected scores averaged over the five seeds -> correction/_r4_final_seedmean.csv (input of the
revised Fig. 3 / Fig. S4 scripts). Averaging the per-row scores over seeds and then pooling reproduces Table 1 exactly.
usage: python _r4_seedmean.py"""
import os

import numpy as np
import pandas as pd

import _common_b3 as C

frames = [C.load_blend(f) for f in C.LOSO_FILES]
sc = [C.apply_and_score(f, 'blend_correction') for f in frames]
keep = C.KEY + ['season', 'ensemble_mean', 'target_value', 'epiweek', 'scale']
out = frames[0][keep].copy()
idx = pd.MultiIndex.from_frame(out[C.KEY])
out['blend_correction'] = np.mean([f.set_index(C.KEY)['blend_correction'].reindex(idx).values for f in frames], axis=0)
for col, name in [('wis_c', 'wis_corr_seedmean'), ('ae_c', 'mae_corr_seedmean'), ('wis_o', 'wis_fse_check'), ('ae_o', 'mae_fse_check')]:
    out[name] = np.mean([m.set_index(C.KEY)[col].reindex(idx).values for m in sc], axis=0)
out = out.dropna(subset=['blend_correction', 'wis_corr_seedmean'])
p = os.path.join(C.BASE, 'correction', '_r4_final_seedmean.csv')
out.to_csv(p, index=False)
s = out['location'] != 'US'
print('rows', len(out), '->', p)
print('check Sub WIS imp', [round(100 * (1 - out[s & (out.horizon == h)]['wis_corr_seedmean'].sum() / out[s & (out.horizon == h)]['wis_fse_check'].sum()), 1) for h in range(4)],
      '| Nat', [round(100 * (1 - out[~s & (out.horizon == h)]['wis_corr_seedmean'].sum() / out[~s & (out.horizon == h)]['wis_fse_check'].sum()), 1) for h in range(4)])
