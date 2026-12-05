# -*- coding: utf-8 -*-
"""Batch 3: finished ensembles / individual team models (R1#1) and leave-team-out (R2#14).
For each of the nine team models X (four of them are themselves ensembles: CU-ensemble, UMass-flusion, MIGHTE-Nsemble,
UVAFluX-Ensemble) and for the FluSight-ensemble, the improvement of X's own WIS / MAE when X's quantiles are shifted by
  transfer      the correction trained on the nine-team mean (the paper's correction; X is 1/9 of the training target), no retuning
  lto           the correction trained with X removed from the target and from the features (leave-team-out), applied to X
  own           the correction trained on X's own residuals (target = X; features = the nine team residuals)
each for the fixed two-term shift (deterministic) and for the STS blend (seed mean of the per-seed improvements).
STS variants come from correction/v_lto-*/ and v_own-*/ (GPU cluster, `variants/{lto,named}.txt`); missing ones are skipped.
usage: python _b3_named_transfer.py"""
import glob
import os

import numpy as np
import pandas as pd

import _common_b3 as C

SHORT = {'CEPH-Rtrend_fluH': 'ceph', 'CMU-TimeSeries': 'cmu', 'CU-ensemble': 'cu', 'MIGHTE-Nsemble': 'mighte', 'PSI-PROF': 'psi', 'SigSci-TSENS': 'sigsci',
         'UM-DeepOutbreak': 'umdeep', 'UMass-flusion': 'umass', 'UVAFluX-Ensemble': 'uvaflux', 'FluSight-ensemble': 'fe'}
ENSEMBLES = ['CU-ensemble', 'UMass-flusion', 'MIGHTE-Nsemble', 'UVAFluX-Ensemble']
ens9 = C.build_ens()
rows_out = []


def vfiles(name, mode):
    return sorted(glob.glob(os.path.join(C.BASE, 'correction', f'v_{name}_{mode}_s*', 'blend_3way_results_honest.csv')))


def summarize(ms):
    """mean over replicates of improvement-by-horizon for WIS / MAE (Sub, Nat) and of the 95% coverage after correction (Sub)."""
    f = lambda fn: np.mean([fn(m) for m in ms], axis=0)
    return {'sub_wis': f(lambda m: C.by_h(m, C.sub(m))), 'nat_wis': f(lambda m: C.by_h(m, C.nat(m))),
            'sub_mae': f(lambda m: C.by_h(m, C.sub(m), 'ae_o', 'ae_c')), 'nat_mae': f(lambda m: C.by_h(m, C.nat(m), 'ae_o', 'ae_c')),
            'sub_cov95_o': f(lambda m: [100 * m[C.sub(m) & (m['horizon'] == h)]['cov95_o'].mean() for h in range(4)]),
            'sub_cov95_c': f(lambda m: [100 * m[C.sub(m) & (m['horizon'] == h)]['cov95_c'].mean() for h in range(4)]),
            'sd_sub_wis': np.std([C.by_h(m, C.sub(m)) for m in ms], axis=0, ddof=1) if len(ms) > 1 else np.zeros(4), 'n': len(ms)}


def emit(mode, model, method, kind, ms, per_season=False):
    s = summarize(ms)
    print(f"  {model:18s} {kind:9s} {method:9s} Sub WIS {C.fmt(s['sub_wis'])} | Nat WIS {C.fmt(s['nat_wis'])} | Sub MAE {C.fmt(s['sub_mae'])} | Sub cov95 {C.fmt(s['sub_cov95_o'])} -> {C.fmt(s['sub_cov95_c'])} (n={s['n']})")
    for h in range(4):
        rows_out.append({'mode': mode, 'model': model, 'kind': kind, 'method': method, 'horizon': h, 'season': 'all', **{k: (v[h] if hasattr(v, '__len__') else v) for k, v in s.items()}})
    if per_season:
        for se in sorted(ms[0]['season'].unique()):
            ss = summarize([m[m['season'] == se] for m in ms])
            for h in range(4):
                rows_out.append({'mode': mode, 'model': model, 'kind': kind, 'method': method, 'horizon': h, 'season': se, **{k: (v[h] if hasattr(v, '__len__') else v) for k, v in ss.items()}})


for mode, files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    frames9 = [C.load_blend(f) for f in files]
    rows = frames9[0][C.KEY]
    tt9 = C.two_term(ens9, mode).merge(rows, on=C.KEY, how='inner')
    print(f"\n===== {mode}: improvement of each model's own scores, h0 / h1 / h2 / h3 =====")
    for X in ['FluSight-ensemble'] + C.TEAM9:
        tag = ' (ensemble)' if X in ENSEMBLES else ''
        print(f" {X}{tag}")
        # transfer of the nine-team correction, no retuning
        emit(mode, X, 'two-term', 'transfer', [C.apply_and_score(tt9, 'tt', X)], per_season=True)
        emit(mode, X, 'STS', 'transfer', [C.apply_and_score(f, 'blend_correction', X) for f in frames9], per_season=True)
        # own residuals: two-term (deterministic)
        ensX = C.build_ens([X])
        ttX = C.two_term(ensX, mode).merge(rows, on=C.KEY, how='inner')
        emit(mode, X, 'two-term', 'own', [C.apply_and_score(ttX, 'tt', X)], per_season=True)
        fo = vfiles('own-' + SHORT[X], mode)
        if fo:
            emit(mode, X, 'STS', 'own', [C.apply_and_score(C.load_blend(f), 'blend_correction', X) for f in fo], per_season=True)
        if X != 'FluSight-ensemble':
            # leave-team-out: two-term trained on the other eight
            ens8 = C.build_ens([m for m in C.TEAM9 if m != X])
            tt8 = C.two_term(ens8, mode).merge(rows, on=C.KEY, how='inner')
            emit(mode, X, 'two-term', 'lto', [C.apply_and_score(tt8, 'tt', X)])
            fl = vfiles('lto-' + SHORT[X], mode)
            if fl:
                emit(mode, X, 'STS', 'lto', [C.apply_and_score(C.load_blend(f), 'blend_correction', X) for f in fl])
                # the same leave-team-out correction applied to the FluSight-ensemble (which contains X): R2#14's design
                emit(mode, X, 'STS', 'lto->FE', [C.apply_and_score(C.load_blend(f), 'blend_correction', 'FluSight-ensemble') for f in fl])
            emit(mode, X, 'two-term', 'lto->FE', [C.apply_and_score(tt8, 'tt', 'FluSight-ensemble')])
out = pd.DataFrame(rows_out)
out.to_csv(os.path.join(C.OUT, 'named_transfer.csv'), index=False)
# compact summary
for mode in ['loso', 'forward']:
    print(f"\n===== {mode} summary over the nine team models: mean [min, max] of the Sub-national WIS improvement, h0 / h1 / h2 / h3; models improved =====")
    d = out[(out['mode'] == mode) & (out['season'] == 'all') & (out['model'] != 'FluSight-ensemble')]
    for (kind, method), g in d.groupby(['kind', 'method']):
        p = g.pivot(index='model', columns='horizon', values='sub_wis')
        print(f"  {kind:9s} {method:9s} " + ' / '.join(f"{p[h].mean():5.1f} [{p[h].min():5.1f},{p[h].max():5.1f}]" for h in range(4)) + ' | improved ' + ' / '.join(f"{int((p[h] > 0).sum())}/{len(p)}" for h in range(4)))
print('saved', os.path.join(C.OUT, 'named_transfer.csv'))
