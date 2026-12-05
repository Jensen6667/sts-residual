# -*- coding: utf-8 -*-
"""Batch 3: SI Table S5 (secondary benchmark) redone for the revision: the correction applied to AND evaluated against the
equal-weight quantile mean of the nine team models (the training target), instead of the twelve-model mean of the submission."""
import os
import numpy as np
import pandas as pd
import _common_b3 as C

p = C.model_quantiles.__globals__
C.model_quantiles('FluSight-ensemble')
pmq = p['_PMQ']
m9 = pmq[pmq['model'].isin(C.TEAM9)].groupby(C.KEY)[C.QCOLS].mean().reset_index()
n9 = pmq[pmq['model'].isin(C.TEAM9)].groupby(C.KEY)['model'].nunique().reset_index(name='n')
m9 = m9.merge(n9, on=C.KEY)
m9 = m9[m9['n'] == 9].drop(columns='n')
ens = C.build_ens()
rows = []


def sc(r, col):
    m = r.merge(m9, on=C.KEY, how='inner')
    Q = m[C.QCOLS].values.astype(float); y = m['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + m[col].values[:, None]).clip(min=0), axis=1)
    m = m[C.KEY + ['season']].assign(wis_o=C.wis_vec(Q, y), wis_c=C.wis_vec(Qc, y), ae_o=np.abs(Q[:, 11] - y), ae_c=np.abs(Qc[:, 11] - y),
                                     c95_o=((Q[:, 1] <= y) & (y <= Q[:, 21])).astype(float), c95_c=((Qc[:, 1] <= y) & (y <= Qc[:, 21])).astype(float))
    return m


for mode, files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    fr = [C.load_blend(f) for f in files]
    tt = C.two_term(ens, mode).merge(fr[0][C.KEY], on=C.KEY, how='inner')
    print(f"===== {mode}: correction applied to and scored against the nine-team quantile mean, improvement % h0/h1/h2/h3 =====")
    for lab, ms in [('STS blend (5 seeds)', [sc(f, 'blend_correction') for f in fr]), ('fixed two-term', [sc(tt, 'tt')])]:
        for scope, sf in [('Sub-national', C.sub), ('National', C.nat), ('Pooled 53', lambda m: m['location'].notna())]:
            w = np.mean([C.by_h(m, sf(m)) for m in ms], axis=0); a = np.mean([C.by_h(m, sf(m), 'ae_o', 'ae_c') for m in ms], axis=0)
            c0 = [100 * ms[0][sf(ms[0]) & (ms[0]['horizon'] == h)]['c95_o'].mean() for h in range(4)]
            c1 = np.mean([[100 * m[sf(m) & (m['horizon'] == h)]['c95_c'].mean() for h in range(4)] for m in ms], axis=0)
            print(f"  {lab:20s} {scope:12s} WIS {C.fmt(w)} | MAE {C.fmt(a)} | cov95 {C.fmt(c0)} -> {C.fmt(c1)}")
            for h in range(4):
                rows.append({'mode': mode, 'method': lab, 'scope': scope, 'horizon': h, 'wis_imp': w[h], 'mae_imp': a[h], 'cov95_base': c0[h], 'cov95_corr': c1[h]})
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'table_s5_nine_team_mean.csv'), index=False)
