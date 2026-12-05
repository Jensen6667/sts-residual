# -*- coding: utf-8 -*-
"""Batch 3: analyses on every hub model (data/all_models_quantiles.parquet, built by _b3_build_allmodels.py).
  1  R2#19  where the corrected FluSight-ensemble ranks among the individual submissions (relative WIS on common rows)
  2  R1#1   transfer without retuning to every hub model that is not in the nine-team pool (incl. Google_SAI-FluEns,
            MetroCast-ensemble): the nine-team correction added to that model's own quantiles
  3  R2#15  survivorship: the fixed two-term shift trained on the mean of ALL team models available each week
            (not only the nine full-record models), applied to the FluSight-ensemble
Outputs report/batch3/allmodels_*.csv.   usage: python _b3_allmodels.py"""
import os

import numpy as np
import pandas as pd
from epiweeks import Week

import _common_b3 as C

A = pd.read_parquet(os.path.join(C.BASE, 'data', 'all_models_quantiles.parquet'))
A['location'] = A['location'].astype(str).str.zfill(2)
tw = pd.read_csv(os.path.join(C.BASE, 'data', 'truth_weekly.csv'), dtype={'location': str})
tw['date'] = pd.to_datetime(tw['date'])
A = A.merge(tw.rename(columns={'date': 'target_end_date', 'value': 'target_value'}), on=['location', 'target_end_date'], how='inner')
A['season'] = A['reference_date'].apply(C.assign_season)
A = A[A['season'].isin(['2023-24', '2024-25', '2025-26'])]
Q = A[C.QCOLS].values.astype(float)
A['wis'] = C.wis_vec(np.maximum.accumulate(np.maximum(Q, 0), axis=1), A['target_value'].values.astype(float))
A['median'] = Q[:, C.MED]
HUB = [m for m in A['model'].unique() if m.startswith('FluSight-')]
print(f"{A['model'].nunique()} models with weekly-admission quantiles; hub-generated: {sorted(HUB)}")
per_season = A.groupby('season')['model'].nunique()
allthree = A.groupby('model')['season'].nunique()
print(f"models per season: {per_season.to_dict()}; in all three seasons: {(allthree == 3).sum()} (incl. hub products)")

ens = C.build_ens()
frames = {'loso': [C.load_blend(f) for f in C.LOSO_FILES], 'forward': [C.load_blend(f) for f in C.FWD_FILES]}
sm = {k: C.seed_mean(C.LOSO_FILES if k == 'loso' else C.FWD_FILES)[0] for k in frames}
tt = {k: C.two_term(ens, k).merge(frames[k][0][C.KEY], on=C.KEY, how='inner') for k in frames}
fe = A[A['model'] == 'FluSight-ensemble'][C.KEY + ['wis']].rename(columns={'wis': 'wis_fe'})

# ------------------------------------------------------------------ 1. rank among submissions
print("\n===== 1. Rank of the FluSight-ensemble before / after correction among all submissions (relative WIS vs FE on common rows; models with >= 80 % of the rows) =====")
rk = []
for mode in ['loso', 'forward']:
    sc = [C.apply_and_score(f, 'blend_correction') for f in frames[mode]]
    base = sc[0][C.KEY + ['season', 'wis_o']].copy()
    idx = pd.MultiIndex.from_frame(base[C.KEY])
    cor = {'STS blend': np.mean([s.set_index(C.KEY)['wis_c'].reindex(idx).values for s in sc], axis=0),
           'fixed two-term': C.apply_and_score(tt[mode], 'tt').set_index(C.KEY)['wis_c'].reindex(idx).values}
    for name, v in cor.items():
        base[name] = v
    for scope, sf in [('Sub-national', base['location'] != 'US'), ('National', base['location'] == 'US')]:
        for se in ['all'] + sorted(base['season'].unique()):
            b = base[sf & ((base['season'] == se) if se != 'all' else True)]
            for hs, hl in [([0, 1, 2, 3], 'h0-3'), ([0], 'h0'), ([1, 2, 3], 'h1-3')]:
                bb = b[b['horizon'].isin(hs)]
                rel = {}
                for mdl, g in A[~A['model'].isin(['FluSight-ensemble'])].groupby('model'):
                    j = bb[C.KEY + ['wis_o']].merge(g[C.KEY + ['wis']], on=C.KEY, how='inner')
                    if len(j) >= 0.8 * len(bb):
                        rel[mdl] = j['wis'].sum() / j['wis_o'].sum()
                r = pd.Series(rel)
                n_team = (~r.index.isin(HUB)).sum()
                out = {'mode': mode, 'scope': scope, 'season': se, 'horizons': hl, 'n_models': len(r), 'n_team_models': int(n_team), 'rank_FE': 1 + int((r < 1).sum())}
                for name in cor:
                    cr = bb[name].sum() / bb['wis_o'].sum()
                    out['rel_' + name] = cr
                    out['rank_' + name] = 1 + int((r < cr).sum())
                best = r.sort_values().head(3)
                out['top3'] = '; '.join(f"{k} {v:.3f}" for k, v in best.items())
                rk.append(out)
rk = pd.DataFrame(rk)
rk.to_csv(os.path.join(C.OUT, 'allmodels_rank.csv'), index=False)
for mode in ['loso', 'forward']:
    d = rk[(rk['mode'] == mode) & (rk['horizons'] == 'h0-3')]
    for _, x in d.iterrows():
        print(f"  {mode:7s} {x['scope']:12s} {x['season']:8s} {x['horizons']}: {x['n_models']} models (+FE); FE rank {x['rank_FE']} -> STS {x['rank_STS blend']} (rel {x['rel_STS blend']:.3f}), two-term {x['rank_fixed two-term']} (rel {x['rel_fixed two-term']:.3f}) | best: {x['top3']}")

# ------------------------------------------------------------------ 2. transfer to every other hub model
print("\n===== 2. Nine-team correction applied, without retuning, to every other hub model's own quantiles (rows of that model; WIS improvement %, Sub-national h0/h1/h2/h3) =====")
tr = []
others = [m for m in sorted(A['model'].unique()) if m not in C.TEAM9 + ['FluSight-ensemble']]
for mode in ['loso', 'forward']:
    for mdl in others:
        g = A[A['model'] == mdl]
        if len(g) < 400:
            continue
        gq = g[C.KEY + C.QCOLS]
        for name, src, col in [('fixed two-term', tt[mode], 'tt'), ('STS blend (seed mean)', sm[mode], 'blend_correction')]:
            m = src[C.KEY + ['season', 'target_value', col]].merge(gq, on=C.KEY, how='inner')
            if len(m) < 400:
                continue
            Qm = np.maximum.accumulate(np.maximum(m[C.QCOLS].values.astype(float), 0), axis=1)
            y = m['target_value'].values.astype(float)
            Qc = np.maximum.accumulate((Qm + m[col].values[:, None]).clip(min=0), axis=1)
            m = m[C.KEY + ['season']].assign(wis_o=C.wis_vec(Qm, y), wis_c=C.wis_vec(Qc, y))
            s = C.by_h(m, C.sub(m))
            n = C.by_h(m, C.nat(m))
            tr.append({'mode': mode, 'model': mdl, 'method': name, 'rows': len(m), 'seasons': '+'.join(sorted(m['season'].unique())), 'hub_product': mdl in HUB,
                       **{f'sub_h{h}': s[h] for h in range(4)}, **{f'nat_h{h}': n[h] for h in range(4)}})
tr = pd.DataFrame(tr)
tr.to_csv(os.path.join(C.OUT, 'allmodels_transfer.csv'), index=False)
for mode in ['loso', 'forward']:
    for name in ['fixed two-term', 'STS blend (seed mean)']:
        d = tr[(tr['mode'] == mode) & (tr['method'] == name) & ~tr['hub_product']]
        print(f"  {mode:7s} {name:22s} {len(d)} team models outside the pool: improved at h0/h1/h2/h3 in " + ' / '.join(str(int((d[f'sub_h{h}'] > 0).sum())) for h in range(4))
              + ' ; median improvement ' + C.fmt([d[f'sub_h{h}'].median() for h in range(4)]) + ' ; IQR h0 ' + f"[{d['sub_h0'].quantile(0.25):.1f}, {d['sub_h0'].quantile(0.75):.1f}]")
d = tr[(tr['mode'] == 'loso') & tr['model'].isin(['Google_SAI-FluEns', 'MetroCast-ensemble', 'JHU_CSSE-CSSE_Ensemble', 'Gatech-ensemble_prob', 'UGuelphensemble-GRYPHON', 'NEU_ISI-AdaptiveEnsemble',
                                                  'VTSanghani-Ensemble', 'ISU_NiemiLab-ENS', 'CADPH-FluCAT_Ensemble', 'UMass-trends_ensemble', 'fjordhest-ensemble', 'FluSight-trained_med', 'FluSight-lop_norm'])]
for _, x in d.iterrows():
    print(f"    {x['model']:26s} {x['method']:22s} rows {x['rows']:5d} ({x['seasons']}): Sub " + C.fmt([x[f'sub_h{h}'] for h in range(4)]) + ' | Nat ' + C.fmt([x[f'nat_h{h}'] for h in range(4)]))

# ------------------------------------------------------------------ 3. survivorship: target = all team models available each week
print("\n===== 3. Survivorship (R2#15): two-term shift trained on the mean of ALL team models available each week, applied to FE =====")
T = A[~A['model'].isin(HUB)]
cnt = T.groupby(C.KEY)['model'].nunique()
allm = T.groupby(C.KEY + ['season', 'target_end_date', 'target_value']).agg(ensemble_mean=('median', 'mean'), n_models=('model', 'nunique')).reset_index()
allm['epiweek'] = allm['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)
allm['ensemble_error'] = allm['ensemble_mean'] - allm['target_value']
allm['scale'] = allm['location'].map(lambda l: C.STATE_POP[l] / 1e5)
allm['rel_error'] = allm['ensemble_error'] / allm['scale']
print(f"  team models per forecast row: median {allm['n_models'].median():.0f} (IQR {allm['n_models'].quantile(0.25):.0f}-{allm['n_models'].quantile(0.75):.0f}); by season " +
      ', '.join(f"{s}: {int(v)}" for s, v in allm.groupby('season')['n_models'].median().items()))
sv = []
for mode in ['loso', 'forward']:
    rows = frames[mode][0][C.KEY]
    for label, e in [('nine full-record team models (paper)', ens), ('all team models available each week', allm)]:
        t = C.two_term(e, mode).merge(rows, on=C.KEY, how='inner')
        m = C.apply_and_score(t, 'tt')
        print(f"  {mode:7s} {label:40s} Sub {C.fmt(C.by_h(m, C.sub(m)))} | Nat {C.fmt(C.by_h(m, C.nat(m)))}  (rows {len(m)})")
        for h in range(4):
            sv.append({'mode': mode, 'target': label, 'horizon': h, 'sub': C.by_h(m, C.sub(m))[h], 'nat': C.by_h(m, C.nat(m))[h]})
pd.DataFrame(sv).to_csv(os.path.join(C.OUT, 'allmodels_survivorship.csv'), index=False)
