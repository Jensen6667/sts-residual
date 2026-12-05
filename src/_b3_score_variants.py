# -*- coding: utf-8 -*-
"""Batch 3: score the chain variants run on the GPU cluster (correction/v_<NAME>_<MODE>_s<SEED>/blend_3way_results_honest.csv).
For every variant: WIS improvement % over the FluSight-ensemble (corrections applied to its quantiles: additive for the paper's
space, multiplicative for STS_SPACE=log), mean +- SD over seeds, for the blend and for each branch alone, Sub-national / National,
by horizon; mean blend weights. Reference rows: the final run of the paper (5 seeds) and the fixed two-term shift.
usage: python _b3_score_variants.py [name ...]      (default: every variant found; four-season variants use the 4s tables)"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

import _common_b3 as C

COLS = ['blend_correction', 'hybrid_correction', 'lstm_correction', 'gat_correction']
_Q4 = None


def fe_table(four):
    global _Q4
    if not four:
        return C.model_quantiles('FluSight-ensemble')
    if _Q4 is None:
        p = pd.read_parquet(os.path.join(C.BASE, 'data', 'per_model_quantiles_4s.parquet'))
        p['reference_date'] = pd.to_datetime(p['reference_date'])
        p['location'] = p['location'].astype(str).str.zfill(2)
        _Q4 = p[p['model'] == 'FluSight-ensemble'][C.KEY + C.QCOLS].drop_duplicates(C.KEY)
    return _Q4


def read_env(d):
    env = {}
    p = os.path.join(d, 'env.txt')
    if os.path.exists(p):
        for line in open(p, encoding='utf-8'):
            if '=' in line:
                k, v = line.strip().split('=', 1)
                env[k] = v
    return env


def score(b, col, space, four, truth_col='target_value'):
    m = b.merge(fe_table(four), on=C.KEY, how='inner')
    Q = m[C.QCOLS].values.astype(float)
    if space == 'log':
        y = np.expm1(m[truth_col].values.astype(float))
        Qc = np.expm1(np.log1p(np.maximum(Q, 0)) + m[col].values[:, None])
    else:
        y = m[truth_col].values.astype(float)
        Qc = Q + m[col].values[:, None]
    Qc = np.maximum.accumulate(np.clip(Qc, 0, None), axis=1)
    return m[C.KEY + ['season']].assign(wis_o=C.wis_vec(Q, y), wis_c=C.wis_vec(Qc, y), c95=((Qc[:, 1] <= y) & (y <= Qc[:, 21])).astype(float))


def summarise(name, mode, files):
    env = read_env(os.path.dirname(files[0]))
    space = env.get('STS_SPACE', 'rel')
    four = '4s' in env.get('STS_DATA_FILE', '')
    out, weights, n_rows = {}, [], 0
    for c in COLS:
        per_seed = []
        for f in files:
            b = C.load_blend(f)
            m = score(b, c, space, four)
            n_rows = len(m)
            per_seed.append({'sub': C.by_h(m, C.sub(m)), 'nat': C.by_h(m, C.nat(m)), 'cov': [100 * m[C.sub(m) & (m['horizon'] == h)]['c95'].mean() for h in range(4)],
                             'seasons': {se: C.by_h(m[m['season'] == se], C.sub(m[m['season'] == se])) for se in sorted(m['season'].unique())}})
            if c == 'blend_correction':
                weights.append(b.groupby('horizon')[['w_hybrid', 'w_lstm', 'w_gat']].mean().values)
        out[c] = {k: (np.mean([p[k] for p in per_seed], axis=0), np.std([p[k] for p in per_seed], axis=0, ddof=1) if len(per_seed) > 1 else np.zeros(4)) for k in ['sub', 'nat', 'cov']}
        out[c]['seasons'] = {se: np.mean([p['seasons'][se] for p in per_seed], axis=0) for se in per_seed[0]['seasons']}
    return out, np.mean(weights, axis=0), env, n_rows


def pm(mean, sd):
    return ' / '.join(f"{a:5.1f}+-{b:3.1f}" for a, b in zip(mean, sd))


if __name__ == '__main__':
    want = sys.argv[1:]
    dirs = sorted(glob.glob(os.path.join(C.BASE, 'correction', 'v_*_s[0-9]')))
    groups = {}
    for d in dirs:
        mt = re.match(r'v_(.+)_(loso|forward)_s(\d+)$', os.path.basename(d))
        f = os.path.join(d, 'blend_3way_results_honest.csv')
        if mt and os.path.exists(f) and mt.group(1) != 'regress' and (not want or any(mt.group(1).startswith(w) for w in want)):
            groups.setdefault((mt.group(1), mt.group(2)), []).append(f)
    ref = {'loso': C.LOSO_FILES, 'forward': C.FWD_FILES}
    ens = C.build_ens()
    rows = []
    for mode in ['loso', 'forward']:
        print(f"\n===== {mode}: WIS improvement % vs FluSight-ensemble, mean+-SD over seeds, h0 / h1 / h2 / h3 =====")
        todo = [('PAPER final run', ref[mode])] + [(n, f) for (n, mo), f in sorted(groups.items()) if mo == mode]
        tt = C.apply_and_score(C.two_term(ens, mode).merge(C.load_blend(ref[mode][0])[C.KEY], on=C.KEY, how='inner'), 'tt')
        print(f"  {'fixed two-term (3 seasons, 9-team)':28s} n=1 blend Sub {C.fmt(C.by_h(tt, C.sub(tt)))} | Nat {C.fmt(C.by_h(tt, C.nat(tt)))}")
        for name, files in todo:
            try:
                o, w, env, n_rows = summarise(name, mode, files)
            except Exception as ex:
                print(f"  {name}: FAILED to score ({str(ex)[:120]})")
                continue
            b = o['blend_correction']
            print(f"  {name:28s} n={len(files)} blend Sub {pm(*b['sub'])} | Nat {pm(*b['nat'])} | Sub cov95 {C.fmt(b['cov'][0])} | rows {n_rows}")
            print(f"  {'':28s}      alone Sub: S {C.fmt(o['hybrid_correction']['sub'][0])} | T {pm(*o['lstm_correction']['sub'])} | G {pm(*o['gat_correction']['sub'])} | w(S/T/G) " +
                  ' '.join(f"h{h}:{w[h][0]:.2f}/{w[h][1]:.2f}/{w[h][2]:.2f}" for h in range(4)))
            if len(b['seasons']) != 3 or name.startswith(('s4', 'p6')):
                print(f"  {'':28s}      blend by season (Sub): " + ' | '.join(f"{se}: {C.fmt(v)}" for se, v in b['seasons'].items()))
            for c in COLS:
                for h in range(4):
                    rows.append({'variant': name, 'mode': mode, 'n_seeds': len(files), 'component': c.replace('_correction', ''), 'horizon': h, 'sub_mean': o[c]['sub'][0][h], 'sub_sd': o[c]['sub'][1][h],
                                 'nat_mean': o[c]['nat'][0][h], 'nat_sd': o[c]['nat'][1][h], 'sub_cov95': o[c]['cov'][0][h], 'w_S': w[h][0], 'w_T': w[h][1], 'w_G': w[h][2], 'rows': n_rows})
    pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'variants_scores.csv'), index=False)
    print('\nsaved', os.path.join(C.OUT, 'variants_scores.csv'))
