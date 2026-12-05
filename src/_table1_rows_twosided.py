# -*- coding: utf-8 -*-
"""Hospitalization rows of main-text Table 1 from the seed replicates of the final run (9-team target, GAT fixed):
seed-averaged per-row scores -> Bench / STS / Delta / Imp% / two-sided Wilcoxon signed-rank p (sub-national: paired
per-location means; national: paired per-week scores), for WIS and MAE, plus 95% coverage.
Output: report/table1_hosp_rows.tex.
usage: STS_TARGET_POOL=team9 STS_SCALE_MODE=pop python _table1_rows_twosided.py correction/_team9_gat1l_seed*/blend_3way_results_honest.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _score_blend import fe_quantiles, wis_vec, QCOLS, KEY  # noqa: E402

files = sys.argv[1:]
parts = []
for f in files:
    b = pd.read_csv(f, dtype={'location': str})
    b['reference_date'] = pd.to_datetime(b['reference_date'])
    b['location'] = b['location'].str.zfill(2)
    s = b['scale']
    for c in ['hybrid_correction', 'lstm_correction', 'gat_correction']:
        b[c] = b[c].clip(lower=-s, upper=s)
    b['blend'] = b['w_hybrid'] * b['hybrid_correction'] + b['w_lstm'] * b['lstm_correction'] + b['w_gat'] * b['gat_correction']
    m = b[KEY + ['target_value', 'blend']].merge(fe_quantiles(), on=KEY, how='inner')
    Q = m[QCOLS].values.astype(float)
    y = m['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + m['blend'].values[:, None]).clip(min=0), axis=1)
    m['wis_b'], m['wis_s'] = wis_vec(Q, y), wis_vec(Qc, y)
    m['mae_b'], m['mae_s'] = np.abs(Q[:, 11] - y), np.abs(Qc[:, 11] - y)
    m['cov_b'] = ((Q[:, 1] <= y) & (y <= Q[:, 21])).astype(float)
    m['cov_s'] = ((Qc[:, 1] <= y) & (y <= Qc[:, 21])).astype(float)
    parts.append(m[KEY + ['wis_b', 'wis_s', 'mae_b', 'mae_s', 'cov_b', 'cov_s']])
d = pd.concat(parts).groupby(KEY, as_index=False).mean()  # seed-averaged per (location, week, horizon)
print(f"{len(files)} seed files; {len(d)} scored rows")


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def block(scope):
    sub = d[d['location'] != 'US'] if scope == 'Sub-national' else d[d['location'] == 'US']
    out = []
    for h in range(4):
        g = sub[sub['horizon'] == h]
        if scope == 'Sub-national':
            per = g.groupby('location')[['wis_b', 'wis_s', 'mae_b', 'mae_s']].mean()
        else:
            per = g[['wis_b', 'wis_s', 'mae_b', 'mae_s']]
        p_w = wilcoxon(per['wis_b'], per['wis_s'], alternative='two-sided').pvalue
        p_m = wilcoxon(per['mae_b'], per['mae_s'], alternative='two-sided').pvalue
        wb, ws, mb, ms = g['wis_b'].mean(), g['wis_s'].mean(), g['mae_b'].mean(), g['mae_s'].mean()
        out.append((h, wb, ws, ws - wb, (1 - ws / wb) * 100, p_w, mb, ms, ms - mb, (1 - ms / mb) * 100, p_m,
                    g['cov_b'].mean() * 100, g['cov_s'].mean() * 100))
    return out


lines = []
for scope, head in [('Sub-national', r"\multirow{8}{*}{Hosp.} & \multirow{4}{*}{Sub-national (52)}"), ('National', r"& \multirow{4}{*}{National}")]:
    rows = block(scope)
    for i, r in enumerate(rows):
        h, wb, ws, dw, iw, pw, mb, ms, dm, im, pm, cb, cs = r
        prefix = head if i == 0 else "& "
        lines.append(f"{prefix}\n& {h} & {wb:.1f} & {ws:.1f} & {dw:.1f} & {iw:.1f} & {pfmt(pw)} & {mb:.1f} & {ms:.1f} & {dm:.1f} & {im:.1f} & {pfmt(pm)} & {cb:.1f} & {cs:.1f} \\\\"
                     if i == 0 else f"& & {h} & {wb:.1f} & {ws:.1f} & {dw:.1f} & {iw:.1f} & {pfmt(pw)} & {mb:.1f} & {ms:.1f} & {dm:.1f} & {im:.1f} & {pfmt(pm)} & {cb:.1f} & {cs:.1f} \\\\")
    if scope == 'Sub-national':
        lines.append(r"\cmidrule(l){2-15}")
print("\n".join(lines))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report', 'table1_hosp_rows.tex'), 'w', encoding='utf-8').write("\n".join(lines))
