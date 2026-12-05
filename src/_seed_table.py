# -*- coding: utf-8 -*-
"""Mean +- SD across seed replicates of the WIS improvement % vs FluSight-ensemble, for the blend and for each
component alone (safeguard applied to every correction), Pooled / National, by horizon; plus per-season blend rows.
usage: python _seed_table.py LABEL file1.csv file2.csv ...   (blend files; *_clip.csv or raw, the clip is applied here)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _score_blend import fe_quantiles, wis_vec, QCOLS, KEY  # noqa: E402

COMPS = ['blend_correction', 'hybrid_correction', 'lstm_correction', 'gat_correction']


def scores(path):
    b = pd.read_csv(path, dtype={'location': str})
    b['reference_date'] = pd.to_datetime(b['reference_date'])
    b['location'] = b['location'].str.zfill(2)
    s = b['scale']
    for c in ['hybrid_correction', 'lstm_correction', 'gat_correction']:
        b[c] = b[c].clip(lower=-s, upper=s)
    b['blend_correction'] = b['w_hybrid'] * b['hybrid_correction'] + b['w_lstm'] * b['lstm_correction'] + b['w_gat'] * b['gat_correction']
    m = b[KEY + ['season'] + COMPS + ['target_value']].merge(fe_quantiles(), on=KEY, how='inner')
    Q = m[QCOLS].values.astype(float)
    y = m['target_value'].values.astype(float)
    base = wis_vec(Q, y)
    out = {}
    for c in COMPS:
        w = wis_vec(np.maximum.accumulate((Q + m[c].values[:, None]).clip(min=0), axis=1), y)
        for scope, mask in [('Pooled', np.ones(len(m), bool)), ('National', (m['location'] == 'US').values), ('Sub-national', (m['location'] != 'US').values)]:
            for h in range(4):
                mk = mask & (m['horizon'].values == h)
                out[(c, scope, 'all', h)] = (1 - w[mk].mean() / base[mk].mean()) * 100
            if c == 'blend_correction':
                Qc = np.maximum.accumulate((Q + m[c].values[:, None]).clip(min=0), axis=1)
                mae_o, mae_c = np.abs(Q[:, 11] - y), np.abs(Qc[:, 11] - y)
                cov = {}
                for cv, lo, hi in [('cov50', 6, 16), ('cov80', 3, 19), ('cov95', 1, 21)]:
                    cov[cv + '_orig'] = ((Q[:, lo] <= y) & (y <= Q[:, hi])).astype(float)
                    cov[cv + '_corr'] = ((Qc[:, lo] <= y) & (y <= Qc[:, hi])).astype(float)
                for h in range(4):
                    mk = mask & (m['horizon'].values == h)
                    out[('wis_orig', scope, 'all', h)] = base[mk].mean()
                    out[('wis_corr', scope, 'all', h)] = w[mk].mean()
                    out[('mae_orig', scope, 'all', h)] = mae_o[mk].mean()
                    out[('mae_corr', scope, 'all', h)] = mae_c[mk].mean()
                    out[('mae_imp', scope, 'all', h)] = (1 - mae_c[mk].mean() / mae_o[mk].mean()) * 100
                    for k2, v in cov.items():
                        out[(k2, scope, 'all', h)] = v[mk].mean() * 100
                for se in sorted(m['season'].unique()):
                    for h in range(4):
                        mk = mask & (m['horizon'].values == h) & (m['season'].values == se)
                        out[(c, scope, se, h)] = (1 - w[mk].mean() / base[mk].mean()) * 100
    return out


def main(label, files):
    rows = [scores(f) for f in files]
    keys = rows[0].keys()
    tab = pd.DataFrame({k: [r[k] for r in rows] for k in keys})
    mean, sd = tab.mean(), tab.std(ddof=1) if len(rows) > 1 else tab.iloc[0] * 0
    print(f"=== {label}: {len(files)} replicate(s); WIS improvement % vs FE, mean +- SD, h0 / h1 / h2 / h3 ===")
    for c in COMPS:
        for scope in ['Pooled', 'National', 'Sub-national']:
            cells = ' / '.join(f"{mean[(c, scope, 'all', h)]:5.1f}+-{sd[(c, scope, 'all', h)]:3.1f}" for h in range(4))
            print(f"  {c.replace('_correction', ''):7s} {scope:9s} {cells}")
    seasons = sorted({k[2] for k in keys if k[2] != 'all'})
    for scope in ['Pooled', 'National']:
        for se in seasons:
            cells = ' / '.join(f"{mean[('blend_correction', scope, se, h)]:5.1f}+-{sd[('blend_correction', scope, se, h)]:3.1f}" for h in range(4))
            print(f"  blend   {scope:9s} {se}: {cells}")
    rec = []
    for k in keys:
        rec.append({'label': label, 'component': k[0], 'scope': k[1], 'season': k[2], 'horizon': k[3], 'mean': mean[k], 'sd': sd[k], 'n': len(rows)})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report', f'seed_table_{label}.csv')
    pd.DataFrame(rec).to_csv(out, index=False)
    print(f"  saved {out}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
