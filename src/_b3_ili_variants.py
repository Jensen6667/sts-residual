# -*- coding: utf-8 -*-
"""Batch 3: score the seeded ILI reruns (old_flusight/v_<name>_<mode>_s<seed>/blend_3way_honest.csv): WIS improvement % vs the CW
ensemble, mean +- SD over seeds, blend and branches alone, Regional (10 HHS regions) / National, LOSO and forward.
ilifix = fixed architectures (LSTM_h32_l4, GAT_1L_h32); ilisel = best configuration per horizon chosen on the test folds (as submitted)."""
import glob
import os
import numpy as np
import pandas as pd
import _common_b3 as C
import _b3_ili as I   # prints its own tables on import
from _ili_blend import load_ili_blend

rows = []
print("\n\n########## ILI seeded reruns ##########")
for mode in ['loso', 'forward']:
    print(f"===== {mode}: WIS improvement % vs CW, mean+-SD over seeds, h0 / h1 / h2 / h3 =====")
    ref = I.score(I.BL[mode], 'tt')
    print(f"  {'fixed two-term':10s}           Regional {C.fmt(C.by_h(ref, I.reg(ref)))} | National {C.fmt(C.by_h(ref, I.natl(ref)))}")
    if mode == 'loso':
        print(f"  {'manuscript (unseeded)':21s} Regional {C.fmt(C.by_h(I.mb, I.reg(I.mb)))} | National {C.fmt(C.by_h(I.mb, I.natl(I.mb)))}")
    for name in ['ilifix', 'ilisel']:
        files = sorted(glob.glob(os.path.join(C.BASE, 'old_flusight', f'v_{name}_{mode}_s*', 'blend_3way_honest.csv')))
        if not files:
            continue
        res = {}
        for c in ['blend_correction', 'hybrid_correction', 'lstm_correction', 'gat_correction']:
            per = [I.score(load_ili_blend(f), c) for f in files]   # blend and branches with the overcorrection safeguard
            res[c] = (np.array([C.by_h(m, I.reg(m)) for m in per]), np.array([C.by_h(m, I.natl(m)) for m in per]))
        w = np.mean([pd.read_csv(f).groupby('horizon')[['w_hybrid', 'w_lstm', 'w_gat']].mean().values for f in files], axis=0)
        pm = lambda a: ' / '.join(f"{x:5.1f}+-{s:3.1f}" for x, s in zip(a.mean(axis=0), a.std(axis=0, ddof=1) if len(a) > 1 else np.zeros(4)))
        b = res['blend_correction']
        print(f"  {name:8s} n={len(files)} blend     Regional {pm(b[0])} | National {pm(b[1])}")
        print(f"  {'':12s} alone Regional: S {C.fmt(res['hybrid_correction'][0].mean(axis=0))} | T {pm(res['lstm_correction'][0])} | G {pm(res['gat_correction'][0])} | w(S/T/G) " +
              ' '.join(f"h{h}:{w[h][0]:.2f}/{w[h][1]:.2f}/{w[h][2]:.2f}" for h in range(4)))
        for c in res:
            for h in range(4):
                rows.append({'variant': name, 'mode': mode, 'n': len(files), 'component': c.replace('_correction', ''), 'horizon': h, 'regional_mean': res[c][0].mean(axis=0)[h],
                             'regional_sd': res[c][0].std(axis=0, ddof=1)[h] if len(files) > 1 else 0.0, 'national_mean': res[c][1].mean(axis=0)[h]})
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'ili_variants_scores.csv'), index=False)
