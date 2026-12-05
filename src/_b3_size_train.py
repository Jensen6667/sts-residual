# -*- coding: utf-8 -*-
"""Batch 3: do the neural branches work on large jurisdictions if they are trained on large jurisdictions only?
Variants (GPU cluster, variants/size.txt): trlarge (STS_TRAIN_SIZE=large), trmedlarge, trlargeall (+ 7 signals), trlargeon (+ onset time
key, theta 1.5); reference = the paper's final run (trained on all locations). For every variant, by population class
(18 small / 17 medium / 17 large) and horizon: WIS improvement % over the FluSight-ensemble of the Seasonal branch, the LSTM and
the GAT alone and of the blend as produced by 23c; plus, for the large class, an ORACLE blend = the best static weights
(Seasonal / LSTM / GAT on a 0.1 grid) chosen on the test rows themselves (an upper bound for any honest weight choice), next to
the simple two-term baseline on the same rows. Mean (and SD) over seeds.
Output report/batch3/size_train.csv.   usage: python _b3_size_train.py"""
import glob
import os
import re

import numpy as np
import pandas as pd

import _common_b3 as C
import _b3_score_variants as SV

pop = pd.Series(C.STATE_POP).drop('US')
order = pop.sort_values().index.tolist()
CLS = {l: ('small' if i < 18 else 'medium' if i < 35 else 'large') for i, l in enumerate(order)}
COMP = [('hybrid_correction', 'Seasonal alone'), ('lstm_correction', 'LSTM alone'), ('gat_correction', 'GAT alone'), ('blend_correction', 'blend (23c)')]
GRID = [(a / 10, b / 10) for a in range(11) for b in range(11 - a)]          # (w_lstm, w_gat); w_seasonal = 1 - both


def files_of(name, mode):
    fs = sorted(glob.glob(os.path.join(C.BASE, 'correction', f'v_{name}_{mode}_s[0-9]', 'blend_3way_results_honest.csv')))
    return fs


def cls_by_h(m, cls):
    mk = m['location'].map(CLS) == cls
    return C.by_h(m, mk)


ens = C.build_ens()
rows = []
for mode in ['loso', 'forward']:
    print(f"\n===== {mode}: WIS improvement % vs FluSight-ensemble by population class, mean over seeds, h0 / h1 / h2 / h3 =====")
    ref_files = C.LOSO_FILES if mode == 'loso' else C.FWD_FILES
    keys = C.load_blend(ref_files[0])[C.KEY]
    tt = C.apply_and_score(C.two_term(ens, mode).merge(keys, on=C.KEY, how='inner'), 'tt')
    for cls in ['small', 'medium', 'large']:
        v = cls_by_h(tt, cls)
        print(f"  {'simple two-term baseline':30s} {cls:7s} {C.fmt(v)}")
        for h in range(4):
            rows.append({'mode': mode, 'variant': 'two-term', 'component': 'two-term', 'class': cls, 'horizon': h, 'mean': v[h], 'sd': 0.0, 'n': 1})
    for name, label in [('PAPER', 'paper (trained on all)'), ('trlarge', 'trained on large + US'), ('trmedlarge', 'trained on medium + large + US'),
                        ('trlargeall', 'large + US, + 7 signals'), ('trlargeon', 'large + US, onset time key')]:
        fs = ref_files if name == 'PAPER' else files_of(name, mode)
        if not fs:
            print(f"  {label}: no files")
            continue
        per = {}                                                            # (component, class) -> list over seeds of 4 values
        orc, orw = [], []
        for f in fs:
            b = C.load_blend(f)
            for col, lab in COMP:
                m = SV.score(b, col, 'rel', False)
                for cls in ['small', 'medium', 'large']:
                    per.setdefault((lab, cls), []).append(cls_by_h(m, cls))
            # oracle static weights on the large class, per horizon
            bl = b[b['location'].map(CLS) == 'large'].copy()
            best = [(-1e9, None)] * 4
            for wl, wg in GRID:
                bl['_c'] = (1 - wl - wg) * bl['hybrid_correction'] + wl * bl['lstm_correction'] + wg * bl['gat_correction']
                m = SV.score(bl, '_c', 'rel', False)
                v = C.by_h(m, np.ones(len(m), bool))
                for h in range(4):
                    if v[h] > best[h][0]:
                        best[h] = (v[h], (round(1 - wl - wg, 1), wl, wg))
            orc.append([best[h][0] for h in range(4)])
            orw.append([best[h][1] for h in range(4)])
        print(f"  --- {label} (n={len(fs)})")
        for col, lab in COMP:
            for cls in ['small', 'medium', 'large']:
                a = np.array(per[(lab, cls)])
                mu, sd = a.mean(axis=0), (a.std(axis=0, ddof=1) if len(a) > 1 else np.zeros(4))
                print(f"      {lab:16s} {cls:7s} " + ' / '.join(f"{x:5.1f}+-{s:3.1f}" for x, s in zip(mu, sd)))
                for h in range(4):
                    rows.append({'mode': mode, 'variant': name, 'component': lab, 'class': cls, 'horizon': h, 'mean': mu[h], 'sd': sd[h], 'n': len(a)})
        a = np.array(orc)
        mu, sd = a.mean(axis=0), (a.std(axis=0, ddof=1) if len(a) > 1 else np.zeros(4))
        print(f"      {'ORACLE blend':16s} {'large':7s} " + ' / '.join(f"{x:5.1f}+-{s:3.1f}" for x, s in zip(mu, sd)) + '   weights S/T/G seed 0: ' + ' '.join(f"h{h}:{orw[0][h]}" for h in range(4)))
        for h in range(4):
            rows.append({'mode': mode, 'variant': name, 'component': 'oracle blend', 'class': 'large', 'horizon': h, 'mean': mu[h], 'sd': sd[h], 'n': len(a)})
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'size_train.csv'), index=False)
print('\nsaved', os.path.join(C.OUT, 'size_train.csv'))
