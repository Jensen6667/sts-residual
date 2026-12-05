# -*- coding: utf-8 -*-
"""Revision 2026-11-17: a few remaining numbers on stored runs (read-only).
 1. neural chain with every input window one more week old (variant lag1; R2#9)
 2. isolated jurisdictions (AK, HI, PR): each branch alone and the fixed two-term shift, which uses no graph (R2#16)
usage: python _r4_more.py"""
import glob
import os

import numpy as np
import pandas as pd

import _common_b3 as C

print("== 1. one more week of reporting lag, full chain (variant lag1), WIS imp % vs FE")
for mode, base_files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    vf = sorted(glob.glob(os.path.join(C.BASE, 'correction', f'v_lag1_{mode}_s[0-4]', 'blend_3way_results_honest.csv')))
    for lab, files in [('main (lag as in the paper)', base_files), (f'lag1 ({len(vf)} seeds)', vf)]:
        if not files:
            continue
        S = [C.apply_and_score(C.load_blend(f), 'blend_correction') for f in files]
        sub = np.array([C.by_h(m, C.sub(m)) for m in S])
        nat = np.array([C.by_h(m, C.nat(m)) for m in S])
        sea = np.mean([C.by_h(C.apply_and_score(C.load_blend(f), 'hybrid_correction'), None) for f in files[:1]], axis=0)
        m0 = C.apply_and_score(C.load_blend(files[0]), 'hybrid_correction')
        print(f"  {mode:7s} {lab:28s} blend Sub {C.fmt(sub.mean(0))} (SD {C.fmt(sub.std(0, ddof=1) if len(S) > 1 else np.zeros(4))}) | Nat {C.fmt(nat.mean(0))} | Seasonal alone Sub {C.fmt(C.by_h(m0, C.sub(m0)))} Nat {C.fmt(C.by_h(m0, C.nat(m0)))}")

print("\n== 2. AK / HI / PR and the other 49 sub-national locations: WIS imp % (LOSO), h0/h1/h2/h3")
frames = [C.load_blend(f) for f in C.LOSO_FILES]
ens = C.build_ens()
tt = C.two_term(ens, 'loso').merge(frames[0][C.KEY], on=C.KEY, how='inner')
ISO = ['02', '15', '72']
for lab, col, fl in [('blend (5 seeds)', 'blend_correction', frames), ('Seasonal alone', 'hybrid_correction', frames[:1]), ('LSTM alone (5 seeds)', 'lstm_correction', frames),
                     ('GAT alone (5 seeds)', 'gat_correction', frames), ('fixed two-term (no graph)', 'tt', [tt])]:
    S = [C.apply_and_score(f, col) for f in fl]
    iso = np.mean([C.by_h(m, m['location'].isin(ISO)) for m in S], axis=0)
    oth = np.mean([C.by_h(m, C.sub(m) & ~m['location'].isin(ISO)) for m in S], axis=0)
    each = {a: np.mean([C.by_h(m, m['location'] == a) for m in S], axis=0) for a in ISO}
    print(f"  {lab:26s} AK+HI+PR pooled {C.fmt(iso)} | other 49 {C.fmt(oth)} | AK {C.fmt(each['02'])} | HI {C.fmt(each['15'])} | PR {C.fmt(each['72'])}")
m = C.apply_and_score(frames[0], 'blend_correction')
g = m[m['horizon'] == 0].groupby('location')['target_value'].mean()
print("  mean weekly admissions: AK %.0f, HI %.0f, PR %.0f; median of the other 49: %.0f; smallest five: %s" % (g['02'], g['15'], g['72'], g[~g.index.isin(ISO + ['US'])].median(), g.drop('US').sort_values().head(6).round(0).to_dict()))
