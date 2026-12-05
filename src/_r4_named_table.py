# -*- coding: utf-8 -*-
"""Revision 2026-11-17 (R1#1): rows of the SI table on the four finished ensembles. For each model, the own-residual chain
(variants own-*, three seeds) and the transferred nine-team correction (five seeds) are scored on the SAME location-weeks,
those of the own-residual chain (it lacks the first weeks of a season and the weeks after a missed submission).
Output: report/r4_tables/named.tex   usage: python _r4_named_table.py"""
import glob
import os

import numpy as np

import _common_b3 as C

BS = chr(92)
SHORT = {'CU-ensemble': 'cu', 'UMass-flusion': 'umass', 'MIGHTE-Nsemble': 'mighte', 'UVAFluX-Ensemble': 'uvaflux'}
fr9 = [C.load_blend(f) for f in C.LOSO_FILES]


def n1(x):
    r = round(float(x), 1)
    if r == 0:
        r = 0.0
    return ('$-$' + f"{abs(r):.1f}") if r < 0 else f"{r:.1f}"


lines = []
for X, sh in SHORT.items():
    own = [C.apply_and_score(C.load_blend(f), 'blend_correction', X) for f in sorted(glob.glob(os.path.join(C.BASE, 'correction', f'v_own-{sh}_loso_s*', 'blend_3way_results_honest.csv')))]
    keys = own[0][C.KEY].drop_duplicates()
    tra = [C.apply_and_score(f, 'blend_correction', X).merge(keys, on=C.KEY, how='inner') for f in fr9]
    print(X, 'seeds own', len(own), 'transfer', len(tra), '| rows', len(own[0]), len(tra[0]), '| weeks per season', own[0].groupby('season')['reference_date'].nunique().to_dict())
    first = True
    for klab, ms in [('own residuals', own), ('transfer', tra)]:
        for se in ['2023-24', '2024-25', '2025-26', 'all']:
            sel = [(m if se == 'all' else m[m['season'] == se]) for m in ms]
            sel = [m[m['location'] != 'US'] for m in sel]
            w = np.mean([C.by_h(m) for m in sel], axis=0)
            a = np.mean([C.by_h(m, None, 'ae_o', 'ae_c') for m in sel], axis=0)
            co = np.mean([[100 * m[m['horizon'] == h]['cov95_o'].mean() for h in range(4)] for m in sel], axis=0)
            cc = np.mean([[100 * m[m['horizon'] == h]['cov95_c'].mean() for h in range(4)] for m in sel], axis=0)
            cells = [n1(x) for x in w] + [n1(x) for x in a] + [f"{co[h]:.0f}/{cc[h]:.0f}" for h in range(4)]
            lines.append(f"    {X.replace('_', BS + '_') if first else '':18s} & {klab if se == '2023-24' else '':14s} & {'All' if se == 'all' else se.replace('-', '--')} & " + ' & '.join(cells) + " " + BS + BS)
            first = False
            if se == 'all':
                print(f"   {klab:14s} all seasons: WIS {C.fmt(w)} | MAE {C.fmt(a)}")
        lines.append("    " + BS + "addlinespace[2pt]")
os.makedirs(os.path.join(C.BASE, 'report', 'r4_tables'), exist_ok=True)
open(os.path.join(C.BASE, 'report', 'r4_tables', 'named.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(lines[:-1]) + '\n')
print('rows written:', len(lines) - 1)
