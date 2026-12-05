# -*- coding: utf-8 -*-
"""Revision 2026-11-17: score the branch ablation of the final run (outputs of _r4_ablation.sh).
WIS / MAE improvement (%) over the FluSight-ensemble, pooled over the 52 sub-national locations (the rule of Table 1)
and for the US, mean over five seeds. usage: python _r4_ablation_score.py"""
import os

import numpy as np
import pandas as pd

import _common_b3 as C

D = os.path.join(C.BASE, 'correction', '_r4_ablation')
BS = chr(92)
LAB = {'S': 'Seasonal only ($S$)', 'T': 'Temporal only ($T$)', 'G': 'Spatial only ($G$)', 'ST': '$S+T$', 'SG': '$S+G$', 'TG': '$T+G$', 'STG': 'Full ($S{+}T{+}G$)'}
rows = []
for mode in ['loso', 'forward']:
    for tag in ['S', 'T', 'G', 'ST', 'SG', 'TG', 'STG']:
        res = {k: [] for k in ['sw', 'sm', 'nw', 'nm']}
        ws = []
        for seed in range(5):
            f = os.path.join(D, f'{mode}_{tag}_s{seed}.csv')
            if not os.path.exists(f):
                print('missing', f)
                continue
            b = C.load_blend(f)
            m = C.apply_and_score(b, 'blend_correction')
            res['sw'].append(C.by_h(m, C.sub(m)))
            res['sm'].append(C.by_h(m, C.sub(m), 'ae_o', 'ae_c'))
            res['nw'].append(C.by_h(m, C.nat(m)))
            res['nm'].append(C.by_h(m, C.nat(m), 'ae_o', 'ae_c'))
            ws.append(b.groupby('horizon')[['w_hybrid', 'w_lstm', 'w_gat']].mean().values)
        r = {'mode': mode, 'config': tag, 'n': len(res['sw'])}
        for k in res:
            v = np.mean(res[k], axis=0)
            sd = np.std(res[k], axis=0, ddof=1) if len(res[k]) > 1 else np.zeros(4)
            for h in range(4):
                r[f'{k}{h}'] = v[h]
                r[f'{k}{h}_sd'] = sd[h]
            r[f'{k}_mean'] = v.mean()
        rows.append(r)
        print(f"{mode:7s} {tag:4s} n={r['n']} | Sub WIS {C.fmt([r[f'sw{h}'] for h in range(4)])} (mean {r['sw_mean']:.1f}) | Sub MAE {C.fmt([r[f'sm{h}'] for h in range(4)])} (mean {r['sm_mean']:.1f}) "
              f"| Nat WIS {C.fmt([r[f'nw{h}'] for h in range(4)])} | Nat MAE {C.fmt([r[f'nm{h}'] for h in range(4)])} | mean weights h0 {np.round(np.mean(ws, axis=0)[0], 2).tolist()} h2 {np.round(np.mean(ws, axis=0)[2], 2).tolist()}")
a = pd.DataFrame(rows)
a.to_csv(os.path.join(C.BASE, 'report', 'r4', 'ablation_final.csv'), index=False)


def cell(v, best):
    s = ('$-$' + f"{abs(v):.1f}") if v < 0 else f"{v:.1f}"
    return (BS + 'textbf{' + s + '}') if best else s


for mode in ['loso', 'forward']:
    x = a[a['mode'] == mode].set_index('config')
    lines = []
    for tag in ['S', 'T', 'G', 'ST', 'SG', 'TG', 'STG']:
        cells = []
        for k in ['sw', 'sm']:
            cols = [f'{k}{h}' for h in range(4)] + [f'{k}_mean']
            for cname in cols:
                cells.append(cell(x.loc[tag, cname], abs(x.loc[tag, cname] - x[cname].max()) < 0.05))
        lines.append(f"    & {LAB[tag]:36s} & " + ' & '.join(cells) + ' ' + BS + BS)
    open(os.path.join(C.BASE, 'report', 'r4', f'tab_ablation_rows_{mode}.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
# regression: the full blend must equal the stored final run
for mode, src in [('loso', '_team9_gat1l_seed'), ('forward', '_team9_forward_gat1l_seed')]:
    dmax = 0.0
    for seed in range(5):
        x = pd.read_csv(os.path.join(D, f'{mode}_STG_s{seed}.csv'))
        y = pd.read_csv(os.path.join(C.BASE, 'correction', f'{src}{seed}', 'blend_3way_results_honest.csv'))
        dmax = max(dmax, float(np.abs(x['blend_correction'].values - y['blend_correction'].values).max()) if len(x) == len(y) else np.inf)
    print(f"regression {mode}: max |full-blend ablation - stored final run| over 5 seeds = {dmax}")
