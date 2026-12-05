# -*- coding: utf-8 -*-
"""Generate leak-free tab:ablation LaTeX rows from report/ablation_results.csv."""
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, 'report', 'ablation_results.csv'))
pv = df.pivot_table(index=['dataset', 'config'], columns='horizon', values='mae_imp%')
pv['mean'] = pv[[0, 1, 2, 3]].round(1).mean(axis=1)

ORDER = ['S only', 'T only', 'G only', 'S+T', 'S+G', 'T+G', 'Full (paper)']
LABEL = {'S only': 'Seasonal only ($S$)', 'T only': 'Temporal only ($T$)',
         'G only': 'Spatial only ($G$)', 'S+T': '$S+T$', 'S+G': '$S+G$',
         'T+G': '$T+G$', 'Full (paper)': r'\textbf{Full ($S{+}T{+}G$, paper)}'}
COLS = [0, 1, 2, 3, 'mean']


def cell(v, bold):
    s = f"$-{abs(v):.1f}$" if v < 0 else f"{v:.1f}"
    return rf"\textbf{{{s}}}" if bold else s


for ds_csv, ds_tex in [('Hospi', 'hospitalization'), ('ILI', 'ILI')]:
    if ds_csv not in pv.index.get_level_values(0):
        continue
    sub = pv.loc[ds_csv]
    mx = {c: sub[c].max() for c in COLS}
    print(rf"\multirow{{7}}{{*}}{{{ds_tex}}}")
    for cfg in ORDER:
        r = sub.loc[cfg]
        cells = " & ".join(cell(r[c], abs(r[c] - mx[c]) < 1e-9) for c in COLS)
        print(f"   & {LABEL[cfg]:<34} & {cells} \\\\")
    print(r"\midrule" if ds_csv == 'Hospi' else r"\bottomrule")
