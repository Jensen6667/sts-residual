# -*- coding: utf-8 -*-
"""Print the LaTeX rows of the ILI per-region table (Table S8) and of the ILI blend weights (Table S3) from
old_flusight/blend_3way_honest.csv; the first-version hospitalization blocks run only if their input files are present."""
import os
import numpy as np
import pandas as pd

from _ili_blend import load_ili_blend

BASE = os.path.dirname(os.path.abspath(__file__))
FIPS = {'01':'AL','02':'AK','04':'AZ','05':'AR','06':'CA','08':'CO','09':'CT',
        '10':'DE','11':'DC','12':'FL','13':'GA','15':'HI','16':'ID','17':'IL',
        '18':'IN','19':'IA','20':'KS','21':'KY','22':'LA','23':'ME','24':'MD',
        '25':'MA','26':'MI','27':'MN','28':'MS','29':'MO','30':'MT','31':'NE',
        '32':'NV','33':'NH','34':'NJ','35':'NM','36':'NY','37':'NC','38':'ND',
        '39':'OH','40':'OK','41':'OR','42':'PA','44':'RI','45':'SC','46':'SD',
        '47':'TN','48':'TX','49':'UT','50':'VT','51':'VA','53':'WA','54':'WV',
        '55':'WI','56':'WY','72':'PR'}


def abbr(loc):
    loc = str(loc)
    return 'US' if loc == 'US' else FIPS.get(loc.zfill(2), loc)


def imp_table(df, ae_c, ae_o, key='location'):
    g = (df.groupby([key, 'horizon'])
           .apply(lambda d: 100 * (1 - d[ae_c].sum() / d[ae_o].sum()))
           .reset_index(name='imp'))
    pv = g.pivot(index=key, columns='horizon', values='imp')
    pv['mean'] = pv[[0, 1, 2, 3]].mean(axis=1)
    return pv.sort_values('mean', ascending=False)


# -- first version: hospi per-state MAE imp vs FluSight-ensemble --------------
# The per-state table of the revised paper (Table S7) is written by _r4_tables.py; this block prints the first-version
# table and runs only if the result file of 46_hospi_vs_flusight_ens.py is present.
RESULT_HOSPI = os.path.join(BASE, 'correction', 'RESULT_hospi_corrected_vs_flusight_ens.csv')
if os.path.exists(RESULT_HOSPI):
    r = pd.read_csv(RESULT_HOSPI)
    pv = imp_table(r, 'mae_corr', 'mae_fse')
    rows = [(abbr(l), pv.loc[l, 0], pv.loc[l, 1], pv.loc[l, 2], pv.loc[l, 3],
             pv.loc[l, 'mean']) for l in pv.index]
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:]
    print('% ===== tab:perstate_hospi (first version) =====')
    for i in range(half):
        a = left[i]
        ls = f"{a[0]:<3} & {a[1]:5.1f} & {a[2]:5.1f} & {a[3]:5.1f} & {a[4]:5.1f} & {a[5]:5.1f}"
        if i < len(right):
            b = right[i]
            rs = f"{b[0]:<3} & {b[1]:5.1f} & {b[2]:5.1f} & {b[3]:5.1f} & {b[4]:5.1f} & {b[5]:5.1f}"
        else:
            rs = "    &       &       &       &       &      "
        print(f"    {ls}   & {rs} \\\\")
    mh = [pv[h].mean() for h in [0, 1, 2, 3]]
    print(f"    \\multicolumn{{12}}{{l}}{{\\textbf{{Mean (53 locations):}}\\quad "
          f"$h=0$: {mh[0]:.1f} \\quad $h=1$: {mh[1]:.1f} \\quad $h=2$: {mh[2]:.1f} "
          f"\\quad $h=3$: {mh[3]:.1f} \\quad Overall: {np.mean(mh):.1f}}} \\\\")

# -- Table S8: ILI per-region MAE imp vs CW ----------------------------------
b = load_ili_blend(os.path.join(BASE, 'old_flusight', 'blend_3way_honest.csv'))   # with the overcorrection safeguard
cw = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))
cw = cw[['season', 'model_week', 'location', 'horizon', 'q0.5']].drop_duplicates(
    ['season', 'model_week', 'location', 'horizon'])
m = b.merge(cw, on=['season', 'model_week', 'location', 'horizon'], how='inner')
m['corrq'] = np.clip(m['q0.5'] + m['blend_correction'], 0, None)
m['ae_c'] = (m['corrq'] - m['target_value']).abs()
m['ae_o'] = (m['q0.5'] - m['target_value']).abs()
pv2 = imp_table(m, 'ae_c', 'ae_o')
print('\n% ===== tab:perregion_ili (Table S8) =====')
for l in pv2.index:
    print(f"    {l:<14} & {pv2.loc[l,0]:5.1f} & {pv2.loc[l,1]:5.1f} & "
          f"{pv2.loc[l,2]:5.1f} & {pv2.loc[l,3]:5.1f} & {pv2.loc[l,'mean']:5.1f} \\\\")
mr = [pv2[h].mean() for h in [0, 1, 2, 3]]
print(f"    \\textbf{{Mean (11)}} & \\textbf{{{mr[0]:.1f}}} & \\textbf{{{mr[1]:.1f}}} & "
      f"\\textbf{{{mr[2]:.1f}}} & \\textbf{{{mr[3]:.1f}}} & \\textbf{{{np.mean(mr):.1f}}} \\\\")

# -- tab:blend_weights (mean w per horizon) ----------------------------------
# The hospitalization columns of the revised table come from _b3_sensitivity.py (report/batch3/fold_hyperparameters.csv);
# the first-version columns are printed only if a blend file is placed at the path below.
HOSPI_BLEND = os.path.join(BASE, 'correction', 'blend_3way_results_honest.csv')
bh = pd.read_csv(HOSPI_BLEND) if os.path.exists(HOSPI_BLEND) else None
print('\n% ===== tab:blend_weights (Table S3, ILI columns) =====')
for h in [0, 1, 2, 3]:
    wi = b[b.horizon == h][['w_hybrid', 'w_lstm', 'w_gat']].mean()
    if bh is None:
        print(f"    $h={h}$ (ILI) & {wi.w_hybrid:.2f} & {wi.w_lstm:.2f} & {wi.w_gat:.2f} \\\\")
        continue
    wh = bh[bh.horizon == h][['w_hybrid', 'w_lstm', 'w_gat']].mean()
    print(f"    $h={h}$ & {wh.w_hybrid:.2f} & {wh.w_lstm:.2f} & {wh.w_gat:.2f} & "
          f"{wi.w_hybrid:.2f} & {wi.w_lstm:.2f} & {wi.w_gat:.2f} \\\\")
