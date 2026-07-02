# -*- coding: utf-8 -*-
"""Generate leak-free LaTeX for tab:perstate_hospi (S6), tab:perregion_ili (S7),
and tab:blend_weights, from the canonical honest blends."""
import os
import numpy as np
import pandas as pd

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


# ── S6: hospi per-state MAE imp vs FluSight-ensemble ────────────────────────
r = pd.read_csv(os.path.join(BASE, 'correction',
                'RESULT_hospi_corrected_vs_flusight_ens.csv'))
pv = imp_table(r, 'mae_corr', 'mae_fse')
rows = [(abbr(l), pv.loc[l, 0], pv.loc[l, 1], pv.loc[l, 2], pv.loc[l, 3],
         pv.loc[l, 'mean']) for l in pv.index]
half = (len(rows) + 1) // 2
left, right = rows[:half], rows[half:]
print('% ===== tab:perstate_hospi (S6), leak-free =====')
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

# ── S7: ILI per-region MAE imp vs CW ────────────────────────────────────────
b = pd.read_csv(os.path.join(BASE, 'old_flusight', 'blend_3way_honest.csv'))
cw = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))
cw = cw[['season', 'model_week', 'location', 'horizon', 'q0.5']].drop_duplicates(
    ['season', 'model_week', 'location', 'horizon'])
m = b.merge(cw, on=['season', 'model_week', 'location', 'horizon'], how='inner')
m['corrq'] = np.clip(m['q0.5'] + m['blend_correction'], 0, None)
m['ae_c'] = (m['corrq'] - m['target_value']).abs()
m['ae_o'] = (m['q0.5'] - m['target_value']).abs()
pv2 = imp_table(m, 'ae_c', 'ae_o')
print('\n% ===== tab:perregion_ili (S7), leak-free =====')
for l in pv2.index:
    print(f"    {l:<14} & {pv2.loc[l,0]:5.1f} & {pv2.loc[l,1]:5.1f} & "
          f"{pv2.loc[l,2]:5.1f} & {pv2.loc[l,3]:5.1f} & {pv2.loc[l,'mean']:5.1f} \\\\")
mr = [pv2[h].mean() for h in [0, 1, 2, 3]]
print(f"    \\textbf{{Mean (11)}} & \\textbf{{{mr[0]:.1f}}} & \\textbf{{{mr[1]:.1f}}} & "
      f"\\textbf{{{mr[2]:.1f}}} & \\textbf{{{mr[3]:.1f}}} & \\textbf{{{np.mean(mr):.1f}}} \\\\")

# ── tab:blend_weights (mean w per horizon) ──────────────────────────────────
bh = pd.read_csv(os.path.join(BASE, 'correction', 'blend_3way_results_honest.csv'))
print('\n% ===== tab:blend_weights, leak-free =====')
for h in [0, 1, 2, 3]:
    wh = bh[bh.horizon == h][['w_hybrid', 'w_lstm', 'w_gat']].mean()
    wi = b[b.horizon == h][['w_hybrid', 'w_lstm', 'w_gat']].mean()
    print(f"    $h={h}$ & {wh.w_hybrid:.2f} & {wh.w_lstm:.2f} & {wh.w_gat:.2f} & "
          f"{wi.w_hybrid:.2f} & {wi.w_lstm:.2f} & {wi.w_gat:.2f} \\\\")
