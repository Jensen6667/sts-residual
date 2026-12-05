# -*- coding: utf-8 -*-
"""Revision 2026-11-17: two supplementary figures.
  report/si_fig_epiweek_profile.pdf   epiweek-mean residual of the nine-team training ensemble, by season and horizon (R2#4)
  report/si_fig_improvement_vs_size.pdf  per-location WIS improvement against population and incidence (R2#16, R2#27, R4#3)
Read-only on the stored runs. usage: python _r4_figs.py"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _common_b3 as C
from _source_data import dump

plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
REP = os.path.join(C.BASE, 'report')
COL = {'2023-24': '#0072B2', '2024-25': '#D55E00', '2025-26': '#009E73'}

# ------------------------------------------------------------------ epiweek-mean residual profile
ens = C.build_ens()
e = ens[ens['location'] != 'US'].copy()
e['wk'] = e['epiweek'].where(e['epiweek'] >= 40, e['epiweek'] + 53)
fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9), sharey=True)
sd = []  # source data: one row per point of every line of the four panels
for h in range(4):
    ax = axes[h]
    ax.axvspan(49.5, 54.5, color='#efe4c5', lw=0, label='Target weeks EW50 to EW01' if h == 0 else None)
    ax.axhline(0, color='#aaaaaa', lw=0.6)
    for se in sorted(e['season'].unique()):
        g = e[(e['season'] == se) & (e['horizon'] == h)].groupby('wk')['rel_error'].mean()
        ax.plot(g.index, g.values, color=COL[se], lw=1.3, label=se.replace('-', u'–') if h == 0 else None)
        sd.append(g.rename('mean_residual_per_100k').reset_index().assign(panel='ABCD'[h], horizon=h, series=se))
    g = e[e['horizon'] == h].groupby('wk')['rel_error'].mean()
    ax.plot(g.index, g.values, color='#111111', lw=1.8, ls='--', label='Mean of the three seasons' if h == 0 else None)
    sd.append(g.rename('mean_residual_per_100k').reset_index().assign(panel='ABCD'[h], horizon=h, series='Mean of the three seasons'))
    ax.set_title(f'$h={h}$', fontsize=10)
    ticks = [40, 44, 48, 52, 56, 60, 64, 68, 72]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t if t <= 53 else t - 53) for t in ticks])
    ax.set_xlabel('Target epiweek')
    ax.text(-0.08 if h else -0.2, 1.08, 'ABCD'[h], transform=ax.transAxes, fontsize=12, fontweight='bold')
axes[0].set_ylabel('Mean residual of the training ensemble\n(admissions per 100,000; negative = underprediction)')
axes[0].legend(fontsize=7, frameon=False, loc='lower left')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(REP, f'si_fig_epiweek_profile.{ext}'))
plt.close(fig)
# Source data of the panels (written only when STS_SOURCE_DATA=1, see _source_data.py)
sd = pd.concat(sd).rename(columns={'wk': 'x_position'})
dump('si_fig_epiweek_profile', 'a-d', sd.assign(target_epiweek=sd['x_position'].where(sd['x_position'] <= 53, sd['x_position'] - 53)), 'A-D',
     'One panel per horizon: residual of the training ensemble (mean of the nine team models minus observed, per 100,000 population), averaged '
     'over the sub-national locations at each target week, for every season and for the seasons together. x_position is the target epiweek '
     'for the weeks 40 to 53 and the target epiweek + 53 for the weeks after the turn of the year; the shaded band of the figure (target weeks '
     'EW50 to EW01) covers x from 49.5 to 54.5.')

# ------------------------------------------------------------------ improvement against population and incidence
d = pd.read_csv(os.path.join(C.OUT, 'state_size_by_location.csv'), dtype={'location': str})
d = d[d['mode'] == 'loso']
LAB = ['AK', 'HI', 'PR', 'CA', 'WA', 'TX', 'FL', 'NY', 'WY', 'VT']
fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.2), sharey=True)
sd = []  # source data: one row per point of the eight panels
for h in range(4):
    g = d[d['horizon'] == h]
    for r, (xcol, xlab, logx) in enumerate([('pop', 'Population', True), ('mean_incidence', 'Mean weekly admissions per 100,000', False)]):
        ax = axes[r, h]
        ax.axhline(0, color='#aaaaaa', lw=0.6)
        ax.scatter(g[xcol], g['blend_imp'], s=16, color='#0072B2', edgecolor='white', linewidth=0.3, zorder=3)
        for _, row in g[g['abbr'].isin(LAB)].iterrows():
            ax.annotate(row['abbr'], (row[xcol], row['blend_imp']), textcoords='offset points', xytext=(3, 3), fontsize=6.5)
        if logx:
            ax.set_xscale('log')
        rho = spearmanr(g[xcol], g['blend_imp'])[0]
        ax.set_title((f'$h={h}$,  ' if r == 0 else '') + f'Spearman $\\rho$ = {rho:.2f}', fontsize=9)
        ax.set_xlabel(xlab)
        if h == 0:
            ax.set_ylabel('WIS improvement (%)')
        ax.text(-0.1 if h else -0.22, 1.08, 'ABCDEFGH'[r * 4 + h], transform=ax.transAxes, fontsize=12, fontweight='bold')
        print(f"h{h} {xcol}: Spearman {rho:.2f}, Pearson with log10(x) {np.corrcoef(np.log10(g[xcol]), g['blend_imp'])[0, 1]:.2f}, n {len(g)}")
        sd.append(pd.DataFrame({'panel': 'ABCDEFGH'[r * 4 + h], 'horizon': h, 'location': g['location'], 'state': g['abbr'], 'x_variable': xlab,
                                'x': g[xcol], 'wis_improvement_pct': g['blend_imp'], 'spearman_rho': rho}))
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(REP, f'si_fig_improvement_vs_size.{ext}'))
plt.close(fig)
# Source data of the panels (written only when STS_SOURCE_DATA=1, see _source_data.py)
dump('si_fig_improvement_vs_size', 'a-h', pd.concat(sd).sort_values(['panel', 'location']), 'A-H',
     'One point per sub-national location: reduction of the weighted interval score of the FluSight-ensemble by the correction (leave-one-season-out) '
     'in %, against the population of the location (A-D, logarithmic axis) and against its mean weekly hospital admissions per 100,000 population (E-H); '
     'one column of panels per horizon.')
print('saved', os.path.join(REP, 'si_fig_epiweek_profile.pdf'), os.path.join(REP, 'si_fig_improvement_vs_size.pdf'))
