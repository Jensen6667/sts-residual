# -*- coding: utf-8 -*-
"""Fig2 v2 inset coordinate plots, matching the advisor's GPT mock.
Real hospi data (US national, 2024-25, h=2 for the prediction/residual panels;
h=0 multi-season for the seasonal panels). Transparent PNG + vector PDF."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

B = os.environ.get("STS_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(B, 'figures')
plt.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.linewidth': 0.9})
OBS = '#1a1a1a'; ENSG = '#8f8f8f'; BANDG = '#c2c2c2'
TEAL = '#2E8B8B'; ORANGE = '#E8843C'; GOLD = '#E0B84C'
EWT = [9, 13, 23, 33]; EWL = ['49', '1', '11', '21']
def swk(ew): return ew - 40 if ew >= 40 else ew + 12
def save(fig, n, white=False):
    fc = 'white' if white else 'none'
    fig.savefig(os.path.join(OUT, f'fig2v2_{n}.png'), dpi=300, bbox_inches='tight',
                transparent=not white, facecolor=fc)
    fig.savefig(os.path.join(OUT, f'fig2v2_{n}.pdf'), bbox_inches='tight',
                transparent=not white, facecolor=fc)
    plt.close(fig)
def ewx(ax):
    ax.set_xticks(EWT); ax.set_xticklabels(EWL, fontsize=7); ax.tick_params(labelsize=7)
    ax.set_xlabel('Epiweek', fontsize=8, labelpad=1)
def hide(ax, keep=('left', 'bottom')):
    for k, sp in ax.spines.items():
        sp.set_visible(k in keep)

bl = pd.read_csv(os.path.join(B, 'correction', 'blend_3way_results_honest.csv'))
bl['epiweek'] = bl['epiweek'].astype(int); bl['location'] = bl['location'].astype(str)
us = bl[bl.location == 'US'].copy(); us['swk'] = us['epiweek'].map(swk)
us['reference_date'] = pd.to_datetime(us['reference_date'])
aqf = pd.read_parquet(os.path.join(B, 'data', 'all_quantile_forecasts.parquet'))
aqf['location'] = aqf['location'].astype(str); aqf['reference_date'] = pd.to_datetime(aqf['reference_date'])

SE, HO = '2024-25', 2
d = us[(us.season == SE) & (us.horizon == HO)].copy()
qq = aqf[(aqf.location == 'US') & (aqf.horizon == HO)][['reference_date', 'q0.025', 'q0.5', 'q0.975']]
m = d.merge(qq, on='reference_date', how='left').sort_values('swk')
x = m['swk'].values
obs = m['target_value'].values / 1000
ens = m['ensemble_mean'].values / 1000
lo = m['q0.025'].values / 1000; hi = m['q0.975'].values / 1000
corr = m['blend_correction'].values
cmed = np.clip(m['ensemble_mean'].values + corr, 0, None) / 1000
clo = np.clip(m['q0.025'].values + corr, 0, None) / 1000
chi = np.clip(m['q0.975'].values + corr, 0, None) / 1000
YL = (0, 66)
LEG = dict(fontsize=6.5, frameon=False, loc='upper right', handlelength=1.5,
           labelspacing=0.28, borderpad=0.1)

# 1. baseline ensemble forecast + observations  (grey)
fig, ax = plt.subplots(figsize=(6.0, 1.9))
ax.fill_between(x, lo, hi, color=BANDG, alpha=0.55, lw=0, label='95% interval')
ax.plot(x, ens, color=ENSG, lw=1.6, ls=(0, (5, 2)), label='Ensemble forecast')
ax.plot(x, obs, color=OBS, lw=2.0, label='Observed')
ax.set_xlim(x.min(), x.max()); ax.set_ylim(*YL)
ax.set_ylabel('Hosp. (k)', fontsize=8); ewx(ax); hide(ax)
ax.legend(**LEG)
save(fig, 'baseline_obs', white=True)

# 2. shared residual structure  (orange residual + band, twin axis)
rmed = (m['target_value'].values - m['q0.5'].values) / 1000
rlo = (m['target_value'].values - m['q0.975'].values) / 1000
rhi = (m['target_value'].values - m['q0.025'].values) / 1000
scale = m['target_value'].mean()
fig, ax = plt.subplots(figsize=(6.0, 1.9))
ax.fill_between(x, rlo, rhi, color=BANDG, alpha=0.55, lw=0, label='95% interval')
ax.axhline(0, color='gray', lw=0.7, ls=(0, (4, 3)))
ax.plot(x, rmed, color=ORANGE, lw=1.9, label='Residual')
ax.set_xlim(x.min(), x.max())
ax.set_ylabel('Hosp. (k)', fontsize=8); ewx(ax); hide(ax, keep=('left', 'bottom'))
sec = ax.secondary_yaxis('right', functions=(lambda v: v * 1000 / scale, lambda v: v * scale / 1000))
sec.set_ylabel('Residual error', fontsize=8); sec.tick_params(labelsize=7)
ax.legend(**LEG)
save(fig, 'shared_residual', white=True)

# 7. before  (teal)
fig, ax = plt.subplots(figsize=(4.5, 1.9))
ax.fill_between(x, lo, hi, color=TEAL, alpha=0.16, lw=0, label='95% interval')
ax.plot(x, ens, color=TEAL, lw=1.7, ls=(0, (5, 2)), label='Ensemble forecast')
ax.plot(x, obs, color=OBS, lw=2.0, label='Observed')
ax.set_xlim(x.min(), x.max()); ax.set_ylim(*YL)
ax.set_ylabel('Hosp. (k)', fontsize=8); ewx(ax); hide(ax)
ax.legend(**LEG)
save(fig, 'before')

# 9. after  (orange corrected)
fig, ax = plt.subplots(figsize=(4.5, 1.9))
ax.fill_between(x, clo, chi, color=ORANGE, alpha=0.16, lw=0, label='95% interval')
ax.plot(x, cmed, color=ORANGE, lw=1.8, label='Corrected forecast')
ax.plot(x, obs, color=OBS, lw=2.0, label='Observed')
ax.set_xlim(x.min(), x.max()); ax.set_ylim(*YL)
ax.set_ylabel('Hosp. (k)', fontsize=8); ewx(ax); hide(ax)
ax.legend(**LEG)
save(fig, 'after')

# 8. learned residual  (orange, no axes)
fig, ax = plt.subplots(figsize=(3.0, 1.4))
ax.axhline(0, color='gray', lw=0.8, ls=(0, (4, 3)))
ax.fill_between(x, 0, corr / 1000, color=ORANGE, alpha=0.28, lw=0)
ax.plot(x, corr / 1000, color=ORANGE, lw=2.2)
ax.set_xlim(x.min(), x.max()); ax.set_xticks([]); ax.set_yticks([]); hide(ax, keep=())
save(fig, 'learned')

# 3. multiple seasons by epiweek  (residual r = y - yhat = -ensemble_error)
fig, ax = plt.subplots(figsize=(3.0, 1.5))
for s, c in [('2023-24', TEAL), ('2024-25', ORANGE), ('2025-26', GOLD)]:
    g = us[(us.season == s) & (us.horizon == 0)].sort_values('swk')
    ax.plot(g['swk'], -g['ensemble_error'] / 1000, color=c, lw=1.6, solid_capstyle='round')
ax.axhline(0, color='0.55', lw=0.7, ls=(0, (4, 3)))
ax.set_xlim(0, 33); ax.set_xticks([]); ax.set_yticks([])
ax.set_ylabel('Residual', fontsize=8); hide(ax, keep=('left',))
save(fig, 'multiseason')

# 4. recurring seasonal bias  (cross-season epiweek mean, teal)
g = us[us.horizon == 0].groupby('swk')['ensemble_error'].mean().sort_index()
fig, ax = plt.subplots(figsize=(3.0, 1.5))
ax.axhline(0, color='0.55', lw=0.7, ls=(0, (4, 3)))
ax.plot(g.index, -g.values / 1000, color=TEAL, lw=2.2, solid_capstyle='round')
ax.set_xlim(0, 33); ax.set_xticks([]); ax.set_yticks([])
ax.set_ylabel('Residual', fontsize=8); hide(ax, keep=('left',))
save(fig, 'seasonal_bias')

# 5. recent residuals  (small teal trace)
g = us[(us.season == SE) & (us.horizon == 0)].sort_values('swk')
fig, ax = plt.subplots(figsize=(1.7, 0.85))
ax.plot(g['swk'], -g['ensemble_error'] / 1000, color=TEAL, lw=1.5, solid_capstyle='round')
ax.axhline(0, color='0.7', lw=0.5, ls=(0, (4, 3))); ax.axis('off')
save(fig, 'recent_residuals')

# 6. disease dynamics  (small black epidemic curve)
fig, ax = plt.subplots(figsize=(1.7, 0.85))
ax.fill_between(g['swk'], 0, g['target_value'] / 1000, color=OBS, alpha=0.06)
ax.plot(g['swk'], g['target_value'] / 1000, color=OBS, lw=1.7)
ax.set_ylim(bottom=0); ax.axis('off')
save(fig, 'disease_dynamics')

print('saved fig2v2: baseline_obs shared_residual before after learned '
      'multiseason seasonal_bias recent_residuals disease_dynamics')
