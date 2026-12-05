# -*- coding: utf-8 -*-
"""SI Fig - ILI counterpart of paper Fig 1 at the chosen horizon.

7 ILI seasons (2010-11 through 2016-17), US National only. Two columns:
  Left  - per-season component-model error trajectories (gray) overlaid on
          weighted ILI percentage (wILI%, black) and the median-ensemble
          error trajectory (red).
  Right - classical PCoA (metric MDS on Euclidean distances) of the
          per-model error time series, with the median-of-21 ensemble and a
          synthetic PERFECT (error=0) point shown for reference.

Horizon selectable via env var SI_FIG1_HORIZON (default 0).
Output: report/si_fig1_ili_h{h}.{png,pdf}
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.impute import SimpleImputer
from scipy.spatial.distance import pdist, squareform
from _source_data import dump
warnings.filterwarnings('ignore')

BASE = os.path.dirname(__file__)
H = int(os.environ.get('SI_FIG1_HORIZON', '0'))
# Revision (2026-11-17): SI_FIG1_UNZOOM=1 draws every PCoA panel at its full extent (R2#25, suffix _full);
# SI_FIG1_PAIRWISE=1 excludes missing weeks pairwise instead of setting them to zero error (R2#3, suffix _pairwise).
UNZOOM = os.environ.get('SI_FIG1_UNZOOM', '0') == '1'
PAIRWISE = os.environ.get('SI_FIG1_PAIRWISE', '0') == '1'
SEASONS = ['2010/2011', '2011/2012', '2012/2013', '2013/2014',
           '2014/2015', '2015/2016', '2016/2017']

C_TRUTH = '#1a1a1a'; C_MODEL = '#7a7a7a'; C_AVG = '#EA9E58'
C_ENS = '#51999F';   C_PERFECT = '#ED8D5A'
C_DOT = '#4198AC'

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 10,
    'axes.labelsize': 10, 'axes.titlesize': 11,
    'xtick.labelsize': 9,  'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.linewidth': 0.7, 'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# -- Load ------------------------------------------------------------------
pm = pd.read_parquet(os.path.join(BASE, 'old_flusight',
                                   'per_model_quantiles_ili.parquet'))
pm = pm[(pm['location'] == 'US National') & (pm['horizon'] == H)].copy()
# scale = season-mean wILI for normalization (matches main pipeline's S
# choice for the per-season relative error visual; PCoA uses raw errors).
pm['err'] = pm['q0.5'] - pm['target_value']
loc_s = pm.groupby('season')['target_value'].mean().clip(lower=0.1)
pm['scale'] = pm['season'].map(loc_s)
pm['rel_err'] = pm['err'] / pm['scale']

# Per-season median-ensemble (over 21 models) and truth
ens = pm.groupby(['season', 'model_week']).agg(
    truth=('target_value', 'first'),
    ens_med=('q0.5', 'median'),
).reset_index()
ens['ens_err'] = ens['ens_med'] - ens['truth']
ens['scale'] = ens['season'].map(loc_s)
ens['ens_rel'] = ens['ens_err'] / ens['scale']


def _pcoa(sub, season):
    ens_row = ens[ens['season'] == season].set_index('model_week')['ens_err']
    ens_row = ens_row.reindex(sub.columns).rename('ENS-median')
    zero = pd.Series([0.0] * sub.shape[1], index=sub.columns, name='PERFECT')
    aug = pd.concat([sub, ens_row.to_frame().T, zero.to_frame().T])
    n_missing = int(np.isnan(sub.values.astype(float)).sum())
    print(f'  season {season} h{H}: {sub.shape[0]} models x {sub.shape[1]} weeks, missing (model, week) cells: {n_missing}')
    if PAIRWISE:  # R2#3: exclude missing weeks pairwise instead of setting them to zero error
        A = aug.values.astype(float)
        nA = A.shape[0]
        D2 = np.zeros((nA, nA))
        for i in range(nA):
            for j in range(i + 1, nA):
                ok = ~np.isnan(A[i]) & ~np.isnan(A[j])
                D2[i, j] = D2[j, i] = (np.mean((A[i, ok] - A[j, ok]) ** 2) * A.shape[1]) if ok.any() else 0.0
    else:
        X = SimpleImputer(strategy='constant', fill_value=0.0).fit_transform(aug.values)
        D2 = squareform(pdist(X, metric='euclidean')) ** 2
    n = D2.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh(B)
    o = np.argsort(vals)[::-1]
    vals, vecs = vals[o], vecs[:, o]
    emb = vecs[:, :2] * np.sqrt(np.maximum(vals[:2], 0.0))
    pct = np.maximum(vals[:2], 0.0) / np.maximum(vals, 0.0).sum() * 100
    # Orient so PERFECT (last row) is at min PCo1
    if emb[-1, 0] > emb[:, 0].mean():
        emb[:, 0] = -emb[:, 0]
    return emb, aug.index.tolist(), pct


def per_season_pcoa(season):
    sub = pm[pm['season'] == season].pivot_table(
        index='model', columns='model_week', values='err', aggfunc='first')
    if sub.shape[1] < 3:
        return None, None, None, []
    # Keep all models; the panel axes are zoomed to the cluster later so a few
    # extreme-error models fall off-scale for legibility (data unchanged).
    return _pcoa(sub, season)


# -- Figure ----------------------------------------------------------------
n_seasons = len(SEASONS)
fig, axes = plt.subplots(n_seasons, 2,
                         figsize=(10.5, 1.9 * n_seasons + 0.6),
                         gridspec_kw={'width_ratios': [1.15, 1.25]})
fig.subplots_adjust(hspace=0.45, wspace=0.32, left=0.06,
                    right=0.97, top=0.95, bottom=0.05)
panel_letters = list('ABCDEFG') + list('HIJKLMN')
sd_lines, sd_points = [], []  # source data of the left and of the right panels, written at the end of the script

for ri, season in enumerate(SEASONS):
    # -- Left: error trajectory --
    ax = axes[ri, 0]
    sub = pm[pm['season'] == season]
    es = ens[ens['season'] == season].sort_values('model_week')
    ax.fill_between(es['model_week'], 0, es['truth'], color=C_TRUTH, alpha=0.08)
    ax.plot(es['model_week'], es['truth'], color=C_TRUTH, lw=1.4)
    ax.set_ylabel('wILI %', color=C_TRUTH, fontsize=10)
    lines = [('Truth (wILI %)', '', 'wILI (%)', es['model_week'], es['truth'])]  # source data: every line of the panel

    ax2 = ax.twinx()
    for m in sub['model'].unique():
        sm = sub[sub['model'] == m].sort_values('model_week')
        ax2.plot(sm['model_week'], sm['rel_err'], color=C_MODEL,
                 alpha=0.55, lw=0.7)
        lines.append(('Component-model error', m, 'relative error', sm['model_week'], sm['rel_err']))
    ax2.plot(es['model_week'], es['ens_rel'], color=C_AVG, lw=2.0, zorder=5)
    lines.append(('Median-ensemble error', '', 'relative error', es['model_week'], es['ens_rel']))
    ax2.axhline(0, color='gray', lw=0.3, ls='--')
    ax2.tick_params(axis='y', labelcolor=C_AVG, labelsize=8)
    ax2.set_ylabel('Relative error', color=C_AVG, fontsize=10)
    ax.tick_params(axis='y', labelcolor=C_TRUTH, labelsize=8)
    ax.set_title(f'Season {season}', fontweight='bold', fontsize=11, loc='left')
    ax.text(-0.13, 1.13, panel_letters[ri],
            transform=ax.transAxes, fontsize=13, fontweight='bold',
            va='top', ha='left')
    if ri == n_seasons - 1:
        ax.set_xlabel('MMWR week')

    # Source data of the left panel: one row per point of every line, with the MMWR week of its position
    wk = sub.drop_duplicates('model_week').set_index('model_week')['calendar_week']
    sd_lines.append(pd.concat([pd.DataFrame({'series': s, 'model': m, 'unit': u, 'model_week': w.values, 'value': v.values})
                               for s, m, u, w, v in lines])
                    .assign(panel=panel_letters[ri], season=season, horizon=H, reference_epiweek=lambda d: d['model_week'].map(wk)))

    # -- Right: PCoA --
    ax_u = axes[ri, 1]
    emb, labels, pct = per_season_pcoa(season)
    if emb is None:
        ax_u.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                  transform=ax_u.transAxes)
    else:
        nm = len(labels) - 2  # exclude ENS-median and PERFECT
        for i in range(nm):
            ax_u.scatter(*emb[i], c=C_DOT, s=30, marker='o',
                         edgecolors='k', linewidth=0.4, zorder=3)
        ax_u.scatter(*emb[nm], c=C_ENS, s=70, marker='D',
                     edgecolors='k', linewidth=0.7, zorder=4)
        ax_u.scatter(*emb[nm + 1], c=C_PERFECT, s=95, marker='*',
                     edgecolors='k', linewidth=0.5, zorder=6)
        ax_u.set_xlabel(f'PCo1 ({pct[0]:.0f}%)', fontsize=8)
        ax_u.set_ylabel(f'PCo2 ({pct[1]:.0f}%)', fontsize=8)
        ax_u.tick_params(labelsize=7)
        # ensure all 3 markers are visible
        xs = emb[:, 0]; ys = emb[:, 1]
        # Zoom to the model cluster + ensemble + perfect; extreme-error models
        # fall off-scale for legibility (all points remain in the data).
        def _view(v):
            core = v[:nm]
            med = np.median(core); mad = np.median(np.abs(core - med)) + 1e-9
            lo = min(med - 3.0 * 1.4826 * mad, v[nm], v[nm + 1])
            hi = max(med + 3.0 * 1.4826 * mad, v[nm], v[nm + 1])
            pad = 0.10 * (hi - lo or 1)
            return lo - pad, hi + pad
        if UNZOOM:  # R2#25: full extent, every model inside the panel
            for setter, v in ((ax_u.set_xlim, xs), (ax_u.set_ylim, ys)):
                pad = 0.06 * ((v.max() - v.min()) or 1)
                setter(v.min() - pad, v.max() + pad)
        else:
            ax_u.set_xlim(*_view(xs))
            ax_u.set_ylim(*_view(ys))
        # Source data of the PCoA panel: every point passed to the plot, and whether it lies inside the axis limits
        xl, yl = ax_u.get_xlim(), ax_u.get_ylim()
        sd_points.append(pd.DataFrame({
            'panel': panel_letters[ri], 'season': season, 'horizon': H, 'model': labels,
            'category': ['component model'] * nm + ['median ensemble', 'reference (error = 0)'],
            'pco1': xs, 'pco2': ys, 'pco1_variance_explained_pct': pct[0], 'pco2_variance_explained_pct': pct[1],
            'within_axis_limits': (xs >= xl[0]) & (xs <= xl[1]) & (ys >= yl[0]) & (ys <= yl[1])}))
    ax_u.set_title(f'Season {season}', fontweight='bold', fontsize=11, loc='left')

# -- Shared top legend -----------------------------------------------------
legend_items = [
    Line2D([0], [0], color=C_TRUTH, lw=1.4, label='Truth (wILI %)'),
    Line2D([0], [0], color=C_AVG, lw=2.0, label='Median-ensemble error'),
    Line2D([0], [0], color=C_MODEL, lw=0.7, alpha=0.6,
           label='Component-model errors'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=C_DOT,
           markeredgecolor='black', markersize=6, label='Component models (PCoA)'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor=C_ENS,
           markeredgecolor='black', markersize=8, label='Median ensemble (PCoA)'),
    Line2D([0], [0], marker='*', color='w', markerfacecolor=C_PERFECT,
           markeredgecolor='black', markersize=11, label='Perfect (error=0)'),
]
fig.legend(handles=legend_items, loc='upper center', ncol=3,
           frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.998))

_sfx = ('_full' if UNZOOM else '') + ('_pairwise' if PAIRWISE else '')
out_png = os.path.join(BASE, 'report', f'si_fig1_ili_h{H}{_sfx}.png')
out_pdf = os.path.join(BASE, 'report', f'si_fig1_ili_h{H}{_sfx}.pdf')
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
print('Saved', out_png)

# Source data of the panels (written only when STS_SOURCE_DATA=1, see _source_data.py)
dump(out_png, 'a-g_left', sd_lines, 'A-G (left)',
     'Left panels, one season each. Truth (left axis): national weighted ILI in % of the target week. Errors (right '
     'axis): median forecast minus observed, divided by the season mean of the observed values, for each component '
     'model and for the median of the component models (median ensemble).')
dump(out_png, 'a-g_right', sd_points, 'A-G (right)',
     'Right panels, one season each: principal coordinates analysis (PCoA) of the weekly national forecast errors of '
     'the component models (median forecast minus observed, in percentage points of wILI), with the median ensemble '
     'and an error-free forecast as reference. '
     + ('The axes of the figure span all points.' if UNZOOM else
        'The axes of the figure are limited to the cluster of the models, so that some models lie outside.'))
