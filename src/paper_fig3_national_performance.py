"""
Paper Figure 3 (compact): National-level forecast performance.

4 rows x 4 horizons:
  Rows 1-2: Hospitalization (2023-24, 2024-25)
  Rows 3-4: ILI            (2015/2016, 2016/2017)
Columns: h=0, h=1, h=2, h=3.
Each panel: ground truth (black) vs ensemble (blue dashed) vs corrected (red).
No peak shading.
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

BASE = os.path.dirname(os.path.abspath(__file__))

try:
    fm.findfont('Arial', fallback_to_default=False)
    FONT = 'Arial'
except Exception:
    FONT = 'DejaVu Sans'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [FONT],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 11,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'lines.linewidth': 1.0,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# -- Load data -------------------------------------------------------------
# Hospi: pop-S 3-way blend correction, applied to mean-of-12.
# Baseline shown is the CDC FluSight-ensemble (its own published median).
hosp = pd.read_csv(os.path.join(BASE, 'correction', 'blend_3way_results_honest.csv'))
hosp = hosp[hosp['location'] == 'US'].copy()
hosp['reference_date'] = pd.to_datetime(hosp['reference_date'])
# Merge in FluSight-ensemble's own median (q0.5) as the CDC-official baseline.
pmq = pd.read_parquet(os.path.join(BASE, 'data', 'per_model_quantiles.parquet'))
fse = pmq[pmq['model'] == 'FluSight-ensemble'][
    ['reference_date', 'horizon', 'location', 'q0.5']].copy()
fse['reference_date'] = pd.to_datetime(fse['reference_date'])
fse['location'] = fse['location'].astype(str).str.zfill(2)
fse = fse.rename(columns={'q0.5': 'official_baseline'})
hosp['location'] = hosp['location'].astype(str).str.zfill(2)
hosp = hosp.merge(fse, on=['reference_date', 'horizon', 'location'], how='left')
hosp = hosp.sort_values(['season', 'horizon', 'reference_date'])

# Corrected predictive band (shift-only, exactly as in the paper): shift
# every quantile of the mean ensemble's predictive distribution by the
# learned correction c, then clip at 0.  Bands give the 50% / 95% PIs.
QB = ['q0.025', 'q0.25', 'q0.75', 'q0.975']
aqf = pd.read_parquet(os.path.join(BASE, 'data', 'all_quantile_forecasts.parquet'))
aqf['reference_date'] = pd.to_datetime(aqf['reference_date'])
aqf['location'] = aqf['location'].astype(str).str.zfill(2)
hosp = hosp.merge(aqf[['reference_date', 'horizon', 'location'] + QB],
                  on=['reference_date', 'horizon', 'location'], how='left')
for q in QB:
    hosp[q + '_c'] = (hosp[q] + hosp['blend_correction']).clip(lower=0)

# ILI: S=1 EW-trained 3-way blend correction.  Baseline shown is the CDC
# constant-weight ensemble (CW); corrected = CW median + correction.
ili = pd.read_csv(os.path.join(BASE, 'old_flusight', 'blend_3way_honest.csv'))
ili = ili[ili['location'] == 'US National'].copy()
cw_q = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))
if 'blend_correction' in cw_q.columns:
    cw_q = cw_q.drop(columns=['blend_correction'])
cw_q = cw_q[cw_q['location'] == 'US National'][
    ['season', 'model_week', 'location', 'horizon', 'q0.5']].copy()
cw_q = cw_q.rename(columns={'q0.5': 'official_baseline'})
ili = ili.merge(cw_q, on=['season', 'model_week', 'location', 'horizon'], how='left')
# Recompute "corrected" so it sits on top of CW, not EW:
ili['corrected_cw'] = (ili['official_baseline'] + ili['blend_correction']).clip(lower=0)
ili = ili.sort_values(['season', 'horizon', 'model_week'])

# ILI corrected band: shift the CW ensemble's quantiles by the same
# learned correction (shift-only), clip at 0.
cw_qb = pd.read_parquet(os.path.join(BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))
cw_qb = cw_qb[cw_qb['location'] == 'US National'][
    ['season', 'model_week', 'location', 'horizon'] + QB] \
    .drop_duplicates(['season', 'model_week', 'location', 'horizon'])
ili = ili.merge(cw_qb, on=['season', 'model_week', 'location', 'horizon'], how='left')
for q in QB:
    ili[q + '_c'] = (ili[q] + ili['blend_correction']).clip(lower=0)
# Display trim only: the last two model weeks (~MMWR wk 19-20) are post-season
# low-activity weeks where the CW ensemble's upper tail balloons; drop them so
# the band is not distorted by that artifact (does not affect any evaluation).
ili = ili[ili['model_week'] <= 70].copy()

# Hand-picked seasons for compact 4x4 layout
_MODE = os.environ.get('FIG3_MODE', 'main')  # 'main', 'si_hospi', 'si_ili'
if _MODE == 'si_hospi':
    hosp_seasons = ['2023-24', '2024-25', '2025-26']
    ili_seasons = []
elif _MODE == 'si_ili':
    hosp_seasons = []
    ili_seasons = ['2010/2011', '2011/2012', '2012/2013', '2013/2014',
                   '2014/2015', '2015/2016', '2016/2017']
else:
    hosp_seasons = ['2023-24', '2024-25']
    ili_seasons = ['2015/2016', '2016/2017']
horizons = [0, 1, 2, 3]

# Unified season-week x-axis (matches Fig 1 encoding):
#   EW40 -> 0, EW52 -> 12, EW1 -> 13, EW20 -> 32
# Ticks every ~5 weeks; labels keep epiweek numbers so the wrap at
# EW52 -> EW1 is explicit.
def flu_season_week_order(ew):
    return ew - 40 if ew >= 40 else ew + 12

# 5 ticks (every ~7 weeks) - 8 was too dense for the narrow 4-column layout.
# Numeric epiweek labels (no "EW" prefix) so 5 ticks fit the narrow
# columns. xlabel below says "Epiweek" so the meaning is clear.
EW_TICKS = [0, 8, 13, 23, 33]
EW_LABELS = ['40', '48', '1', '11', '21']

# -- Figure ----------------------------------------------------------------
_nh = len(hosp_seasons); _ni = len(ili_seasons)
# 1.5 inch per season row keeps the panels readable in SI versions
fig_h = 1.8 + 1.5 * (_nh + _ni) + (0.6 if (_nh and _ni) else 0)
fig = plt.figure(figsize=(7.2, fig_h))
gap = 0.06 if (_nh and _ni) else 0.0
top_margin = 0.91 if (_nh + _ni) <= 4 else 0.93
bot_margin = 0.06
total_h = top_margin - bot_margin - gap
hosp_h = total_h * _nh / max(_nh + _ni, 1)
ili_h = total_h - hosp_h

hosp_top = top_margin
hosp_bot = top_margin - hosp_h
ili_top = hosp_bot - gap
ili_bot = bot_margin

if _nh:
    gs_hosp = GridSpec(_nh, 4, figure=fig, hspace=0.40, wspace=0.13,
                       left=0.130, right=0.985, top=hosp_top, bottom=hosp_bot)
if _ni:
    gs_ili = GridSpec(_ni, 4, figure=fig, hspace=0.40, wspace=0.13,
                      left=0.130, right=0.985, top=ili_top, bottom=ili_bot)

color_truth = 'black'
color_ensemble = '#51999F'   # CDC official ensemble (palette teal, was blue)
color_corrected = '#ED8D5A'  # STS-Residual corrected (palette coral, was red)


def fmt_season(s):
    """Unify season labels to YYYY-YY (ILI '2015/2016' -> '2015-16';
    hospi '2023-24' is already in this form)."""
    s = str(s)
    if '/' in s:
        a, b = s.split('/')
        return f"{a}-{b[2:]}"
    return s


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=10)
    ax.grid(True, axis='y', alpha=0.22, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


# -- Hospitalization rows --------------------------------------------------
for ri, season in enumerate(hosp_seasons):
    sig, upper = [], []
    for h in horizons:
        sub = hosp[(hosp['season'] == season) & (hosp['horizon'] == h)]
        sig.append(np.concatenate([sub['target_value'].values,
                                   sub['official_baseline'].fillna(0).values,
                                   sub['corrected'].fillna(0).values]))
        upper.append(sub['q0.975_c'].dropna().values)
    sig = np.concatenate(sig) if sig else np.array([0.0])
    upper = np.concatenate(upper) if upper else np.array([0.0])
    # Cap the 95%-band tail at its 92nd percentile so a rare wide tail does
    # not dominate the y-scale (the extreme tail simply clips at the top).
    cap = np.nanpercentile(upper, 92) if upper.size else 0.0
    row_ymax = max(np.nanmax(sig), cap) * 1.10

    for ci, h in enumerate(horizons):
        ax = fig.add_subplot(gs_hosp[ri, ci])
        sub = hosp[(hosp['season'] == season) & (hosp['horizon'] == h)] \
            .sort_values('reference_date').reset_index(drop=True)
        # Plot using sequential index so each panel fills its full width;
        # season-week ordering of the data is monotonic via prior sort.
        n = len(sub)
        x = np.arange(n)
        sw = sub['epiweek'].apply(flu_season_week_order).values

        # Corrected 95% / 50% prediction-interval ribbons (shift-only).
        ax.fill_between(x, sub['q0.025_c'], sub['q0.975_c'],
                        color=color_corrected, alpha=0.16, lw=0, zorder=1)
        ax.fill_between(x, sub['q0.25_c'], sub['q0.75_c'],
                        color=color_corrected, alpha=0.30, lw=0, zorder=1)
        # Bridge isolated weeks where FluSight-ensemble did not submit so
        # the dashed line remains continuous through the season.
        ax.plot(x, sub['official_baseline'].interpolate(method='linear',
                limit=4, limit_direction='both').values,
                color=color_ensemble, lw=0.9, ls='--', zorder=3)
        ax.plot(x, sub['corrected'].values,
                color=color_corrected, lw=1.1, zorder=4)
        ax.plot(x, sub['target_value'].values,
                color=color_truth, lw=1.2, zorder=5)

        # Tick labels at consistent epiweek milestones across all panels;
        # only render those that fall inside this panel's data range.
        tick_pos, tick_labels = [], []
        for tsw, tl in zip(EW_TICKS, EW_LABELS):
            idxs = np.where(sw == tsw)[0]
            if len(idxs):
                tick_pos.append(idxs[0])
                tick_labels.append(tl)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, row_ymax)

        if ri == 0:
            ax.set_title(f'h = {h}', fontsize=13, fontweight='bold')
        if ci == 0:
            ax.set_ylabel(fmt_season(season), fontsize=12, fontweight='bold')
        if ri == len(hosp_seasons) - 1:
            ax.set_xlabel('Epiweek', fontsize=11)

        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f'{v/1000:.0f}k' if v >= 1000 else f'{v:.0f}'))

        style_ax(ax)

# -- ILI rows --------------------------------------------------------------
for ri, season in enumerate(ili_seasons):
    sig, upper = [], []
    for h in horizons:
        sub = ili[(ili['season'] == season) & (ili['horizon'] == h)]
        sig.append(np.concatenate([sub['target_value'].values,
                                   sub['official_baseline'].fillna(0).values,
                                   sub['corrected_cw'].fillna(0).values]))
        upper.append(sub['q0.975_c'].dropna().values)
    sig = np.concatenate(sig) if sig else np.array([0.0])
    upper = np.concatenate(upper) if upper else np.array([0.0])
    cap = np.nanpercentile(upper, 92) if upper.size else 0.0
    row_ymax = max(np.nanmax(sig), cap) * 1.10

    for ci, h in enumerate(horizons):
        ax = fig.add_subplot(gs_ili[ri, ci])
        sub = ili[(ili['season'] == season) & (ili['horizon'] == h)] \
            .sort_values('model_week').reset_index(drop=True)
        n = len(sub)
        x = np.arange(n)
        # ILI: model_week 40 -> season_week 0, model_week 72 -> 32.
        sw = (sub['model_week'].values - 40)

        # Corrected 95% / 50% prediction-interval ribbons (shift-only).
        ax.fill_between(x, sub['q0.025_c'], sub['q0.975_c'],
                        color=color_corrected, alpha=0.16, lw=0, zorder=1)
        ax.fill_between(x, sub['q0.25_c'], sub['q0.75_c'],
                        color=color_corrected, alpha=0.30, lw=0, zorder=1)
        ax.plot(x, sub['official_baseline'].values,
                color=color_ensemble, lw=0.9, ls='--', zorder=3)
        ax.plot(x, sub['corrected_cw'].values,
                color=color_corrected, lw=1.1, zorder=4)
        ax.plot(x, sub['target_value'].values,
                color=color_truth, lw=1.2, zorder=5)

        tick_pos, tick_labels = [], []
        for tsw, tl in zip(EW_TICKS, EW_LABELS):
            idxs = np.where(sw == tsw)[0]
            if len(idxs):
                tick_pos.append(idxs[0])
                tick_labels.append(tl)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, row_ymax)

        if ci == 0:
            ax.set_ylabel(fmt_season(season), fontsize=12, fontweight='bold')
        if ri == len(ili_seasons) - 1:
            ax.set_xlabel('Epiweek', fontsize=11)

        style_ax(ax)

# -- Block labels (A/B separator line removed per request) -----------------
if _nh:
    fig.text(0.015, hosp_top + 0.005, 'A',
             fontsize=15, fontweight='bold', va='bottom')
    fig.text(0.048, (hosp_top + hosp_bot) / 2, 'Hospitalizations',
             rotation=90, va='center', ha='center', fontsize=10)
if _ni:
    fig.text(0.015, ili_top + 0.005, 'B' if _nh else 'A',
             fontsize=15, fontweight='bold', va='bottom')
    fig.text(0.048, (ili_top + ili_bot) / 2, 'wILI (%)',
             rotation=90, va='center', ha='center', fontsize=10)

# -- Legend ----------------------------------------------------------------
legend_elements = [
    Line2D([0], [0], color=color_truth, lw=1.2, label='Ground truth'),
    Line2D([0], [0], color=color_ensemble, lw=0.9, ls='--',
           label='CDC official ensemble'),
    Line2D([0], [0], color=color_corrected, lw=1.1,
           label='STS-Residual corrected'),
    Patch(facecolor=color_corrected, alpha=0.30, label='Corrected 50% PI'),
    Patch(facecolor=color_corrected, alpha=0.16, label='Corrected 95% PI'),
]
fig.legend(handles=legend_elements, loc='upper center', ncol=5,
           frameon=False, fontsize=10, bbox_to_anchor=(0.55, 0.998),
           columnspacing=1.4, handletextpad=0.5)

# -- Save ------------------------------------------------------------------
out_dir = os.path.join(BASE, 'report')
os.makedirs(out_dir, exist_ok=True)
_suffix = '' if _MODE == 'main' else f'_{_MODE}'
out_png = os.path.join(out_dir, f'paper_fig3_national_performance{_suffix}.png')
out_pdf = os.path.join(out_dir, f'paper_fig3_national_performance{_suffix}.pdf')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
fig.savefig(out_pdf, bbox_inches='tight')
plt.close(fig)
print(f'Saved: {out_png}')
print(f'Saved: {out_pdf}')
