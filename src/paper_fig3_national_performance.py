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
from epiweeks import Year

from _ili_blend import load_ili_blend
from _source_data import dump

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
# Revision (2026-11-17): FIG3_BLEND = blend file (default: canonical file of the submitted version); FIG3_REV=1 shows the
# corrected FluSight-ensemble itself (its quantiles shifted by the correction), as evaluated in Table 1; suffix _r1.
REV = os.environ.get('FIG3_REV', '0') == '1'
hosp = pd.read_csv(os.environ.get('FIG3_BLEND', os.path.join(BASE, 'correction', 'blend_3way_results_honest.csv')), dtype={'location': str})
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
if REV:
    _fq = pmq[pmq['model'] == 'FluSight-ensemble'][['reference_date', 'horizon', 'location'] + QB].copy()
    _fq['reference_date'] = pd.to_datetime(_fq['reference_date'])
    _fq['location'] = _fq['location'].astype(str).str.zfill(2)
    _fq = _fq.drop_duplicates(['reference_date', 'horizon', 'location']).rename(columns={q: q + '_fe' for q in QB})
    hosp = hosp.merge(_fq, on=['reference_date', 'horizon', 'location'], how='left')
    for q in QB:
        hosp[q + '_c'] = (hosp[q + '_fe'] + hosp['blend_correction']).clip(lower=0)
    hosp['corrected'] = (hosp['official_baseline'] + hosp['blend_correction']).clip(lower=0)

# ILI: S=1 EW-trained 3-way blend correction.  Baseline shown is the CDC
# constant-weight ensemble (CW); corrected = CW median + correction.
ili = load_ili_blend(os.path.join(BASE, 'old_flusight', 'blend_3way_honest.csv'))   # with the overcorrection safeguard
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
def flu_season_week_order(ew, n_first=52):
    # n_first: number of MMWR weeks of the first calendar year of the season (53 for 2014 and 2025, otherwise 52),
    # so that week 53 and week 1 of the next year get positions of their own
    return ew - 40 if ew >= 40 else ew + n_first - 40


def weeks_in_first_year(season):
    return Year(int(str(season)[:4])).totalweeks()

# 5 ticks (every ~7 weeks) - 8 was too dense for the narrow 4-column layout.
# Numeric epiweek labels (no "EW" prefix) so 5 ticks fit the narrow
# columns. xlabel below says "Epiweek" so the meaning is clear.
EW_TICKS = [0, 8, 13, 23, 33]
EW_LABELS = ['40', '48', '1', '11', '21']

# -- Figure ----------------------------------------------------------------
_nh = len(hosp_seasons); _ni = len(ili_seasons)
# Main text: A (hospitalization) on the left, B (ILI) on the right -> a short
# 2-row x 8-column band that fills the page width with tall, narrow panels.
# SI versions (a single dataset with many seasons) keep the tall vertical stack.
_side = bool(_nh and _ni)
if _side:
    fig = plt.figure(figsize=(7.2, 4.0))
    _top, _bot = 0.87, 0.125
    EW_TICKS, EW_LABELS = [13, 23], ['1', '11']  # 2 interior ticks (EW1, EW11): narrow panels
    gs_hosp = GridSpec(_nh, 4, figure=fig, hspace=0.34, wspace=0.14,
                       left=0.078, right=0.492, top=_top, bottom=_bot)
    gs_ili = GridSpec(_ni, 4, figure=fig, hspace=0.34, wspace=0.14,
                      left=0.578, right=0.997, top=_top, bottom=_bot)
    lab = dict(A_letter=(0.012, _top + 0.008), A_unit=(0.017, (_top + _bot) / 2),
               B_letter=(0.508, _top + 0.008), B_unit=(0.520, (_top + _bot) / 2),
               legend=(0.078, 0.935, 0.919, 0.045))
else:
    fig_h = 1.3 + 0.95 * (_nh + _ni)
    fig = plt.figure(figsize=(7.2, fig_h))
    top_margin = 0.91 if (_nh + _ni) <= 4 else 0.93
    bot_margin = 0.06
    total_h = top_margin - bot_margin
    hosp_top = top_margin
    hosp_bot = top_margin - total_h * _nh / max(_nh + _ni, 1)
    ili_top, ili_bot = hosp_bot, bot_margin
    if _nh:
        gs_hosp = GridSpec(_nh, 4, figure=fig, hspace=0.30, wspace=0.07,
                           left=0.113, right=0.995, top=hosp_top, bottom=hosp_bot)
    if _ni:
        gs_ili = GridSpec(_ni, 4, figure=fig, hspace=0.30, wspace=0.07,
                          left=0.113, right=0.995, top=ili_top, bottom=ili_bot)
    lab = dict(A_letter=(0.015, hosp_top + 0.005), A_unit=(0.030, (hosp_top + hosp_bot) / 2),
               B_letter=(0.015, ili_top + 0.005), B_unit=(0.030, (ili_top + ili_bot) / 2),
               legend=(0.113, 0.958, 0.882, 0.04))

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
    ax.tick_params(labelsize=8.5)
    ax.grid(True, axis='y', alpha=0.22, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


sd_hosp, sd_ili = [], []  # source data of the two blocks of panels, written at the end of the script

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
        n_first = weeks_in_first_year(season)
        sw = sub['epiweek'].apply(lambda ew: flu_season_week_order(ew, n_first)).values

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
        # Source data of the panel: the three lines and the limits of the two ribbons, as drawn
        sd_hosp.append(pd.DataFrame({
            'season': season, 'horizon': h, 'x_position': x, 'reference_date': sub['reference_date'].dt.strftime('%Y-%m-%d'),
            'target_epiweek': sub['epiweek'], 'observed': sub['target_value'],
            'ensemble_median': sub['official_baseline'].interpolate(method='linear', limit=4, limit_direction='both'),
            'corrected_median': sub['corrected'], **{'corrected_' + q: sub[q + '_c'] for q in QB}}))

        # Tick labels at consistent epiweek milestones across all panels;
        # only render those that fall inside this panel's data range.
        tick_pos, tick_labels = [], []
        for tsw, tl in zip(EW_TICKS, EW_LABELS):
            idxs = np.where(sw == (tsw + n_first - 52 if tsw >= 13 else tsw))[0]
            if len(idxs):
                tick_pos.append(idxs[0])
                tick_labels.append(tl)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, row_ymax)

        if ri == 0:
            ax.set_title(f'h = {h}', fontsize=11, fontweight='bold')
        if ci == 0:
            ax.set_ylabel(fmt_season(season), fontsize=9, fontweight='bold')
        if ri == len(hosp_seasons) - 1:
            ax.set_xlabel('Epiweek', fontsize=9)

        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f'{v/1000:.0f}k' if v >= 1000 else f'{v:.0f}'))
        if ci != 0:
            ax.tick_params(labelleft=False)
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
        n_first = weeks_in_first_year(season)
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
        # Source data of the panel: the three lines and the limits of the two ribbons, as drawn
        sd_ili.append(pd.DataFrame({
            'season': season, 'horizon': h, 'x_position': x, 'model_week': sub['model_week'], 'observed': sub['target_value'],
            'ensemble_median': sub['official_baseline'], 'corrected_median': sub['corrected_cw'],
            **{'corrected_' + q: sub[q + '_c'] for q in QB}}))

        tick_pos, tick_labels = [], []
        for tsw, tl in zip(EW_TICKS, EW_LABELS):
            idxs = np.where(sw == (tsw + n_first - 52 if tsw >= 13 else tsw))[0]
            if len(idxs):
                tick_pos.append(idxs[0])
                tick_labels.append(tl)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0, row_ymax)

        if ri == 0:
            ax.set_title(f'h = {h}', fontsize=11, fontweight='bold')
        if ci == 0:
            ax.set_ylabel(fmt_season(season), fontsize=9, fontweight='bold')
        if ri == len(ili_seasons) - 1:
            ax.set_xlabel('Epiweek', fontsize=9)
        if ci != 0:
            ax.tick_params(labelleft=False)
        style_ax(ax)

# -- Block labels + dataset units ------------------------------------------
if _nh:
    fig.text(*lab['A_letter'], 'A', fontsize=12, fontweight='bold', va='bottom')
    fig.text(*lab['A_unit'], 'Hospitalizations', rotation=90,
             va='center', ha='center', fontsize=9)
if _ni:
    fig.text(*lab['B_letter'], 'B' if _nh else 'A', fontsize=12,
             fontweight='bold', va='bottom')
    fig.text(*lab['B_unit'], 'wILI (%)', rotation=90,
             va='center', ha='center', fontsize=9)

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
fig.legend(handles=legend_elements, ncol=5, mode='expand',
           frameon=False, fontsize=8, loc='lower left',
           bbox_to_anchor=lab['legend'],
           columnspacing=0.9, handletextpad=0.4, handlelength=1.4)

# -- Save ------------------------------------------------------------------
out_dir = os.path.join(BASE, 'report')
os.makedirs(out_dir, exist_ok=True)
_suffix = ('' if _MODE == 'main' else f'_{_MODE}') + ('_r1' if REV else '')
out_png = os.path.join(out_dir, f'paper_fig3_national_performance{_suffix}.png')
out_pdf = os.path.join(out_dir, f'paper_fig3_national_performance{_suffix}.pdf')
fig.savefig(out_png, dpi=300, bbox_inches='tight')
fig.savefig(out_pdf, bbox_inches='tight')
plt.close(fig)
print(f'Saved: {out_png}')
print(f'Saved: {out_pdf}')

# -- Source data of the panels (written only when STS_SOURCE_DATA=1, see _source_data.py) --
_what = ('one panel per season (rows) and horizon (columns): observed value, median of the official ensemble ({}) and '
         'of the corrected forecast, and the limits of the 50% and 95% prediction intervals of the corrected forecast. '
         'x_position counts the forecast weeks of a panel from 0 at the left. Values of the 95% interval above the '
         'upper end of the y axis are cut off in the figure.')
dump(out_png, 'a', sd_hosp, 'A', 'National weekly hospital admissions, ' + _what.format('FluSight-ensemble'))
_letter = 'B' if _nh else 'A'
dump(out_png, _letter.lower(), sd_ili, _letter, 'National weighted ILI in %, ' + _what.format('constant-weight CW ensemble'))
