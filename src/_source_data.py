# -*- coding: utf-8 -*-
"""Source data of the figures: the values that the figure scripts draw, as CSV files.

Nothing is written unless the environment variable STS_SOURCE_DATA is 1, for example
    STS_SOURCE_DATA=1 bash reproduce_tables.sh figures
Each figure script then writes one table per panel, or per group of panels that share a table, to report/source_data/.
The files carry the number of the figure in the paper (fig3_a-d.csv, figS1_a-g_left.csv, ...) and are listed in
report/source_data/manifest.csv, one line per file; the line of a file is replaced when the file is written again."""
import csv
import os

import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report', 'source_data')
MANIFEST = ['file', 'figure', 'panels', 'rows', 'description', 'columns_explained']

# Output file of a figure script (without extension) -> number of the figure in the paper. A figure drawn with other
# settings is not in the paper; its tables keep the name of the output file.
PAPER_FIGURE = {
    'paper_fig1_combined_team9_cvd': 'fig1',
    'paper_fig4_5row_r1': 'fig3',
    'si_fig1_ili_h0': 'figS1',
    'paper_fig1_combined_h2_team9_cvd': 'figS2',
    'si_fig1_ili_h2': 'figS3',
    'paper_fig3_national_performance_r1': 'figS4',
    'si_fig_epiweek_profile': 'figS5',
    'si_fig_improvement_vs_size': 'figS6',
    'si_fig1_ili_h0_full': 'figS7',
    'si_fig1_ili_h2_full': 'figS8',
}

# Columns of the tables, in the order in which they are written, and what they hold.
COLUMNS = {
    'panel': 'letter of the panel in the figure',
    'season': 'influenza season (all = the seasons pooled)',
    'horizon': 'forecast horizon in weeks (target week = week of the forecast + horizon)',
    'location': 'FIPS code of the state or territory, two digits (11 = DC, 72 = PR)',
    'state': 'postal abbreviation of the state or territory',
    'hhs_region': 'HHS region, R1 to R10',
    'states': 'states that form the HHS region',
    'phase': 'epidemic phase of the target week (stable, increase, peak or decrease)',
    'series': 'line, bar or kind of marker that the row belongs to, named as in the legend of the figure',
    'model': 'forecast model, under its name in the forecast hub or archive (empty for a line that is not one model, in the PCoA tables also the reference points)',
    'category': 'class of the point, which sets its colour and marker',
    'season_week': 'position on the x axis: number of weeks from MMWR week 40 of the first year of the season to the week of the forecast',
    'model_week': 'week of the forecast, counted on through the turn of the year (40 = MMWR week 40, the first week of the next year follows the last week of the year)',
    'x_position': 'position on the x axis as drawn, explained in the description of the file',
    'reference_date': 'reference date of the forecast, the Saturday that ends its week',
    'reference_epiweek': 'MMWR week of the forecast',
    'target_epiweek': 'MMWR week of the target week',
    'x_variable': 'quantity on the x axis of the panel',
    'x': 'value of that quantity',
    'n_forecasts': 'number of forecasts (one per location and week) behind the value',
    'value': 'plotted value, in the unit given in the column unit',
    'unit': 'unit of the column value',
    'observed': 'observed value of the target week',
    'ensemble_median': 'median of the official ensemble forecast, before the correction',
    'corrected_median': 'median of the corrected forecast',
    'corrected_q0.025': 'quantile 0.025 of the corrected forecast (lower end of the 95% interval)',
    'corrected_q0.25': 'quantile 0.25 of the corrected forecast (lower end of the 50% interval)',
    'corrected_q0.75': 'quantile 0.75 of the corrected forecast (upper end of the 50% interval)',
    'corrected_q0.975': 'quantile 0.975 of the corrected forecast (upper end of the 95% interval)',
    'wis_improvement_pct': 'reduction of the weighted interval score by the correction, in % of the score of the uncorrected ensemble (positive = better)',
    'mae_improvement_pct': 'reduction of the mean absolute error of the median by the correction, in % of the error of the uncorrected ensemble (positive = better)',
    'mean_residual_per_100k': 'mean residual of the training ensemble, forecast minus observed, in hospital admissions per 100,000 population (negative = underprediction)',
    'spearman_rho': 'Spearman rank correlation between x and wis_improvement_pct over the points of the panel, as printed above it',
    'pco1': 'first principal coordinate',
    'pco2': 'second principal coordinate',
    'pco1_variance_explained_pct': 'share of the variance on the first principal coordinate in %, as in the axis label',
    'pco2_variance_explained_pct': 'share of the variance on the second principal coordinate in %, as in the axis label',
    'within_axis_limits': 'whether the point lies inside the axis limits of its panel (the zoomed panels leave some models outside)',
}


def dump(figure_file, part, data, panels, description):
    """Write one table of source data: `data` (a data frame, or a list of data frames to stack) holds what is drawn in
    the panels `panels` of the figure saved as `figure_file`; the table goes to report/source_data/<figure>_<part>.csv."""
    frames = list(data) if isinstance(data, (list, tuple)) else [data]
    if os.environ.get('STS_SOURCE_DATA', '') != '1' or not frames:
        return
    stem = os.path.splitext(os.path.basename(figure_file))[0]
    fig = PAPER_FIGURE.get(stem)
    name = f'{fig or stem}_{part}.csv'
    label = f'not in the paper ({stem})' if fig is None else ('Supplementary Fig. ' if fig[3] == 'S' else 'Fig. ') + fig[3:]
    df = pd.concat(frames, ignore_index=True)
    df = df[[c for c in COLUMNS if c in df.columns] + [c for c in df.columns if c not in COLUMNS]]
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, name), index=False, encoding='utf-8', lineterminator='\n')  # floats in full precision
    path = os.path.join(OUT_DIR, 'manifest.csv')
    lines = []
    if os.path.exists(path):
        with open(path, newline='', encoding='utf-8') as f:
            lines = [r for r in csv.DictReader(f) if r['file'] != name and os.path.exists(os.path.join(OUT_DIR, r['file']))]
    lines.append({'file': name, 'figure': label, 'panels': panels, 'rows': len(df), 'description': description,
                  'columns_explained': '; '.join(f"{c}: {COLUMNS.get(c, '')}" for c in df.columns)})
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST, lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(lines, key=lambda r: r['file']))
    print(f'Source data: {os.path.join(OUT_DIR, name)} ({len(df)} rows)')
