# -*- coding: utf-8 -*-
"""Quantiles of the constant-weight (CW) ensemble of the FluSight Network archive, the benchmark of the ILI analysis.

Reads the binned predictive distributions in <archive>/model-forecasts/cv-ensemble-models/constant-weights/ and converts
each one (season x week x location x 1-4 wk ahead) to the 23 FluSight quantile levels by linear interpolation of the
cumulative distribution inside a bin, exactly as in 34_old_improve_wis.py. Distributions whose total probability lies
outside [0.9, 1.1] are dropped; the others are renormalised. The observed value comes from old_flusight_prepared.parquet
(27_old_data_prep.py); rows without it are dropped.

Output: old_flusight/cdc_cw_quantiles.parquet (season, model_week, location, horizon, q0.01 .. q0.99, target_value).
usage: python 34b_build_cw_quantiles.py      (archive location: environment variable STS_ILI_ARCHIVE, see data/README.md)"""
import glob
import json
import os

import numpy as np
import pandas as pd
from epiweeks import Year

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, 'old_flusight')
ARCHIVE = os.environ.get("STS_ILI_ARCHIVE", os.path.join(BASE, "..", "data", "cdc-flusight-ensemble"))
CW_DIR = os.path.join(ARCHIVE, "model-forecasts", "cv-ensemble-models", "constant-weights")
QUANTILE_LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                            0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
q_cols = [f"q{q}" for q in QUANTILE_LEVELS]
KEYS = ['season', 'model_week', 'location', 'horizon']
TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}
with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)
SEASONS, LOCATIONS = config['seasons'], config['locations']


def bins_to_quantiles(bin_starts, bin_ends, bin_probs, quantile_levels):
    cdf_vals = np.concatenate([[0], np.cumsum(bin_probs)])
    boundaries = np.concatenate([bin_starts, [bin_ends[-1]]])
    quantiles = np.zeros(len(quantile_levels))
    for i, q in enumerate(quantile_levels):
        idx = np.searchsorted(cdf_vals, q, side='right') - 1
        idx = max(0, min(idx, len(bin_probs) - 1))
        cdf_low = cdf_vals[idx]
        cdf_high = cdf_vals[idx + 1]
        if cdf_high > cdf_low:
            frac = (q - cdf_low) / (cdf_high - cdf_low)
        else:
            frac = 0.5
        quantiles[i] = boundaries[idx] + frac * (boundaries[idx + 1] - boundaries[idx])
    return quantiles


def ew_to_season(ew, year):
    if ew >= 40:
        return f"{year}/{year+1}"
    if ew <= 20:
        return f"{year-1}/{year}"
    return None


csv_files = sorted(glob.glob(os.path.join(CW_DIR, "*.csv")))
if not csv_files:
    raise SystemExit(f"no constant-weight ensemble files under {CW_DIR}; set STS_ILI_ARCHIVE (see data/README.md)")
rows = []
for fpath in csv_files:
    parts = os.path.basename(fpath).split('-')
    ew, year = int(parts[0].replace('EW', '')), int(parts[1])
    season = ew_to_season(ew, year)
    if season is None or season not in SEASONS:
        continue
    # week number within the season as in the archive (Model.Week): the weeks after New Year continue from the last
    # MMWR week of the first calendar year, which has 53 weeks in 2014 and 52 in the other seasons
    model_week = ew if ew >= 40 else ew + Year(year - 1).totalweeks()
    df = pd.read_csv(fpath)
    df = df[df['type'] == 'Bin']
    for target_name, horizon in TARGET_MAP.items():
        for location in LOCATIONS:
            bins = df[(df['location'] == location) & (df['target'] == target_name)].copy()
            if len(bins) == 0:
                continue
            bins['bin_start_incl'] = pd.to_numeric(bins['bin_start_incl'], errors='coerce')
            bins['bin_end_notincl'] = pd.to_numeric(bins['bin_end_notincl'], errors='coerce')
            bins['value'] = pd.to_numeric(bins['value'], errors='coerce')
            bins = bins.dropna(subset=['bin_start_incl', 'bin_end_notincl', 'value']).sort_values('bin_start_incl')
            prob_sum = bins['value'].sum()
            if prob_sum < 0.9 or prob_sum > 1.1:
                continue
            bins['value'] = bins['value'] / prob_sum
            qs = bins_to_quantiles(bins['bin_start_incl'].values, bins['bin_end_notincl'].values, bins['value'].values, QUANTILE_LEVELS)
            row = {'season': season, 'model_week': model_week, 'location': location, 'horizon': horizon}
            row.update(dict(zip(q_cols, qs)))
            rows.append(row)
cw = pd.DataFrame(rows)
prep = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))[KEYS + ['target_value']].drop_duplicates(KEYS)
cw = cw.merge(prep, on=KEYS, how='inner').dropna(subset=['target_value']).sort_values(KEYS).reset_index(drop=True)
cw.to_parquet(os.path.join(OUT_DIR, 'cdc_cw_quantiles.parquet'), index=False)
print(f"cdc_cw_quantiles.parquet: {len(cw):,} rows from {len(csv_files)} files; seasons {cw['season'].min()} .. {cw['season'].max()}")
