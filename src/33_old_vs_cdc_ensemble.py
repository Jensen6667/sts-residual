# -*- coding: utf-8 -*-
"""
33_old_vs_cdc_ensemble.py
Compare our corrected forecasts against ALL 5 official CDC FluSight ensemble strategies.
Extract quantiles from each official ensemble's Bin distributions, compute WIS/MAE/coverage.
"""

import os, sys, json, glob, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
from epiweeks import Year

OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')
REPORT_DIR = os.path.join(os.path.dirname(__file__), 'report')
CDC_ENS_DIR = os.path.join(os.environ.get("STS_ILI_ARCHIVE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cdc-flusight-ensemble")), "model-forecasts", "cv-ensemble-models")

QUANTILE_LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
                            0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                            0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
q_cols = [f"q{q}" for q in QUANTILE_LEVELS]

TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}

with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)
SEASONS = config['seasons']
LOCATIONS = config['locations']


def parse_ew_filename(fname, strategy_name):
    """Parse EWxx-yyyy-strategy.csv -> (epiweek, year)"""
    base = os.path.basename(fname)
    parts = base.split('-')
    ew = int(parts[0].replace('EW', ''))
    year = int(parts[1])
    return ew, year

def ew_to_season(ew, year):
    if ew >= 40:
        return f"{year}/{year+1}"
    elif ew <= 20:
        return f"{year-1}/{year}"
    return None

def ew_to_model_week(ew, year):
    if ew >= 40:
        return ew
    else:
        # After new year: add the number of MMWR weeks of the first calendar year (53 in 2014, otherwise 52)
        return ew + Year(year - 1).totalweeks()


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


def compute_wis(quantiles, quantile_levels, observed):
    median_idx = np.argmin(np.abs(quantile_levels - 0.5))
    ae_median = abs(quantiles[median_idx] - observed)
    alphas, is_scores = [], []
    ql = quantile_levels
    for i in range(len(ql)):
        for j in range(i+1, len(ql)):
            alpha = round(2 * min(ql[i], 1 - ql[j]), 4)
            if abs(ql[i] - alpha/2) < 1e-6 and abs(ql[j] - (1 - alpha/2)) < 1e-6:
                lower, upper = quantiles[i], quantiles[j]
                width = upper - lower
                pen_l = (2/alpha) * max(0, lower - observed)
                pen_u = (2/alpha) * max(0, observed - upper)
                alphas.append(alpha)
                is_scores.append(width + pen_l + pen_u)
    if len(is_scores) == 0:
        return ae_median
    wis = 0.5 * ae_median
    for a, s in zip(alphas, is_scores):
        wis += (a / 2) * s
    return wis / (len(alphas) + 0.5)


def compute_coverage(quantiles, quantile_levels, observed, ci_level=0.95):
    alpha = 1 - ci_level
    ql = quantile_levels
    li = np.argmin(np.abs(ql - alpha/2))
    ui = np.argmin(np.abs(ql - (1 - alpha/2)))
    return 1 if quantiles[li] <= observed <= quantiles[ui] else 0


def locavg(data, col):
    return data.groupby('location')[col].mean().mean()


# ============================================================
# 1. Load target values
# ============================================================
print("[1/3] Loading target values...")
t0 = time.time()

prepared = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
target_lookup = prepared.drop_duplicates(
    subset=['season', 'model_week', 'location', 'horizon']
)[['season', 'model_week', 'location', 'horizon', 'target_value']].copy()

print(f"  Target lookup: {len(target_lookup):,} rows")

# ============================================================
# 2. Extract quantiles from each CDC ensemble strategy
# ============================================================
print("\n[2/3] Extracting quantiles from CDC ensemble strategies...")

STRATEGIES = [
    'equal-weights',
    'constant-weights',
    'target-based-weights',
    'target-type-based-weights',
    'target-and-region-based-weights',
]

strategy_results = {}

for strategy in STRATEGIES:
    print(f"\n  Processing: {strategy}")
    strat_dir = os.path.join(CDC_ENS_DIR, strategy)
    csv_files = sorted(glob.glob(os.path.join(strat_dir, "*.csv")))

    all_rows = []
    for fpath in csv_files:
        ew, year = parse_ew_filename(fpath, strategy)
        season = ew_to_season(ew, year)
        if season is None or season not in SEASONS:
            continue
        model_week = ew_to_model_week(ew, year)

        try:
            df = pd.read_csv(fpath)
        except Exception:
            continue

        for target_name, horizon in TARGET_MAP.items():
            for location in LOCATIONS:
                bins = df[(df['location'] == location) &
                         (df['target'] == target_name) &
                         (df['type'] == 'Bin')].copy()
                if len(bins) == 0:
                    continue

                bins['bin_start_incl'] = pd.to_numeric(bins['bin_start_incl'], errors='coerce')
                bins['bin_end_notincl'] = pd.to_numeric(bins['bin_end_notincl'], errors='coerce')
                bins['value'] = pd.to_numeric(bins['value'], errors='coerce')
                bins = bins.dropna(subset=['bin_start_incl', 'bin_end_notincl', 'value'])
                bins = bins.sort_values('bin_start_incl')

                prob_sum = bins['value'].sum()
                if prob_sum < 0.9 or prob_sum > 1.1:
                    continue
                bins['value'] = bins['value'] / prob_sum

                qs = bins_to_quantiles(
                    bins['bin_start_incl'].values,
                    bins['bin_end_notincl'].values,
                    bins['value'].values,
                    QUANTILE_LEVELS
                )

                row = {
                    'season': season, 'model_week': model_week,
                    'location': location, 'horizon': horizon,
                }
                for qi, qname in enumerate(q_cols):
                    row[qname] = qs[qi]
                # Also get Point prediction
                pt = df[(df['location'] == location) &
                       (df['target'] == target_name) &
                       (df['type'] == 'Point')]
                if len(pt) > 0:
                    row['point'] = pd.to_numeric(pt['value'].iloc[0], errors='coerce')
                all_rows.append(row)

    strat_df = pd.DataFrame(all_rows)
    # Merge with target values
    strat_df = strat_df.merge(target_lookup, on=['season', 'model_week', 'location', 'horizon'], how='inner')
    strat_df = strat_df.dropna(subset=['target_value'])

    # Compute WIS, MAE, coverage
    wis_list = []
    for _, row in strat_df.iterrows():
        qs = np.array([row[c] for c in q_cols])
        obs = row['target_value']
        wis = compute_wis(qs, QUANTILE_LEVELS, obs)
        mae = abs(qs[np.argmin(np.abs(QUANTILE_LEVELS - 0.5))] - obs)  # median-based MAE
        if 'point' in row and not np.isnan(row.get('point', np.nan)):
            mae_point = abs(row['point'] - obs)
        else:
            mae_point = mae
        wis_list.append({
            'season': row['season'], 'model_week': row['model_week'],
            'location': row['location'], 'horizon': row['horizon'],
            'target_value': obs, 'wis': wis,
            'mae_median': mae, 'mae_point': mae_point,
            'cov50': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.50),
            'cov80': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.80),
            'cov95': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.95),
        })

    result_df = pd.DataFrame(wis_list)
    strategy_results[strategy] = result_df
    print(f"    {len(result_df):,} rows")

# ============================================================
# 3. Load our corrected results and compare
# ============================================================
print("\n[3/3] Comparing with our corrected forecasts...")

# Our blend WIS results
our_wis = pd.read_csv(os.path.join(OUT_DIR, 'wis_v2_blendh_l_g.csv'))

# Also load our baseline (mean-of-models ensemble)
our_baseline = pd.read_csv(os.path.join(OUT_DIR, 'wis_v2_baseline.csv'))

# ============================================================
# Print results
# ============================================================
print(f"\n{'='*80}")
print("COMPARISON: Our Corrected vs CDC Official Ensemble Strategies")
print(f"{'='*80}")

# --- WIS ---
print(f"\n  === WIS (loc-avg wILI%) ===")
print(f"  {'Method':<35s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 75)

# Our baseline
for h in [0,1,2,3]:
    pass
vals = []
for h in [0,1,2,3]:
    hd = our_baseline[our_baseline['horizon']==h]
    vals.append(f"{locavg(hd,'wis'):.4f}")
print(f"  {'Our ensemble (mean-of-models)':<35s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# CDC strategies
for strategy, rdf in strategy_results.items():
    vals = []
    for h in [0,1,2,3]:
        hd = rdf[rdf['horizon']==h]
        if len(hd)==0: vals.append("N/A"); continue
        vals.append(f"{locavg(hd,'wis'):.4f}")
    short = strategy.replace('-weights','').replace('-',' ')
    print(f"  CDC {short:<30s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Our corrected
vals = []
for h in [0,1,2,3]:
    hd = our_wis[our_wis['horizon']==h]
    vals.append(f"{locavg(hd,'wis_corr'):.4f}")
print(f"  {'** Our Blend(H+L+G) corrected **':<35s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# --- WIS improvement vs each CDC strategy ---
print(f"\n  === WIS Improvement: Our Blend(H+L+G) vs CDC strategies ===")
print(f"  {'vs':<35s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 75)

for strategy, rdf in strategy_results.items():
    vals = []
    for h in [0,1,2,3]:
        cdc_hd = rdf[rdf['horizon']==h]
        our_hd = our_wis[our_wis['horizon']==h]
        if len(cdc_hd)==0: vals.append("N/A"); continue
        cdc_wis = locavg(cdc_hd, 'wis')
        our_corr = locavg(our_hd, 'wis_corr')
        imp = (cdc_wis - our_corr) / cdc_wis * 100
        vals.append(f"{imp:+.1f}%")
    short = strategy.replace('-weights','').replace('-',' ')
    print(f"  vs CDC {short:<26s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# --- MAE (point) ---
print(f"\n  === MAE using Point predictions (loc-avg wILI%) ===")
print(f"  {'Method':<35s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 75)

for strategy, rdf in strategy_results.items():
    vals = []
    for h in [0,1,2,3]:
        hd = rdf[rdf['horizon']==h]
        if len(hd)==0: vals.append("N/A"); continue
        vals.append(f"{locavg(hd,'mae_point'):.4f}")
    short = strategy.replace('-weights','').replace('-',' ')
    print(f"  CDC {short:<30s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Our baseline MAE
vals = []
for h in [0,1,2,3]:
    hd = our_baseline[our_baseline['horizon']==h]
    mae = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
    vals.append(f"{mae:.4f}")
print(f"  {'Our ensemble (median-of-points)':<35s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# Our corrected MAE
blend = pd.read_csv(os.path.join(OUT_DIR, 'blend_3way.csv'))
vals = []
for h in [0,1,2,3]:
    hd = blend[blend['horizon']==h]
    mae = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()
    vals.append(f"{mae:.4f}")
print(f"  {'** Our Blend(H+L+G) corrected **':<35s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# --- MAE improvement vs each CDC ---
print(f"\n  === MAE Improvement: Our Blend(H+L+G) vs CDC strategies ===")
print(f"  {'vs':<35s} {'h0':>10s} {'h1':>10s} {'h2':>10s} {'h3':>10s}")
print("  " + "-" * 75)

for strategy, rdf in strategy_results.items():
    vals = []
    for h in [0,1,2,3]:
        cdc_hd = rdf[rdf['horizon']==h]
        our_hd = blend[blend['horizon']==h]
        if len(cdc_hd)==0: vals.append("N/A"); continue
        cdc_mae = locavg(cdc_hd, 'mae_point')
        our_mae = our_hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()
        imp = (cdc_mae - our_mae) / cdc_mae * 100
        vals.append(f"{imp:+.1f}%")
    short = strategy.replace('-weights','').replace('-',' ')
    print(f"  vs CDC {short:<26s} {vals[0]:>10s} {vals[1]:>10s} {vals[2]:>10s} {vals[3]:>10s}")

# --- Coverage ---
print(f"\n  === Coverage (50/80/95%, loc-avg) ===")
print(f"  {'Method':<35s} {'h0':>16s} {'h1':>16s} {'h2':>16s} {'h3':>16s}")
print("  " + "-" * 99)

for strategy, rdf in strategy_results.items():
    vals = []
    for h in [0,1,2,3]:
        hd = rdf[rdf['horizon']==h]
        if len(hd)==0: vals.append("N/A"); continue
        c50 = locavg(hd,'cov50')*100
        c80 = locavg(hd,'cov80')*100
        c95 = locavg(hd,'cov95')*100
        vals.append(f"{c50:.0f}/{c80:.0f}/{c95:.0f}")
    short = strategy.replace('-weights','').replace('-',' ')
    print(f"  CDC {short:<30s} {vals[0]:>16s} {vals[1]:>16s} {vals[2]:>16s} {vals[3]:>16s}")

# Our corrected coverage
vals = []
for h in [0,1,2,3]:
    hd = our_wis[our_wis['horizon']==h]
    c50 = locavg(hd,'cov50')*100
    c80 = locavg(hd,'cov80')*100
    c95 = locavg(hd,'cov95')*100
    vals.append(f"{c50:.0f}/{c80:.0f}/{c95:.0f}")
print(f"  {'** Our Blend(H+L+G) corrected **':<35s} {vals[0]:>16s} {vals[1]:>16s} {vals[2]:>16s} {vals[3]:>16s}")

# Save
print(f"\n  Saving results...")
for strategy, rdf in strategy_results.items():
    fname = f"cdc_ens_{strategy.replace('-','_')}.csv"
    rdf.to_csv(os.path.join(OUT_DIR, fname), index=False)

print(f"\n[DONE] {time.time()-t0:.1f}s")
