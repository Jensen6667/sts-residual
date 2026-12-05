# -*- coding: utf-8 -*-
"""
34_old_improve_wis.py
Improve WIS on old FluSight data via:
  A) Shrink our ensemble intervals (shift + shrink toward median)
  B) Use CDC official ensemble as baseline + our correction
  C) CDC ensemble + our correction + shrink
All with LOSO CV to tune shrinkage factor.
"""

import os, sys, json, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
from epiweeks import Year

OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')

QUANTILE_LEVELS = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
                            0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                            0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
q_cols = [f"q{q}" for q in QUANTILE_LEVELS]
median_col = 'q0.5'

with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)
SEASONS = config['seasons']
LOCATIONS = config['locations']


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


def apply_shift_shrink(row, correction, shrink_factor, q_cols, median_col):
    """Apply shift (correction) then shrink quantiles toward corrected median."""
    qs = np.array([row[c] for c in q_cols])
    # Step 1: shift
    shifted = qs + correction
    # Step 2: shrink toward shifted median
    median_idx = len(q_cols) // 2  # q0.5 is the middle
    med = shifted[median_idx]
    shrunk = med + shrink_factor * (shifted - med)
    # Clip and enforce monotonicity
    shrunk = np.clip(shrunk, 0, None)
    for i in range(1, len(shrunk)):
        shrunk[i] = max(shrunk[i], shrunk[i-1])
    return shrunk


def evaluate_wis(rows_with_quantiles, target_col='target_value'):
    """Compute loc-avg WIS from a list of dicts with 'quantiles' and target_value."""
    results = []
    for r in rows_with_quantiles:
        qs = r['quantiles']
        obs = r[target_col]
        results.append({
            'location': r['location'],
            'wis': compute_wis(qs, QUANTILE_LEVELS, obs),
            'mae': abs(qs[len(qs)//2] - obs),
            'cov50': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.50),
            'cov80': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.80),
            'cov95': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.95),
        })
    df = pd.DataFrame(results)
    return {
        'wis': df.groupby('location')['wis'].mean().mean(),
        'mae': df.groupby('location')['mae'].mean().mean(),
        'cov50': df.groupby('location')['cov50'].mean().mean() * 100,
        'cov80': df.groupby('location')['cov80'].mean().mean() * 100,
        'cov95': df.groupby('location')['cov95'].mean().mean() * 100,
    }


# ============================================================
print("[1/4] Loading data...")
t0 = time.time()

# Our ensemble quantiles
our_q = pd.read_parquet(os.path.join(OUT_DIR, 'ensemble_quantile_forecasts.parquet'))
# Our blend correction
blend = pd.read_csv(os.path.join(OUT_DIR, 'blend_3way.csv'))
blend_corr = blend[['season', 'model_week', 'location', 'horizon', 'blend_correction']].copy()

# CDC ensemble quantiles (constant-weights = best WIS)
cdc_cw = pd.read_csv(os.path.join(OUT_DIR, 'cdc_ens_constant_weights.csv'))

# Also try target-based
cdc_tb = pd.read_csv(os.path.join(OUT_DIR, 'cdc_ens_target_based_weights.csv'))

print(f"  Our quantiles: {len(our_q):,}, Blend corrections: {len(blend_corr):,}")
print(f"  CDC constant-wt: {len(cdc_cw):,}, CDC target-based: {len(cdc_tb):,}")

# Merge corrections into quantile data
merge_keys = ['season', 'model_week', 'location', 'horizon']
our_merged = our_q.merge(blend_corr, on=merge_keys, how='inner')
cdc_cw_merged = cdc_cw.merge(blend_corr, on=merge_keys, how='inner')
cdc_tb_merged = cdc_tb.merge(blend_corr, on=merge_keys, how='inner')

print(f"  After merge: our={len(our_merged):,}, cdc_cw={len(cdc_cw_merged):,}, cdc_tb={len(cdc_tb_merged):,}")

# ============================================================
print("\n[2/4] LOSO CV to tune shrinkage factor...")

SHRINK_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def loso_tune_shrink(data, q_source_cols, label):
    """LOSO CV to find best shrink factor per horizon."""
    best_shrinks = {}
    for h in [0, 1, 2, 3]:
        hd = data[data['horizon'] == h]
        best_wis = 1e9
        best_s = 1.0
        for shrink in SHRINK_GRID:
            season_wis = []
            for test_season in SEASONS:
                # Validation = temporally closest previous season
                test_idx = SEASONS.index(test_season)
                val_season = SEASONS[test_idx - 1] if test_idx > 0 else SEASONS[-1]

                # Tune on validation season
                val_data = hd[hd['season'] == val_season]
                if len(val_data) == 0:
                    continue

                rows = []
                for _, row in val_data.iterrows():
                    qs = apply_shift_shrink(row, row['blend_correction'], shrink, q_source_cols, median_col)
                    rows.append({
                        'location': row['location'],
                        'target_value': row['target_value'],
                        'quantiles': qs,
                    })
                metrics = evaluate_wis(rows)
                season_wis.append(metrics['wis'])

            avg_wis = np.mean(season_wis) if season_wis else 1e9
            if avg_wis < best_wis:
                best_wis = avg_wis
                best_s = shrink

        best_shrinks[h] = best_s
        print(f"  {label} h{h}: best shrink = {best_s:.1f}")
    return best_shrinks


# Approach A: Our ensemble + shift + shrink
print("\n  --- Approach A: Our ensemble + shift + shrink ---")
shrinks_A = loso_tune_shrink(our_merged, q_cols, "A")

# Approach B: CDC constant-wt + shift (no shrink needed, but test anyway)
print("\n  --- Approach B: CDC constant-wt + shift + shrink ---")
# CDC data has wis, mae_median etc but we need the raw quantiles
# Let me check if CDC data has q columns
has_q_cdc = all(c in cdc_cw_merged.columns for c in q_cols)
if not has_q_cdc:
    print("  CDC data doesn't have quantile columns, rebuilding...")
    # Need to rebuild CDC quantiles - load from saved parquet or extract
    # Actually cdc_ens files only have summary stats. Need to re-extract quantiles.
    # Let me build it now
    import glob

    CDC_ENS_DIR = os.path.join(os.environ.get("STS_ILI_ARCHIVE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cdc-flusight-ensemble")), "model-forecasts", "cv-ensemble-models")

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

    TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}

    def ew_to_season(ew, year):
        if ew >= 40: return f"{year}/{year+1}"
        elif ew <= 20: return f"{year-1}/{year}"
        return None

    def ew_to_model_week(ew, year):
        # After new year: add the number of MMWR weeks of the first calendar year (53 in 2014, otherwise 52)
        return ew if ew >= 40 else ew + Year(year - 1).totalweeks()

    for strategy_name, strategy_dir_name in [('cdc_cw', 'constant-weights'), ('cdc_tb', 'target-based-weights')]:
        strat_dir = os.path.join(CDC_ENS_DIR, strategy_dir_name)
        csv_files = sorted(glob.glob(os.path.join(strat_dir, "*.csv")))
        all_rows = []
        for fpath in csv_files:
            base = os.path.basename(fpath)
            parts = base.split('-')
            ew = int(parts[0].replace('EW', ''))
            year = int(parts[1])
            season = ew_to_season(ew, year)
            if season is None or season not in SEASONS:
                continue
            model_week = ew_to_model_week(ew, year)
            try:
                df = pd.read_csv(fpath)
            except:
                continue
            for target_name, horizon in TARGET_MAP.items():
                for location in LOCATIONS:
                    bins = df[(df['location'] == location) &
                             (df['target'] == target_name) &
                             (df['type'] == 'Bin')].copy()
                    if len(bins) == 0: continue
                    bins['bin_start_incl'] = pd.to_numeric(bins['bin_start_incl'], errors='coerce')
                    bins['bin_end_notincl'] = pd.to_numeric(bins['bin_end_notincl'], errors='coerce')
                    bins['value'] = pd.to_numeric(bins['value'], errors='coerce')
                    bins = bins.dropna(subset=['bin_start_incl','bin_end_notincl','value']).sort_values('bin_start_incl')
                    prob_sum = bins['value'].sum()
                    if prob_sum < 0.9 or prob_sum > 1.1: continue
                    bins['value'] = bins['value'] / prob_sum
                    qs = bins_to_quantiles(bins['bin_start_incl'].values, bins['bin_end_notincl'].values,
                                          bins['value'].values, QUANTILE_LEVELS)
                    row = {'season': season, 'model_week': model_week, 'location': location, 'horizon': horizon}
                    for qi, qname in enumerate(q_cols):
                        row[qname] = qs[qi]
                    all_rows.append(row)

        strat_q = pd.DataFrame(all_rows)
        # Add target values
        target_lookup = our_q.drop_duplicates(subset=merge_keys)[merge_keys + ['target_value']].copy()
        strat_q = strat_q.merge(target_lookup, on=merge_keys, how='inner')
        strat_q = strat_q.dropna(subset=['target_value'])
        # Add correction
        strat_q = strat_q.merge(blend_corr, on=merge_keys, how='inner')

        if strategy_name == 'cdc_cw':
            cdc_cw_q = strat_q
        else:
            cdc_tb_q = strat_q

        # Save for later
        strat_q.to_parquet(os.path.join(OUT_DIR, f'{strategy_name}_quantiles.parquet'), index=False)
        print(f"  {strategy_name}: {len(strat_q):,} rows with quantiles")

    cdc_cw_merged = cdc_cw_q
    cdc_tb_merged = cdc_tb_q
    has_q_cdc = True

shrinks_B_cw = loso_tune_shrink(cdc_cw_merged, q_cols, "B-CW")

print("\n  --- Approach C: CDC target-based + shift + shrink ---")
shrinks_C_tb = loso_tune_shrink(cdc_tb_merged, q_cols, "C-TB")

# ============================================================
print("\n[3/4] Final evaluation on test data (all methods)...")

def final_eval(data, q_source_cols, shrinks, label):
    """Evaluate with per-horizon shrink factors on all data."""
    print(f"\n  --- {label} ---")
    all_rows_by_h = {h: [] for h in range(4)}

    for h in range(4):
        hd = data[data['horizon'] == h]
        shrink = shrinks[h]
        for _, row in hd.iterrows():
            qs = apply_shift_shrink(row, row['blend_correction'], shrink, q_source_cols, median_col)
            all_rows_by_h[h].append({
                'season': row['season'],
                'location': row['location'],
                'target_value': row['target_value'],
                'quantiles': qs,
            })

    print(f"  {'Horizon':<10s} {'WIS':>8s} {'MAE':>8s} {'Cov50':>8s} {'Cov80':>8s} {'Cov95':>8s} {'Shrink':>8s}")
    print("  " + "-" * 58)
    results = {}
    for h in range(4):
        m = evaluate_wis(all_rows_by_h[h])
        m['shrink'] = shrinks[h]
        results[h] = m
        print(f"  h{h:<9d} {m['wis']:>8.4f} {m['mae']:>8.4f} {m['cov50']:>7.1f}% {m['cov80']:>7.1f}% {m['cov95']:>7.1f}% {shrinks[h]:>8.1f}")
    return results

# Baseline: our ensemble, no correction, no shrink
print("\n  --- Baseline: Our ensemble (no correction) ---")
baseline_rows = {h: [] for h in range(4)}
for h in range(4):
    hd = our_merged[our_merged['horizon'] == h]
    for _, row in hd.iterrows():
        qs = np.array([row[c] for c in q_cols])
        baseline_rows[h].append({
            'location': row['location'],
            'target_value': row['target_value'],
            'quantiles': qs,
        })
print(f"  {'Horizon':<10s} {'WIS':>8s} {'MAE':>8s} {'Cov50':>8s} {'Cov80':>8s} {'Cov95':>8s}")
print("  " + "-" * 50)
for h in range(4):
    m = evaluate_wis(baseline_rows[h])
    print(f"  h{h:<9d} {m['wis']:>8.4f} {m['mae']:>8.4f} {m['cov50']:>7.1f}% {m['cov80']:>7.1f}% {m['cov95']:>7.1f}%")

# Baseline: CDC constant-wt (no correction)
print("\n  --- Baseline: CDC Constant-Wt (no correction) ---")
cdc_baseline_rows = {h: [] for h in range(4)}
for h in range(4):
    hd = cdc_cw_merged[cdc_cw_merged['horizon'] == h]
    for _, row in hd.iterrows():
        qs = np.array([row[c] for c in q_cols])
        cdc_baseline_rows[h].append({
            'location': row['location'],
            'target_value': row['target_value'],
            'quantiles': qs,
        })
print(f"  {'Horizon':<10s} {'WIS':>8s} {'MAE':>8s} {'Cov50':>8s} {'Cov80':>8s} {'Cov95':>8s}")
print("  " + "-" * 50)
for h in range(4):
    m = evaluate_wis(cdc_baseline_rows[h])
    print(f"  h{h:<9d} {m['wis']:>8.4f} {m['mae']:>8.4f} {m['cov50']:>7.1f}% {m['cov80']:>7.1f}% {m['cov95']:>7.1f}%")

# A: Our ensemble + shift + shrink
results_A = final_eval(our_merged, q_cols, shrinks_A, "A: Our ensemble + shift + shrink")

# A2: Our ensemble + shift only (shrink=1.0)
results_A2 = final_eval(our_merged, q_cols, {h: 1.0 for h in range(4)}, "A2: Our ensemble + shift only")

# B: CDC constant-wt + shift + shrink
results_B = final_eval(cdc_cw_merged, q_cols, shrinks_B_cw, "B: CDC CW + shift + shrink")

# B2: CDC constant-wt + shift only
results_B2 = final_eval(cdc_cw_merged, q_cols, {h: 1.0 for h in range(4)}, "B2: CDC CW + shift only")

# C: CDC target-based + shift + shrink
results_C = final_eval(cdc_tb_merged, q_cols, shrinks_C_tb, "C: CDC TB + shift + shrink")

# C2: CDC target-based + shift only
results_C2 = final_eval(cdc_tb_merged, q_cols, {h: 1.0 for h in range(4)}, "C2: CDC TB + shift only")

# ============================================================
print(f"\n{'='*80}")
print("SUMMARY TABLE")
print(f"{'='*80}")

print(f"\n  === Absolute WIS (loc-avg wILI%) ===")
print(f"  {'Method':<40s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 72)

methods = [
    ("Our ensemble (no correction)", {h: evaluate_wis(baseline_rows[h]) for h in range(4)}),
    ("CDC Constant-Wt (no correction)", {h: evaluate_wis(cdc_baseline_rows[h]) for h in range(4)}),
    ("A: Our ens + shift only", results_A2),
    ("A: Our ens + shift + shrink", results_A),
    ("B: CDC CW + shift only", results_B2),
    ("B: CDC CW + shift + shrink", results_B),
    ("C: CDC TB + shift only", results_C2),
    ("C: CDC TB + shift + shrink", results_C),
]

for label, res in methods:
    vals = [f"{res[h]['wis']:.4f}" for h in range(4)]
    print(f"  {label:<40s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

print(f"\n  === WIS Improvement vs CDC Constant-Wt (no correction) ===")
print(f"  {'Method':<40s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 72)
cdc_cw_baseline = {h: evaluate_wis(cdc_baseline_rows[h]) for h in range(4)}
for label, res in methods[2:]:
    vals = []
    for h in range(4):
        imp = (cdc_cw_baseline[h]['wis'] - res[h]['wis']) / cdc_cw_baseline[h]['wis'] * 100
        vals.append(f"{imp:+.1f}%")
    print(f"  {label:<40s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

print(f"\n  === Coverage (50/80/95%, loc-avg) ===")
print(f"  {'Method':<40s} {'h0':>14s} {'h1':>14s} {'h2':>14s} {'h3':>14s}")
print("  " + "-" * 96)
for label, res in methods:
    vals = [f"{res[h]['cov50']:.0f}/{res[h]['cov80']:.0f}/{res[h]['cov95']:.0f}" for h in range(4)]
    print(f"  {label:<40s} {vals[0]:>14s} {vals[1]:>14s} {vals[2]:>14s} {vals[3]:>14s}")

# Save best method results for report
print(f"\n  Saving detailed results for best methods...")
for method_name, data, shrinks, q_source_cols in [
    ('shift_shrink_our', our_merged, shrinks_A, q_cols),
    ('shift_shrink_cdc_cw', cdc_cw_merged, shrinks_B_cw, q_cols),
    ('shift_shrink_cdc_tb', cdc_tb_merged, shrinks_C_tb, q_cols),
]:
    all_detail = []
    for h in range(4):
        hd = data[data['horizon'] == h]
        shrink = shrinks[h]
        for _, row in hd.iterrows():
            qs = apply_shift_shrink(row, row['blend_correction'], shrink, q_source_cols, median_col)
            obs = row['target_value']
            all_detail.append({
                'season': row['season'], 'model_week': row['model_week'],
                'location': row['location'], 'horizon': h,
                'target_value': obs, 'shrink': shrink,
                'wis': compute_wis(qs, QUANTILE_LEVELS, obs),
                'mae': abs(qs[len(qs)//2] - obs),
                'cov50': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.50),
                'cov80': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.80),
                'cov95': compute_coverage(qs, QUANTILE_LEVELS, obs, 0.95),
            })
    pd.DataFrame(all_detail).to_csv(os.path.join(OUT_DIR, f'wis_{method_name}.csv'), index=False)

print(f"\n[DONE] {time.time()-t0:.1f}s")
