# -*- coding: utf-8 -*-
"""
17_wis_evaluation.py
WIS (Weighted Interval Score) + Coverage evaluation.

Strategy: Shift ensemble quantile distribution by our correction.
  corrected_q_k = ensemble_avg_q_k + correction

Evaluate with:
  1. WIS (Weighted Interval Score) - CDC FluSight standard metric
  2. Coverage (50%, 80%, 95% PI)
  3. MAE (for comparison with previous results)

Uses corrections from:
  - Hybrid C (09_counter_error.py results)
  - LSTM (best tuned from 16_lstm_tuning.py)
  - Combined best: Hybrid(h0) + LSTM(h1-h3)
"""

import os, sys, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from epiweeks import Week

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, DATA_DIR, assign_scale

OUT_DIR = os.path.join(os.path.dirname(__file__), 'correction')
os.makedirs(OUT_DIR, exist_ok=True)

QUANTILE_LEVELS = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
                   0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                   0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
Q_COL_NAMES = [f"q{q}" for q in QUANTILE_LEVELS]

# ============================================================
# 1. WIS computation
# ============================================================
def compute_wis(quantiles, quantile_levels, observed):
    """
    Compute WIS for a single forecast.
    quantiles: array of predicted quantile values (length K)
    quantile_levels: array of quantile levels (length K)
    observed: scalar true value
    """
    K = len(quantile_levels)

    # Absolute error of median
    median_idx = np.argmin(np.abs(np.array(quantile_levels) - 0.5))
    ae_median = abs(quantiles[median_idx] - observed)

    # Interval scores for symmetric pairs
    # Pair (alpha): lower = alpha/2, upper = 1 - alpha/2
    alphas = []
    is_scores = []

    ql = np.array(quantile_levels)
    for i in range(len(ql)):
        for j in range(i+1, len(ql)):
            alpha = round(2 * min(ql[i], 1 - ql[j]), 4)
            if abs(ql[i] - alpha/2) < 1e-6 and abs(ql[j] - (1 - alpha/2)) < 1e-6:
                lower = quantiles[i]
                upper = quantiles[j]
                width = upper - lower
                penalty_lower = (2/alpha) * max(0, lower - observed)
                penalty_upper = (2/alpha) * max(0, observed - upper)
                is_score = width + penalty_lower + penalty_upper
                alphas.append(alpha)
                is_scores.append(is_score)

    if len(is_scores) == 0:
        return ae_median

    # WIS = (1/(K+0.5)) * (0.5*|median - y| + sum(alpha_k/2 * IS_k))
    wis = 0.5 * ae_median
    for alpha, is_score in zip(alphas, is_scores):
        wis += (alpha / 2) * is_score
    wis /= (len(alphas) + 0.5)

    return wis


def compute_coverage(quantiles, quantile_levels, observed, ci_level=0.95):
    """Check if observed falls within the CI_LEVEL prediction interval."""
    alpha = 1 - ci_level
    ql = np.array(quantile_levels)
    lower_idx = np.argmin(np.abs(ql - alpha/2))
    upper_idx = np.argmin(np.abs(ql - (1 - alpha/2)))
    return 1 if quantiles[lower_idx] <= observed <= quantiles[upper_idx] else 0


# ============================================================
# 2. Load data
# ============================================================
print("[1/5] Loading data...")
t0 = time.time()

# Quantile ensemble
qf_path = os.path.join(DATA_DIR, 'all_quantile_forecasts.parquet')
if not os.path.exists(qf_path):
    print("  ERROR: Run 15_build_quantile_ensemble.py first!")
    sys.exit(1)

qf = pd.read_parquet(qf_path)
qf['reference_date'] = pd.to_datetime(qf['reference_date'])
qf['target_end_date'] = pd.to_datetime(qf['target_end_date'])

def assign_season(date):
    if date.month >= 10: return f"{date.year}-{date.year+1-2000:02d}"
    elif date.month <= 5: return f"{date.year-1}-{date.year-2000:02d}"
    else: return f"{date.year}-{date.year-2000:02d}"

qf['season'] = qf['reference_date'].apply(assign_season)
print(f"  Quantile forecasts: {len(qf):,} rows")

# Available q columns
avail_q_cols = [c for c in Q_COL_NAMES if c in qf.columns]
avail_q_levels = [float(c[1:]) for c in avail_q_cols]
print(f"  Quantile columns: {len(avail_q_cols)}")

# Load correction results
# Hybrid C
hybrid_path = os.path.join(OUT_DIR, 'hybrid_c_results.csv')
# LSTM
lstm_path = os.path.join(OUT_DIR, 'lstm_results.csv')
# Best tuned
tuned_path = os.path.join(OUT_DIR, 'best_tuned_results.csv')

# We need to regenerate Hybrid C results with the correction values
# Load from 09's approach - we'll re-run a simplified version
df = pd.read_parquet(os.path.join(DATA_DIR, 'all_forecasts_with_errors.parquet'))
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)
df['season'] = df['reference_date'].apply(assign_season)

print("[2/5] Loading correction results...")

corrections = {}  # (method, horizon) -> DataFrame with reference_date, location, correction

# Load LSTM results
if os.path.exists(lstm_path):
    lstm_df = pd.read_csv(lstm_path)
    lstm_df['reference_date'] = pd.to_datetime(lstm_df['reference_date'])
    lstm_df['correction'] = lstm_df['counter_raw']
    corrections['LSTM_original'] = lstm_df[['reference_date', 'location', 'horizon', 'correction',
                                             'ensemble_mean', 'target_value', 'ensemble_error']].copy()
    print(f"  LSTM original: {len(lstm_df)} rows")

# Load best tuned results
if os.path.exists(tuned_path):
    tuned_df = pd.read_csv(tuned_path)
    tuned_df['reference_date'] = pd.to_datetime(tuned_df['reference_date'])
    tuned_df['correction'] = tuned_df['counter_raw']
    corrections['LSTM_tuned'] = tuned_df[['reference_date', 'location', 'horizon', 'correction',
                                           'ensemble_mean', 'target_value', 'ensemble_error']].copy()
    print(f"  LSTM tuned: {len(tuned_df)} rows")

# Re-run Hybrid C to get corrections
print("  Re-computing Hybrid C corrections...")
from epiweeks import Week

ens = df.groupby(['reference_date', 'horizon', 'location', 'season']).agg(
    ensemble_mean=('forecast_median', 'mean'),
    target_value=('target_value', 'first'),
    epiweek=('epiweek', 'first'),
).reset_index()
ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
ens = assign_scale(ens)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']
seasons = sorted(ens['season'].unique())

def compute_rolling_error(data, lookback):
    h0_data = data[data['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].copy()
    h0_data = h0_data.sort_values(['location', 'reference_date'])
    pieces = []
    for loc, g in h0_data.groupby('location'):
        g = g.set_index('reference_date').sort_index()
        rolled = g['ensemble_error'].rolling(f'{lookback * 7}D', min_periods=1).mean().shift(1)
        rolled_df = rolled.reset_index()
        rolled_df.columns = ['reference_date', 'recent_avg_error']
        rolled_df['location'] = loc
        pieces.append(rolled_df)
    rolled_h0 = pd.concat(pieces, ignore_index=True)
    all_pieces = []
    for h in data['horizon'].unique():
        h_roll = rolled_h0.copy()
        h_roll['horizon'] = h
        all_pieces.append(h_roll)
    return pd.concat(all_pieces, ignore_index=True)

LOOKBACK_CANDIDATES = [1, 2, 3, 4, 6, 8]
ALPHA_CANDIDATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

hybrid_results = []
for test_season in seasons:
    train_seasons = [s for s in seasons if s != test_season]
    train = ens[ens['season'] != test_season]
    test = ens[ens['season'] == test_season].copy()
    if len(test) == 0: continue

    ew_avg_rel = train.groupby(['epiweek', 'horizon'])['rel_error'].mean()

    for h in [0, 1, 2, 3]:
        best_alpha, best_lb, best_mae = None, None, float('inf')
        for lb in LOOKBACK_CANDIDATES:
            rolling = compute_rolling_error(ens, lb)
            for alpha in ALPHA_CANDIDATES:
                inner_maes = []
                for iv in train_seasons:
                    iv_data = ens[(ens['season'] == iv) & (ens['horizon'] == h)].copy()
                    it_data = ens[~ens['season'].isin([test_season, iv])]
                    ew_rel = it_data.groupby(['epiweek', 'horizon'])['rel_error'].mean()
                    iv_data['ew_counter'] = iv_data.apply(
                        lambda r: -ew_rel.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
                    iv_data = iv_data.merge(rolling, on=['location', 'horizon', 'reference_date'], how='left')
                    iv_data['recent_counter'] = -iv_data['recent_avg_error'].fillna(0)
                    iv_data['correction'] = (1-alpha)*iv_data['ew_counter'] + alpha*iv_data['recent_counter']
                    iv_data['corrected'] = iv_data['ensemble_mean'] + iv_data['correction']
                    iv_data['corrected_error'] = iv_data['corrected'] - iv_data['target_value']
                    inner_maes.append(iv_data.groupby('location')['corrected_error'].apply(
                        lambda x: x.abs().mean()).mean())
                avg = np.mean(inner_maes)
                if avg < best_mae:
                    best_mae, best_alpha, best_lb = avg, alpha, lb

        test_h = test[test['horizon'] == h].copy()
        test_h['ew_counter'] = test_h.apply(
            lambda r: -ew_avg_rel.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
        rolling = compute_rolling_error(ens, best_lb)
        test_h = test_h.merge(rolling, on=['location', 'horizon', 'reference_date'], how='left')
        test_h['recent_counter'] = -test_h['recent_avg_error'].fillna(0)
        test_h['correction'] = (1-best_alpha)*test_h['ew_counter'] + best_alpha*test_h['recent_counter']
        test_h['corrected'] = test_h['ensemble_mean'] + test_h['correction']
        test_h['corrected_error'] = test_h['corrected'] - test_h['target_value']
        hybrid_results.append(test_h)

hybrid_df = pd.concat(hybrid_results, ignore_index=True)
corrections['Hybrid_C'] = hybrid_df[['reference_date', 'location', 'horizon', 'correction',
                                      'ensemble_mean', 'target_value', 'ensemble_error']].copy()
print(f"  Hybrid C: {len(hybrid_df)} rows")

# Build combined best: Hybrid(h0) + best LSTM(h1-h3)
lstm_key = 'LSTM_tuned' if 'LSTM_tuned' in corrections else 'LSTM_original'
if lstm_key in corrections:
    combined_parts = []
    combined_parts.append(corrections['Hybrid_C'][corrections['Hybrid_C']['horizon'] == 0])
    for h in [1, 2, 3]:
        combined_parts.append(corrections[lstm_key][corrections[lstm_key]['horizon'] == h])
    corrections['Combined_best'] = pd.concat(combined_parts, ignore_index=True)
    print(f"  Combined best: {len(corrections['Combined_best'])} rows")


# ============================================================
# 3. Compute WIS for each method
# ============================================================
print("\n[3/5] Computing WIS and Coverage...")

all_wis_results = []

for method_name, corr_df in corrections.items():
    print(f"\n  Method: {method_name}")

    # Merge corrections with quantile forecasts
    merged = qf.merge(
        corr_df[['reference_date', 'location', 'horizon', 'correction']],
        on=['reference_date', 'location', 'horizon'],
        how='inner'
    )

    if len(merged) == 0:
        print(f"    No matched rows, skipping")
        continue

    # Shift all quantiles by correction, clip at 0 (hospitalizations can't be negative)
    for qc in avail_q_cols:
        merged[f'{qc}_corrected'] = (merged[qc] + merged['correction']).clip(lower=0)

    # Also compute uncorrected WIS for baseline
    for _, row in merged.iterrows():
        obs = row['target_value']

        # Uncorrected
        q_vals_orig = [row[qc] for qc in avail_q_cols]
        wis_orig = compute_wis(q_vals_orig, avail_q_levels, obs)
        cov50_orig = compute_coverage(q_vals_orig, avail_q_levels, obs, 0.50)
        cov80_orig = compute_coverage(q_vals_orig, avail_q_levels, obs, 0.80)
        cov95_orig = compute_coverage(q_vals_orig, avail_q_levels, obs, 0.95)

        # Corrected
        q_vals_corr = [row[f'{qc}_corrected'] for qc in avail_q_cols]
        wis_corr = compute_wis(q_vals_corr, avail_q_levels, obs)
        cov50_corr = compute_coverage(q_vals_corr, avail_q_levels, obs, 0.50)
        cov80_corr = compute_coverage(q_vals_corr, avail_q_levels, obs, 0.80)
        cov95_corr = compute_coverage(q_vals_corr, avail_q_levels, obs, 0.95)

        all_wis_results.append({
            'method': method_name,
            'reference_date': row['reference_date'],
            'location': row['location'],
            'horizon': row['horizon'],
            'season': row['season'],
            'target_value': obs,
            'wis_orig': wis_orig, 'wis_corr': wis_corr,
            'mae_orig': abs(row['q0.5'] - obs),
            'mae_corr': abs(row['q0.5'] + row['correction'] - obs),
            'cov50_orig': cov50_orig, 'cov50_corr': cov50_corr,
            'cov80_orig': cov80_orig, 'cov80_corr': cov80_corr,
            'cov95_orig': cov95_orig, 'cov95_corr': cov95_corr,
        })

    print(f"    Computed {len([r for r in all_wis_results if r['method'] == method_name])} WIS scores")

wis_df = pd.DataFrame(all_wis_results)
wis_df.to_csv(os.path.join(OUT_DIR, 'wis_results.csv'), index=False)


# ============================================================
# 4. Summary tables
# ============================================================
print("\n[4/5] Summary results...")
print(f"\n{'='*80}")
print("WIS, MAE, Coverage by Method and Horizon")
print(f"{'='*80}")

summary_rows = []
for method in wis_df['method'].unique():
    for h in [0, 1, 2, 3]:
        sub = wis_df[(wis_df['method'] == method) & (wis_df['horizon'] == h)]
        if len(sub) == 0:
            continue

        # Per-location averages
        loc_wis_orig = sub.groupby('location')['wis_orig'].mean()
        loc_wis_corr = sub.groupby('location')['wis_corr'].mean()
        loc_mae_orig = sub.groupby('location')['mae_orig'].mean()
        loc_mae_corr = sub.groupby('location')['mae_corr'].mean()

        wis_orig_avg = loc_wis_orig.mean()
        wis_corr_avg = loc_wis_corr.mean()
        mae_orig_avg = loc_mae_orig.mean()
        mae_corr_avg = loc_mae_corr.mean()

        wis_imp = (wis_orig_avg - wis_corr_avg) / wis_orig_avg * 100
        mae_imp = (mae_orig_avg - mae_corr_avg) / mae_orig_avg * 100

        cov50 = sub['cov50_corr'].mean() * 100
        cov80 = sub['cov80_corr'].mean() * 100
        cov95 = sub['cov95_corr'].mean() * 100
        cov50_orig = sub['cov50_orig'].mean() * 100
        cov80_orig = sub['cov80_orig'].mean() * 100
        cov95_orig = sub['cov95_orig'].mean() * 100

        summary_rows.append({
            'method': method, 'horizon': h,
            'wis_orig': wis_orig_avg, 'wis_corr': wis_corr_avg, 'wis_imp%': wis_imp,
            'mae_orig': mae_orig_avg, 'mae_corr': mae_corr_avg, 'mae_imp%': mae_imp,
            'cov50_orig': cov50_orig, 'cov50_corr': cov50,
            'cov80_orig': cov80_orig, 'cov80_corr': cov80,
            'cov95_orig': cov95_orig, 'cov95_corr': cov95,
        })

        print(f"  {method} h{h}: WIS {wis_orig_avg:.1f}->{wis_corr_avg:.1f} ({wis_imp:+.1f}%), "
              f"MAE {mae_orig_avg:.1f}->{mae_corr_avg:.1f} ({mae_imp:+.1f}%), "
              f"Cov95 {cov95_orig:.0f}%->{cov95:.0f}%")

summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(OUT_DIR, 'wis_summary.csv'), index=False)


# ============================================================
# 5. Visualization
# ============================================================
print("\n[5/5] Generating plots...")

# Plot 1: WIS improvement by method and horizon
methods = summary['method'].unique()
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for idx, h in enumerate([0, 1, 2, 3]):
    ax = axes[idx]
    h_data = summary[summary['horizon'] == h].sort_values('wis_imp%', ascending=True)
    colors = ['#e74c3c' if imp > 0 else '#3498db' for imp in h_data['wis_imp%']]
    ax.barh(range(len(h_data)), h_data['wis_imp%'].values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(h_data)))
    ax.set_yticklabels(h_data['method'].values, fontsize=9)
    ax.set_xlabel('WIS Improvement %')
    ax.set_title(f'Horizon {h}')
    ax.axvline(0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='x')

plt.suptitle('WIS Improvement vs Uncorrected Ensemble (positive = better)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'wis_improvement.png'), dpi=150)
plt.close()
print("  Saved wis_improvement.png")

# Plot 2: Coverage comparison
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for idx, h in enumerate([0, 1, 2, 3]):
    ax = axes[idx]
    h_data = summary[summary['horizon'] == h]

    x = np.arange(len(h_data))
    width = 0.35

    for i, (_, row) in enumerate(h_data.iterrows()):
        ax.bar(i - width/2, row['cov95_orig'], width, color='steelblue', alpha=0.6,
               label='Original' if i == 0 else '')
        ax.bar(i + width/2, row['cov95_corr'], width, color='coral', alpha=0.8,
               label='Corrected' if i == 0 else '')

    ax.axhline(95, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xticks(range(len(h_data)))
    ax.set_xticklabels(h_data['method'].values, fontsize=8, rotation=30, ha='right')
    ax.set_ylabel('95% Coverage (%)')
    ax.set_title(f'Horizon {h}')
    ax.set_ylim(0, 105)
    if idx == 0:
        ax.legend()

plt.suptitle('95% Prediction Interval Coverage', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'coverage_comparison.png'), dpi=150)
plt.close()
print("  Saved coverage_comparison.png")

# Plot 3: WIS + MAE + Coverage combined table plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.axis('off')

# Build table
headers = ['Method', 'Horizon', 'WIS (orig)', 'WIS (corr)', 'WIS imp%',
           'MAE imp%', 'Cov50%', 'Cov80%', 'Cov95%']
table_data = []
for _, row in summary.iterrows():
    table_data.append([
        row['method'], f"h{int(row['horizon'])}",
        f"{row['wis_orig']:.1f}", f"{row['wis_corr']:.1f}",
        f"{row['wis_imp%']:+.1f}%",
        f"{row['mae_imp%']:+.1f}%",
        f"{row['cov50_corr']:.0f}%",
        f"{row['cov80_corr']:.0f}%",
        f"{row['cov95_corr']:.0f}%",
    ])

table = ax.table(cellText=table_data, colLabels=headers, loc='center',
                 cellLoc='center', colColours=['#1a3a5c']*len(headers))
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.5)

# Color header text white
for j in range(len(headers)):
    table[0, j].set_text_props(color='white', fontweight='bold')

# Color WIS improvement cells
for i in range(len(table_data)):
    val = summary.iloc[i]['wis_imp%']
    if val > 0:
        table[i+1, 4].set_facecolor('#d4edda')
    else:
        table[i+1, 4].set_facecolor('#f8d7da')

plt.title('WIS Evaluation Summary', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'wis_summary_table.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Saved wis_summary_table.png")

print(f"\n[DONE] {time.time()-t0:.1f}s")
