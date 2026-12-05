# -*- coding: utf-8 -*-
"""Table 1 in full: for every Wilcoxon signed-rank test of the table the number of pairs, the test statistic and the
unrounded two-sided p-value, next to the mean scores that the table prints.
Hospitalizations: final run, leave-one-season-out, scores averaged over the five seeds (as _table1_rows_twosided.py).
ILI: the run of Table 1 (as _r4_ili_tests.py). A pair is one location (its mean score over all weeks) across the
sub-national locations, and one week at the national scale; the benchmark is paired with the corrected forecast.
Output: report/table1_tests.csv and a print-out.
usage: python table1_tests.py"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import _common_b3 as C
from _ili_blend import load_ili_blend
from _score_blend import MED, QCOLS, wis_vec

rows = []


def add(target, benchmark, scale, h, metric, pair, paired, scores):
    """paired: one row per pair with the columns b (benchmark) and s (corrected); scores: one row per scored forecast."""
    x, z = paired['b'].values, paired['s'].values
    res = wilcoxon(x, z, alternative='two-sided')
    normal = wilcoxon(x, z, alternative='two-sided', method='asymptotic').pvalue
    d = x - z
    rows.append({
        'target': target, 'benchmark': benchmark, 'scale': scale, 'horizon': h, 'metric': metric,
        'n_scored_forecasts': len(scores), 'benchmark_mean': scores['b'].mean(), 'corrected_mean': scores['s'].mean(),
        'difference': scores['s'].mean() - scores['b'].mean(), 'improvement_pct': 100 * (1 - scores['s'].sum() / scores['b'].sum()),
        'pair': pair, 'n_pairs': len(d), 'n_pairs_corrected_better': int((d > 0).sum()), 'n_pairs_tied': int((d == 0).sum()),
        'wilcoxon_statistic': float(res.statistic), 'p_value_method': 'normal approximation' if res.pvalue == normal else 'exact',
        'p_value_two_sided': float(res.pvalue)})


def block(target, benchmark, m, national, sub_label, sub_pair, nat_pair):
    """m: one row per scored forecast with the columns location, horizon, wis_b, wis_s, mae_b, mae_s."""
    for scale, part, pair in [(sub_label, m[m['location'] != national], sub_pair), ('National', m[m['location'] == national], nat_pair)]:
        for h in range(4):
            g = part[part['horizon'] == h]
            for metric in ['wis', 'mae']:
                sc = g.rename(columns={metric + '_b': 'b', metric + '_s': 's'})[['location', 'b', 's']]
                add(target, benchmark, scale, h, metric.upper(), pair, sc.groupby('location')[['b', 's']].mean() if scale != 'National' else sc, sc)


# hospitalizations: every seed scored, then the scores averaged over the seeds for each forecast
parts = []
for f in C.LOSO_FILES:
    m = C.apply_and_score(C.load_blend(f)[C.KEY + ['target_value', 'blend_correction']], 'blend_correction')
    parts.append(m[C.KEY + ['wis_o', 'wis_c', 'ae_o', 'ae_c']])
hosp = pd.concat(parts).groupby(C.KEY, as_index=False).mean().rename(columns={'wis_o': 'wis_b', 'wis_c': 'wis_s', 'ae_o': 'mae_b', 'ae_c': 'mae_s'})
print(f"hospitalizations: {len(parts)} seed files, {len(hosp)} scored forecasts")
block('influenza hospital admissions', 'FluSight-ensemble', hosp, 'US', 'Sub-national (52 locations)', 'location (mean over its weeks)', 'week')

# ILI: constant-weight ensemble of the FluSight Network archive, with and without the correction
MK = ['season', 'model_week', 'location', 'horizon']
b = load_ili_blend(os.path.join(C.BASE, 'old_flusight', 'blend_3way_honest.csv'))
cw = pd.read_parquet(os.path.join(C.BASE, 'old_flusight', 'cdc_cw_quantiles.parquet'))[MK + QCOLS].drop_duplicates(MK)
ili = b.merge(cw, on=MK, how='inner')
Q = ili[QCOLS].values.astype(float)
Qc = np.maximum.accumulate(np.clip(Q + ili['blend_correction'].values[:, None], 0, None), axis=1)
y = ili['target_value'].values.astype(float)
ili['wis_b'], ili['wis_s'] = wis_vec(Q, y), wis_vec(Qc, y)
ili['mae_b'], ili['mae_s'] = np.abs(Q[:, MED] - y), np.abs(Qc[:, MED] - y)
print(f"ILI: {len(ili)} scored forecasts")
block('ILI (weighted % of outpatient visits)', 'constant-weight ensemble', ili, 'US National', 'Sub-national (10 HHS regions)', 'HHS region (mean over its weeks)', 'week')

out = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(out[['target', 'scale', 'horizon', 'metric', 'improvement_pct', 'n_pairs', 'n_pairs_tied', 'wilcoxon_statistic', 'p_value_method',
           'p_value_two_sided']].to_string(index=False, formatters={'improvement_pct': '{:.1f}'.format, 'p_value_two_sided': '{:.3g}'.format}))
path = os.path.join(C.BASE, 'report', 'table1_tests.csv')
out.to_csv(path, index=False, lineterminator='\n')
print(f"\nsaved {path}")
