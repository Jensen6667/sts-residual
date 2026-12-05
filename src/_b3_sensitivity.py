# -*- coding: utf-8 -*-
"""Batch 3 sensitivities on the final run (no retraining): holiday weeks (R2#4), phase thresholds (R2#13), per-fold
hyperparameters (R2#7), aggregation rules (R2#17), one extra week of reporting lag for the fixed shift (R2#9), season
characteristics (R4#2). Outputs in report/batch3/ and report/figs_batch3/.
usage: python _b3_sensitivity.py"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _common_b3 as C

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
HOL = [50, 51, 52, 53, 1]
ens = C.build_ens()
SCORED = {}
for mode, files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    frames = [C.load_blend(f) for f in files]
    SCORED[(mode, 'blend')] = [C.apply_and_score(f, 'blend_correction') for f in frames]
    SCORED[(mode, 'seasonal')] = [C.apply_and_score(frames[0], 'hybrid_correction')]
    rows = frames[0][C.KEY]
    for tag, kw in [('tt', {}), ('tt_nohol', {'exclude_epiweeks': HOL}), ('tt_lag1', {'lag': 1}), ('ew_only', {'w_ew': 1.0, 'w_ma': 0.0}), ('ew_nohol', {'w_ew': 1.0, 'w_ma': 0.0, 'exclude_epiweeks': HOL})]:
        t = C.two_term(ens, mode, **kw).merge(rows, on=C.KEY, how='inner')
        SCORED[(mode, tag)] = [C.apply_and_score(t, 'tt')]
    for k in list(SCORED):
        if k[0] == mode:
            for m in SCORED[k]:
                if 'epiweek' not in m:
                    m['epiweek'] = m.merge(ens[C.KEY + ['epiweek']], on=C.KEY, how='left')['epiweek'].values


def avg(ms, fn):
    return np.mean([fn(m) for m in ms], axis=0)


# ------------------------------------------------------------------ 1. holiday weeks (R2#4)
print("===== 1. Holiday weeks (target epiweek 50-53, 1): WIS improvement % vs FE, h0 / h1 / h2 / h3 =====")
hol_rows = []
for mode in ['loso', 'forward']:
    for tag, label in [('blend', 'STS blend'), ('seasonal', 'Seasonal alone'), ('tt', 'fixed two-term'), ('tt_nohol', 'two-term, lookup set to 0 on holiday weeks'),
                       ('ew_only', 'epiweek lookup alone'), ('ew_nohol', 'lookup alone, 0 on holiday weeks')]:
        ms = SCORED[(mode, tag)]
        for scope, sf in [('Sub', C.sub), ('Nat', C.nat)]:
            allw = avg(ms, lambda m: C.by_h(m, sf(m)))
            non = avg(ms, lambda m: C.by_h(m, sf(m) & ~m['epiweek'].isin(HOL)))
            hol = avg(ms, lambda m: C.by_h(m, sf(m) & m['epiweek'].isin(HOL)))
            share = avg(ms, lambda m: [100 * (m[sf(m) & m['epiweek'].isin(HOL) & (m['horizon'] == h)]['wis_o'].sum() - m[sf(m) & m['epiweek'].isin(HOL) & (m['horizon'] == h)]['wis_c'].sum())
                                       / max(1e-9, (m[sf(m) & (m['horizon'] == h)]['wis_o'].sum() - m[sf(m) & (m['horizon'] == h)]['wis_c'].sum())) for h in range(4)])
            print(f"  {mode:7s} {label:42s} {scope}: all {C.fmt(allw)} | non-holiday {C.fmt(non)} | holiday only {C.fmt(hol)} | share of the WIS reduction from holiday weeks {C.fmt(share)}")
            for h in range(4):
                hol_rows.append({'mode': mode, 'method': label, 'scope': scope, 'horizon': h, 'all': allw[h], 'non_holiday': non[h], 'holiday': hol[h], 'holiday_share_of_gain': share[h]})
m0 = SCORED[('loso', 'blend')][0]
print(f"  holiday target weeks = {100 * m0['epiweek'].isin(HOL).mean():.0f}% of rows and {100 * m0[m0['epiweek'].isin(HOL)]['wis_o'].sum() / m0['wis_o'].sum():.0f}% of the FluSight-ensemble's total WIS")
pd.DataFrame(hol_rows).to_csv(os.path.join(C.OUT, 'holiday_sensitivity.csv'), index=False)

# epiweek-mean residual profile (the Seasonal lookup), per season and horizon
e = ens[ens['location'] != 'US'].copy()
e['wk'] = e['epiweek'].where(e['epiweek'] >= 40, e['epiweek'] + 53)       # season order on the x axis
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for h in range(4):
    ax = axes[h]
    ax.axvspan(50 - 0.5, 54 + 0.5, color='#f2e6c9', lw=0, label='EW50-EW01' if h == 0 else None)
    ax.axhline(0, color='#bbbbbb', lw=0.7)
    for se, colr in zip(sorted(e['season'].unique()), ['#1b9e77', '#d95f02', '#7570b3']):
        g = e[(e['season'] == se) & (e['horizon'] == h)].groupby('wk')['rel_error'].mean()
        ax.plot(g.index, -g.values, color=colr, lw=1.4, label=se if h == 0 else None)
    g = e[e['horizon'] == h].groupby('wk')['rel_error'].mean()
    ax.plot(g.index, -g.values, color='#222222', lw=2.0, ls='--', label='three-season mean' if h == 0 else None)
    ax.set_title(f"h{h}")
    ticks = [40, 44, 48, 52, 56, 60, 64, 68, 72]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t if t <= 53 else t - 53) for t in ticks])
    ax.set_xlabel('target epiweek')
    if h == 0:
        ax.set_ylabel('mean needed correction\n(minus residual, per 100k), 52 locations')
axes[0].legend(fontsize=7, frameon=False, loc='upper right')
fig.suptitle('Epiweek-mean residual profile of the nine-team mean ensemble (what the Seasonal lookup learns)', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(C.FIG, 'C1_epiweek_profile.png'), dpi=140, bbox_inches='tight')
plt.close(fig)

# ------------------------------------------------------------------ 2. phase thresholds (R2#13)
def classify(target, peak_frac, chg):
    n = len(target)
    thr = np.nanmax(target) * peak_frac
    out = []
    for i in range(n):
        diff = target[min(i + 1, n - 1)] - target[i] if i == 0 else target[i] - target[i - 1]
        rel = abs(diff) / max(target[i], 1)
        out.append('peak' if target[i] >= thr else 'increase' if (diff > 0 and rel > chg) else 'decrease' if (diff < 0 and rel > chg) else 'stable')
    return out


print("\n===== 2. Phase thresholds: improvement % by phase (Sub-national, LOSO, blend = 5-seed mean), WIS h0/h1/h2/h3 | MAE h0/h1/h2/h3 | share of rows =====")
ph_rows = []
for peak_frac, chg in [(0.85, 0.05), (0.75, 0.05), (0.95, 0.05), (0.85, 0.025), (0.85, 0.10), (0.75, 0.10), (0.95, 0.025)]:
    for tag, label in [('blend', 'STS blend'), ('tt', 'fixed two-term')]:
        ms = []
        for m in SCORED[('loso', tag)]:
            m = m[m['location'] != 'US'].sort_values(['location', 'season', 'horizon', 'reference_date']).copy()
            m['phase'] = np.concatenate([classify(g['target_value'].values, peak_frac, chg) for _, g in m.groupby(['location', 'season', 'horizon'], sort=False)])
            ms.append(m)
        for ph in ['increase', 'peak', 'decrease', 'stable']:
            w = avg(ms, lambda m: C.by_h(m, m['phase'] == ph))
            a = avg(ms, lambda m: C.by_h(m, m['phase'] == ph, 'ae_o', 'ae_c'))
            share = 100 * (ms[0]['phase'] == ph).mean()
            if tag == 'blend' or (peak_frac, chg) == (0.85, 0.05):
                print(f"  peak>={peak_frac:.2f} change>{chg:.3f} {label:14s} {ph:8s} WIS {C.fmt(w)} | MAE {C.fmt(a)} | {share:4.1f}% of rows")
            for h in range(4):
                ph_rows.append({'peak_frac': peak_frac, 'change_thr': chg, 'method': label, 'phase': ph, 'horizon': h, 'wis_imp': w[h], 'mae_imp': a[h], 'row_share': share})
pd.DataFrame(ph_rows).to_csv(os.path.join(C.OUT, 'phase_threshold_sensitivity.csv'), index=False)

# ------------------------------------------------------------------ 3. per-fold hyperparameters (R2#7)
print("\n===== 3. Selected hyperparameters per fold: Seasonal (lookback L, alpha) and blend weights (w_S / w_T / w_G), 5 seeds =====")
hp = []
for mode, files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    for i, f in enumerate(files):
        w = pd.read_csv(f.replace('.csv', '_weights.csv'))
        w['mode'], w['seed'] = mode, i
        hp.append(w)
hp = pd.concat(hp, ignore_index=True)
hp.to_csv(os.path.join(C.OUT, 'fold_hyperparameters.csv'), index=False)
for mode in ['loso', 'forward']:
    for T in sorted(hp[hp['mode'] == mode]['test_season'].unique()):
        for h in range(4):
            d = hp[(hp['mode'] == mode) & (hp['test_season'] == T) & (hp['horizon'] == h)]
            print(f"  {mode:7s} test {T} h{h}: L {sorted(d['lookback'].unique())} alpha {sorted(d['alpha'].unique())} | w_S {d['w_hybrid'].mean():.2f} [{d['w_hybrid'].min():.1f}-{d['w_hybrid'].max():.1f}] "
                  f"w_T {d['w_lstm'].mean():.2f} [{d['w_lstm'].min():.1f}-{d['w_lstm'].max():.1f}] w_G {d['w_gat'].mean():.2f} [{d['w_gat'].min():.1f}-{d['w_gat'].max():.1f}]")
print("  mean weights by horizon (LOSO): " + ' | '.join(f"h{h} {hp[(hp['mode'] == 'loso') & (hp['horizon'] == h)][['w_hybrid', 'w_lstm', 'w_gat']].mean().round(2).tolist()}" for h in range(4)))
print("  mean weights by horizon (forward): " + ' | '.join(f"h{h} {hp[(hp['mode'] == 'forward') & (hp['horizon'] == h)][['w_hybrid', 'w_lstm', 'w_gat']].mean().round(2).tolist()}" for h in range(4)))

# ------------------------------------------------------------------ 4. aggregation rules (R2#17)
print("\n===== 4. Aggregation rules (LOSO blend, 5-seed mean): pooled ratio of sums vs unweighted mean / median of per-location improvements =====")
ag = []
for metric, o, c in [('WIS', 'wis_o', 'wis_c'), ('MAE', 'ae_o', 'ae_c')]:
    for scope, sf in [('Sub-national (52)', C.sub), ('All 53 incl. US', lambda m: m['location'].notna())]:
        ms = SCORED[('loso', 'blend')]
        pooled = avg(ms, lambda m: C.by_h(m, sf(m), o, c))
        per = np.mean([[m[sf(m) & (m['horizon'] == h)].groupby('location').apply(lambda x: (1 - x[c].sum() / x[o].sum()) * 100).values for h in range(4)] for m in ms], axis=0)
        print(f"  {metric} {scope:18s} pooled {C.fmt(pooled)} | unweighted mean {C.fmt(per.mean(axis=1))} | median {C.fmt(np.median(per, axis=1))} | locations improved {[int((p > 0).sum()) for p in per]}")
        for h in range(4):
            ag.append({'metric': metric, 'scope': scope, 'horizon': h, 'pooled': pooled[h], 'unweighted_mean': per[h].mean(), 'median': np.median(per[h]), 'n_improved': int((per[h] > 0).sum()), 'n': len(per[h])})
pd.DataFrame(ag).to_csv(os.path.join(C.OUT, 'aggregation_rules.csv'), index=False)

# ------------------------------------------------------------------ 5. one more week of reporting lag, fixed two-term shift (R2#9)
print("\n===== 5. Reporting-delay sensitivity of the fixed two-term shift (recent error shifted back one more week) =====")
for mode in ['loso', 'forward']:
    for tag, label in [('tt', 'recent error = weeks T-1, T-2 (as in the paper)'), ('tt_lag1', 'recent error = weeks T-2, T-3'), ('ew_only', 'no recent-error term at all (lookup only, weight 1)')]:
        m = SCORED[(mode, tag)][0]
        print(f"  {mode:7s} {label:52s} Sub {C.fmt(C.by_h(m, C.sub(m)))} | Nat {C.fmt(C.by_h(m, C.nat(m)))}")

# ------------------------------------------------------------------ 6. season characteristics (R4#2)
print("\n===== 6. Season characteristics and improvement (LOSO) =====")
us = ens[(ens['location'] == 'US') & (ens['horizon'] == 0)].sort_values('reference_date')
for se, g in us.groupby('season'):
    y = g['target_value'].values
    pk = g.iloc[int(np.argmax(y))]
    gr = np.diff(np.log(np.maximum(y, 1)))
    sm = pd.Series(y).rolling(3, center=True, min_periods=1).mean().values
    npk = int(sum((sm[i] > sm[i - 1]) and (sm[i] >= sm[i + 1]) and (sm[i] > 0.5 * sm.max()) for i in range(1, len(sm) - 1)))
    mb, mt = SCORED[('loso', 'blend')], SCORED[('loso', 'tt')]
    print(f"  {se}: US peak {int(pk['target_value']):,} (week of {pk['reference_date'].date()}), max weekly growth {100 * (np.exp(gr.max()) - 1):.0f}%, peaks above half-max {npk} | blend Sub "
          f"{C.fmt(avg(mb, lambda m: C.by_h(m, C.sub(m) & (m['season'] == se))))} Nat {C.fmt(avg(mb, lambda m: C.by_h(m, C.nat(m) & (m['season'] == se))))} | two-term Sub "
          f"{C.fmt(avg(mt, lambda m: C.by_h(m, C.sub(m) & (m['season'] == se))))} Nat {C.fmt(avg(mt, lambda m: C.by_h(m, C.nat(m) & (m['season'] == se))))}")
print('\nfigures in', C.FIG)
