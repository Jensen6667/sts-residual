# -*- coding: utf-8 -*-
"""Revision 2026-11-17: LaTeX bodies of the new / regenerated Supporting Information tables, built directly from the
stored result files so that no number is copied by hand. Output: report/r4_tables/*.tex
usage: python _r4_build_tables.py"""
import os

import numpy as np
import pandas as pd

import _common_b3 as C

OUT = os.path.join(C.BASE, 'report', 'r4_tables')
os.makedirs(OUT, exist_ok=True)
B3 = C.OUT
BS = chr(92)
NL = ' ' + BS + BS


def n1(x):
    if x is None or not np.isfinite(x):
        return '--'
    r = round(float(x), 1)
    if r == 0:
        r = 0.0
    return ('$-$' + f"{abs(r):.1f}") if r < 0 else f"{r:.1f}"


def cells(v):
    return ' & '.join(n1(x) for x in v)


def save(name, lines):
    open(os.path.join(OUT, name + '.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(lines) + '\n')
    print(f'--- {name} ({len(lines)} lines)')
    for ln in lines[:60]:
        print(ln)


def piv(d, idx, val):
    return d.pivot_table(index=idx, columns='horizon', values=val, aggfunc='first', sort=False)


# ------------------------------------------------------------------ scored final run (LOSO, forward)
L = [C.load_blend(f) for f in C.LOSO_FILES]
F = [C.load_blend(f) for f in C.FWD_FILES]


def sts_rows(frames, col, one=False):
    S = [C.apply_and_score(f, col) for f in (frames[:1] if one else frames)]
    return np.mean([C.by_h(m, C.sub(m)) for m in S], axis=0), np.mean([C.by_h(m, C.nat(m)) for m in S], axis=0)


STS = {}
for mode, fr in [('loso', L), ('forward', F)]:
    STS[(mode, 'S')] = sts_rows(fr, 'hybrid_correction', one=True)
    STS[(mode, 'T')] = sts_rows(fr, 'lstm_correction')
    STS[(mode, 'G')] = sts_rows(fr, 'gat_correction')
    STS[(mode, 'B')] = sts_rows(fr, 'blend_correction')

# ------------------------------------------------------------------ S17 baselines
sb = pd.read_csv(os.path.join(C.BASE, 'report', 'simple_baselines_team9.csv'))
pp = pd.read_csv(os.path.join(B3, 'postproc_baselines.csv'))


def sb_row(mode, name):
    x = sb[(sb['mode'] == mode) & (sb['baseline'] == name) & (sb['season'] == 'all')]
    s = x[x['scope'] == 'Sub-national'].set_index('horizon')['wis_imp%']
    n = x[x['scope'] == 'National'].set_index('horizon')['wis_imp%']
    return [s[h] for h in range(4)], [n[h] for h in range(4)]


def pp_row(mode, name):
    x = pp[(pp['mode'] == mode) & (pp['method'] == name)].set_index('horizon')
    return [x.loc[h, 'sub_wis_imp'] for h in range(4)], [x.loc[h, 'nat_wis_imp'] for h in range(4)]


ROWS = [('Constant bias per horizon', 'sb', 'const_h'), ('Constant bias per horizon and location', 'sb', 'const_hl'),
        ('Mean of the last two nowcast residuals', 'sb', 'ma2'), ('Mean of the last four nowcast residuals', 'sb', 'ma4'),
        ('Exponentially weighted mean of past nowcast residuals', 'sb', 'ewma0.5'), ('Half of the two-week mean', 'sb', '0.5ma2'),
        ('Epiweek-mean residual alone', 'sb', 'epiweek'), ('Fixed two-term shift ($' + BS + 'tfrac12$ epiweek mean $+' + BS + 'tfrac12$ two-week mean)', 'sb', 'ew+0.5ma2'),
        ('MID', '', ''),
        ('Quantile regression', 'pp', 'qreg'), ('EMOS', 'pp', 'emos'), ('EMOS with lagged residual and epiweek harmonics', 'pp', 'emos+'),
        ('MID', '', ''),
        ('STS-Residual, seasonal branch alone', 'sts', 'S'), ('STS-Residual, temporal branch (LSTM) alone', 'sts', 'T'),
        ('STS-Residual, spatial branch (GAT) alone', 'sts', 'G'), ('STS-Residual, adaptive blend', 'sts', 'B')]
for mode in ['loso', 'forward']:
    lines = []
    for lab, src, key in ROWS:
        if lab == 'MID':
            lines.append('    ' + BS + 'addlinespace[3pt]')
            continue
        s, n = sb_row(mode, key) if src == 'sb' else pp_row(mode, key) if src == 'pp' else STS[(mode, key)]
        lines.append(f"    {lab} & {cells(s)} & {cells(n)}" + NL)
    save(f'baselines_{mode}', lines)

# ------------------------------------------------------------------ S18 width factor
lines = []
for lab, key in [('FluSight-ensemble (uncorrected)', 'FluSight-ensemble'), ('STS-Residual shift', 'sts'), ('STS-Residual shift, then width factor $k_h$', 'sts+k'), ('Width factor only (no shift)', 'width_only')]:
    x = pp[(pp['mode'] == 'loso') & (pp['method'] == key)].set_index('horizon')
    lines.append(f"    {lab} & " + ' & '.join(('--' if key == 'FluSight-ensemble' else n1(x.loc[h, 'sub_wis_imp'])) for h in range(4)) + ' & ' + ' & '.join(f"{x.loc[h, 'sub_cov50']:.0f}" for h in range(4))
                 + ' & ' + ' & '.join(f"{x.loc[h, 'sub_cov95']:.0f}" for h in range(4)) + NL)
save('width', lines)

# ------------------------------------------------------------------ S19 holiday weeks
ho = pd.read_csv(os.path.join(B3, 'holiday_sensitivity.csv'))
lines = []
for method, lab in [('STS blend', 'STS-Residual, adaptive blend'), ('Seasonal alone', 'Seasonal branch alone'), ('fixed two-term', 'Fixed two-term shift'),
                    ('two-term, lookup set to 0 on holiday weeks', 'Fixed two-term shift, epiweek term set to zero in EW50--EW01')]:
    for scope, slab in [('Sub', 'Sub-national'), ('Nat', 'National')]:
        x = ho[(ho['mode'] == 'loso') & (ho['method'] == method) & (ho['scope'] == scope)].set_index('horizon')
        lines.append(f"    {lab if scope == 'Sub' else ''} & {slab} & {cells([x.loc[h, 'all'] for h in range(4)])} & {cells([x.loc[h, 'non_holiday'] for h in range(4)])} & {cells([x.loc[h, 'holiday'] for h in range(4)])}" + NL)
    lines.append('    ' + BS + 'addlinespace[2pt]')
save('holiday', lines[:-1])

# ------------------------------------------------------------------ S21 phase thresholds
ph = pd.read_csv(os.path.join(B3, 'phase_threshold_sensitivity.csv'))
ph = ph[ph['method'] == 'STS blend']
lines = []
for pf, ct in [(0.85, 0.05), (0.75, 0.05), (0.95, 0.05), (0.85, 0.025), (0.85, 0.10)]:
    first = True
    for phase in ['increase', 'peak', 'decrease', 'stable']:
        x = ph[(ph['peak_frac'] == pf) & (ph['change_thr'] == ct) & (ph['phase'] == phase)].set_index('horizon')
        lines.append(f"    {(f'{int(100 * pf)}' + BS + '% / ' + f'{100 * ct:g}' + BS + '%') if first else ''}{' (main text)' if first and (pf, ct) == (0.85, 0.05) else ''} & {phase.capitalize()} & {x['row_share'].iloc[0]:.0f} & {cells([x.loc[h, 'wis_imp'] for h in range(4)])}" + NL)
        first = False
    lines.append('    ' + BS + 'addlinespace[2pt]')
save('phase', lines[:-1])

# ------------------------------------------------------------------ S25 transfer to the nine team models
nt = pd.read_csv(os.path.join(B3, 'named_transfer.csv'))
TEAM = ['CEPH-Rtrend_fluH', 'CMU-TimeSeries', 'CU-ensemble', 'MIGHTE-Nsemble', 'PSI-PROF', 'SigSci-TSENS', 'UM-DeepOutbreak', 'UMass-flusion', 'UVAFluX-Ensemble']
lines = []
agg = {k: [] for k in ['a', 'b', 'c']}
for mdl in TEAM:
    v = []
    for key, (mode, kind) in zip('abc', [('loso', 'transfer'), ('loso', 'lto'), ('forward', 'transfer')]):
        x = nt[(nt['mode'] == mode) & (nt['model'] == mdl) & (nt['kind'] == kind) & (nt['method'] == 'STS') & (nt['season'] == 'all')].set_index('horizon')['sub_wis']
        v.append([x[h] for h in range(4)])
        agg[key].append([x[h] for h in range(4)])
    lines.append(f"    {mdl.replace('_', BS + '_')} & {cells(v[0])} & {cells(v[1])} & {cells(v[2])}" + NL)
lines.append('    ' + BS + 'midrule')
lines.append(f"    Mean of the nine models & {cells(np.mean(agg['a'], 0))} & {cells(np.mean(agg['b'], 0))} & {cells(np.mean(agg['c'], 0))}" + NL)
x = nt[(nt['mode'] == 'loso') & (nt['kind'] == 'lto->FE') & (nt['method'] == 'STS') & (nt['season'] == 'all')].pivot_table(index='model', columns='horizon', values='sub_wis')
lines.append(f"    FluSight-ensemble, correction trained without one team (mean; range) & " + ' & '.join(f"{n1(x[h].mean())} ({n1(x[h].min())} to {n1(x[h].max())})" for h in range(4)) + ' & ' + BS + 'multicolumn{8}{c}{}' + NL)
save('transfer9', lines)
am = pd.read_csv(os.path.join(B3, 'allmodels_transfer.csv'))
for mode in ['loso', 'forward']:
    x = am[(am['mode'] == mode) & (am['method'] == 'STS blend (seed mean)') & (~am['hub_product'])]
    print(f"   outside-pool STS transfer {mode}: n {len(x)}; improved " + ' / '.join(f"{int((x[c] > 0).sum())} of {int(x[c].notna().sum())}" for c in ['sub_h0', 'sub_h1', 'sub_h2', 'sub_h3'])
          + ' | median ' + ' / '.join(n1(x[c].median()) for c in ['sub_h0', 'sub_h1', 'sub_h2', 'sub_h3']) + ' | IQR h0 ' + f"{x['sub_h0'].quantile(.25):.1f} to {x['sub_h0'].quantile(.75):.1f}")
    for nm in ['Google_SAI-FluEns', 'NEU_ISI-AdaptiveEnsemble', 'UMass-trends_ensemble', 'JHU_CSSE-CSSE_Ensemble', 'UGA_flucast-INFLAenza', 'MOBS-GLEAM_FLUH']:
        y = x[x['model'] == nm]
        if len(y):
            print(f"      {nm}: seasons {y['seasons'].iloc[0]} rows {int(y['rows'].iloc[0])} sub " + ' / '.join(n1(y[c].iloc[0]) for c in ['sub_h0', 'sub_h1', 'sub_h2', 'sub_h3']))
print('   models matching MetroCast / Google in the outside pool:', sorted(m for m in am['model'].unique() if 'Metro' in m or 'Google' in m or 'JHU' in m))

# ------------------------------------------------------------------ S22 population terciles and isolated jurisdictions
ss = pd.read_csv(os.path.join(B3, 'state_size_table.csv'))
lines = []
for mode, mlab in [('loso', 'Leave-one-season-out'), ('forward', 'Chronological')]:
    for method, lab in [('STS blend', 'Adaptive blend'), ('Seasonal alone', 'Seasonal branch alone'), ('LSTM alone', 'Temporal branch alone'), ('GAT alone', 'Spatial branch alone'), ('fixed two-term', 'Fixed two-term shift')]:
        x = ss[(ss['mode'] == mode) & (ss['method'] == method)]
        v = [[x[(x['class'] == cl) & (x['horizon'] == h)]['wis_imp'].iloc[0] for h in range(4)] for cl in ['small', 'medium', 'large']]
        lines.append(f"    {mlab if method == 'STS blend' else ''} & {lab} & {cells(v[0])} & {cells(v[1])} & {cells(v[2])}" + NL)
    lines.append('    ' + BS + 'addlinespace[2pt]')
save('size', lines[:-1])
sl = pd.read_csv(os.path.join(B3, 'state_size_by_location.csv'), dtype={'location': str})
x = sl[(sl['mode'] == 'loso') & (sl['horizon'] == 0)].set_index('abbr')
print('   class sizes:', x['class'].value_counts().to_dict(), '| population range by class:', {c: (int(x[x['class'] == c]['pop'].min()), int(x[x['class'] == c]['pop'].max())) for c in ['small', 'medium', 'large']})
print('   within-week correlation of the residual with other locations: AK %.2f HI %.2f PR %.2f | median of all %.2f | lag-1 autocorr AK %.2f HI %.2f PR %.2f median %.2f'
      % (x.loc['AK', 'corr_with_other_locations'], x.loc['HI', 'corr_with_other_locations'], x.loc['PR', 'corr_with_other_locations'], x['corr_with_other_locations'].median(),
         x.loc['AK', 'lag1_autocorr'], x.loc['HI', 'lag1_autocorr'], x.loc['PR', 'lag1_autocorr'], x['lag1_autocorr'].median()))

# ------------------------------------------------------------------ S23 aggregation rules
ag = pd.read_csv(os.path.join(B3, 'aggregation_rules.csv'))
lines = []
for metric in ['WIS', 'MAE']:
    for scope, slab in [('Sub-national (52)', 'Sub-national (52 locations)'), ('All 53 incl. US', 'All 53 locations including the U.S.')]:
        x = ag[(ag['metric'] == metric) & (ag['scope'] == scope)].set_index('horizon')
        lines.append(f"    {metric if scope.startswith('Sub') else ''} & {slab} & {cells([x.loc[h, 'pooled'] for h in range(4)])} & {cells([x.loc[h, 'unweighted_mean'] for h in range(4)])} & {cells([x.loc[h, 'median'] for h in range(4)])}" + NL)
    lines.append('    ' + BS + 'addlinespace[2pt]')
save('aggregation', lines[:-1])

# ------------------------------------------------------------------ S26 hyperparameters by fold
hp = pd.read_csv(os.path.join(B3, 'fold_hyperparameters.csv'))
lines = []
for mode, mlab in [('loso', 'LOSO'), ('forward', 'Chronological')]:
    for T in sorted(hp[hp['mode'] == mode]['test_season'].unique()):
        for h in range(4):
            d = hp[(hp['mode'] == mode) & (hp['test_season'] == T) & (hp['horizon'] == h)]
            Lv, bv = sorted(d['lookback'].unique()), sorted(d['alpha'].unique())
            assert len(Lv) == 1 and len(bv) == 1, (mode, T, h, Lv, bv)

            def w(c):
                return f"{d[c].mean():.2f} ({d[c].min():.1f}--{d[c].max():.1f})"
            lines.append(f"    {mlab if (T == sorted(hp[hp['mode'] == mode]['test_season'].unique())[0] and h == 0) else ''} & {T.replace('-', '--') if h == 0 else ''} & {h} & {int(Lv[0])} & {bv[0]:.1f} & {w('w_hybrid')} & {w('w_lstm')} & {w('w_gat')}" + NL)
        lines.append('    ' + BS + 'addlinespace[2pt]')
save('hyper', lines[:-1])
print('   mean LOSO weights by horizon:', hp[hp['mode'] == 'loso'].groupby('horizon')[['w_hybrid', 'w_lstm', 'w_gat']].mean().round(2).values.tolist())

# ------------------------------------------------------------------ S27 an earlier season (2022-23)
ms = pd.read_csv(os.path.join(B3, 'more_seasons.csv'))
oa = pd.read_csv(os.path.join(B3, 'onset_alignment.csv'))
lines = []
for win_ms, win_oa, wlab in [('three seasons (paper window)', 'three seasons (paper window)', '2023--24 to 2025--26'), ('four seasons (without 2021-22)', 'four seasons (2022-23 on)', '2022--23 to 2025--26')]:
    for mode, mlab in [('loso', 'LOSO'), ('forward', 'Chronological')]:
        cal = oa[(oa['window'] == win_oa) & (oa['mode'] == mode) & (oa['key'] == 'calendar epiweek (paper)')].set_index('horizon')
        ons = oa[(oa['window'] == win_oa) & (oa['mode'] == mode) & (oa['key'] == 'weeks since national onset, theta 1.0')].set_index('horizon')
        ma = ms[(ms['window'] == win_ms) & (ms['mode'] == mode) & (ms['method'] == 'half of the 2-week error alone') & (ms['season'] == 'all')].set_index('horizon')
        lines.append(f"    {wlab if mode == 'loso' else ''} & {mlab} & {cells([cal.loc[h, 'sub'] for h in range(4)])} & {cells([ons.loc[h, 'sub'] for h in range(4)])} & {cells([ma.loc[h, 'sub'] for h in range(4)])}" + NL)
    lines.append('    ' + BS + 'addlinespace[2pt]')
save('seasons4', lines[:-1])
x = ms[(ms['window'] == 'four seasons (without 2021-22)') & (ms['method'] == 'fixed two-term') & (ms['season'] != 'all')]
print('   four seasons, fixed two-term (calendar key), by test season:')
print(piv(x, ['mode', 'season'], 'sub').round(1).to_string())

# ------------------------------------------------------------------ S28 ILI
ib = pd.read_csv(os.path.join(B3, 'ili_baselines.csv'))
iv = pd.read_csv(os.path.join(B3, 'ili_variants_scores.csv'))
lines = []
for lab, src, key in [('Constant bias per horizon', 'b', 'constant bias per horizon'), ('Mean of the last two nowcast residuals', 'b', 'two-week moving-average shift'),
                      ('Half of the two-week mean', 'b', 'half of the two-week moving average'), ('Epiweek-mean residual alone', 'b', 'epiweek lookup alone'),
                      ('Fixed two-term shift', 'b', 'fixed two-term shift'), ('MID', '', ''),
                      ('STS-Residual, seasonal branch alone', 'v', 'hybrid'), ('STS-Residual, temporal branch (LSTM) alone', 'v', 'lstm'),
                      ('STS-Residual, spatial branch (GAT) alone', 'v', 'gat'), ('STS-Residual, adaptive blend', 'v', 'blend')]:
    if lab == 'MID':
        lines.append('    ' + BS + 'addlinespace[3pt]')
        continue
    row = []
    for mode in ['loso', 'forward']:
        for val in (['regional', 'national'] if src == 'b' else ['regional_mean', 'national_mean']):
            if src == 'b':
                x = ib[(ib['mode'] == mode) & (ib['method'] == key)].set_index('horizon')[val]
            else:
                x = iv[(iv['variant'] == 'ilifix') & (iv['mode'] == mode) & (iv['component'] == key)].set_index('horizon')[val]
            row.append(cells([x[h] for h in range(4)]))
    lines.append(f"    {lab} & " + ' & '.join(row) + NL)
save('ili', lines)
x = iv[(iv['variant'] == 'ilifix') & (iv['mode'] == 'loso')]
print('   ILI seed SD (regional), LOSO fixed config:', piv(x, 'component', 'regional_sd').round(2).to_dict('index'))

# ------------------------------------------------------------------ prospective record, not a table of the paper (rows written by prospective_record.py; skipped when the file is absent)
PR = os.path.join(C.BASE, 'report', 'prospective_rows.csv')
if os.path.exists(PR):
    pr = pd.read_csv(PR, dtype={'location': str})
    lines = []
    for scope, m in [('Sub-national (52)', pr['location'] != 'US'), ('National', pr['location'] == 'US')]:
        for h in range(4):
            g = pr[m & (pr['horizon'] == h)]
            lines.append(f"    {scope if h == 0 else ''} & {h} & {g['ref'].nunique()} & {len(g)} & {g['wis_b'].mean():.1f} & {g['wis_c'].mean():.1f} & {n1(100 * (1 - g['wis_c'].sum() / g['wis_b'].sum()))} & {n1(100 * (1 - g['lwis_c'].sum() / g['lwis_b'].sum()))} & "
                         f"{n1(100 * (1 - g['ae_c'].sum() / g['ae_b'].sum()))} & {100 * g['cov95_b'].mean():.0f}/{100 * g['cov95_c'].mean():.0f}" + NL)
        lines.append('    ' + BS + 'midrule')
    save('prospective', lines[:-1])
print('done ->', OUT)
