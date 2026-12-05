# -*- coding: utf-8 -*-
"""Block-bootstrap confidence intervals (R2#11/12) and WIS decomposition + interval coverage (R1#3/R2#10) for the final
hospitalization run (9-team target, GAT fixed a priori, 5 seeds), in the paper's scopes (Sub-national = 52 locations
without US; National = US). Per-row scores are seed-averaged exactly as in _table1_rows_twosided.py.

Bootstrap design: the improvement is a ratio of sums, so sums over locations are formed per reference week first; a
circular moving-block bootstrap (block length L weeks) is then run on the weekly sums within each season (every season
keeps its own number of weeks), which preserves the cross-location dependence exactly and the within-season serial
dependence up to L weeks. A location-cluster bootstrap (resampling the 52 locations) is reported alongside for the
sub-national scope. Two-sided bootstrap p-values are Holm-adjusted across the four horizons of a scope.

usage: STS_TARGET_POOL=team9 STS_SCALE_MODE=pop python _bootstrap_decomp.py correction/_team9_gat1l_seed*/blend_3way_results_honest.csv
outputs: report/wis_decomposition_team9.csv, report/bootstrap_ci_team9.csv, report/tab_decomp_rows.tex, report/tab_bootstrap_rows.tex
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _score_blend import fe_quantiles, wis_vec, QCOLS, QL, PAIRS, MED, KEY  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
B_REP = 2000
BLOCK = int(os.environ.get('STS_BOOT_BLOCK', 4))
rng = np.random.default_rng(20261103)
SUF = '' if BLOCK == 4 else f'_L{BLOCK}'


def wis_parts(Q, y):
    """WIS = dispersion + underprediction + overprediction (Bracher et al. 2021), same normalisation as wis_vec."""
    disp = np.zeros(len(y))
    under = 0.5 * np.maximum(0, y - Q[:, MED])
    over = 0.5 * np.maximum(0, Q[:, MED] - y)
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, j]
        disp = disp + (a / 2) * (hi - lo)
        over = over + np.maximum(0, lo - y)
        under = under + np.maximum(0, y - hi)
    n = len(PAIRS) + 0.5
    return disp / n, under / n, over / n


files = sys.argv[1:]
parts = []
for f in files:
    b = pd.read_csv(f, dtype={'location': str})
    b['reference_date'] = pd.to_datetime(b['reference_date'])
    b['location'] = b['location'].str.zfill(2)
    s = b['scale']
    for c in ['hybrid_correction', 'lstm_correction', 'gat_correction']:
        b[c] = b[c].clip(lower=-s, upper=s)
    b['blend'] = b['w_hybrid'] * b['hybrid_correction'] + b['w_lstm'] * b['lstm_correction'] + b['w_gat'] * b['gat_correction']
    m = b[KEY + ['season', 'target_value', 'blend']].merge(fe_quantiles(), on=KEY, how='inner')
    Q = m[QCOLS].values.astype(float)
    y = m['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + m['blend'].values[:, None]).clip(min=0), axis=1)
    for tag, QQ in [('b', Q), ('s', Qc)]:
        m[f'wis_{tag}'] = wis_vec(QQ, y)
        d_, u_, o_ = wis_parts(QQ, y)
        assert np.allclose(d_ + u_ + o_, m[f'wis_{tag}'].values), 'decomposition does not add up'
        m[f'disp_{tag}'], m[f'under_{tag}'], m[f'over_{tag}'] = d_, u_, o_
        m[f'cov50_{tag}'] = ((QQ[:, 6] <= y) & (y <= QQ[:, 16])).astype(float)
        m[f'cov95_{tag}'] = ((QQ[:, 1] <= y) & (y <= QQ[:, 21])).astype(float)
        m[f'cov80_{tag}'] = ((QQ[:, 3] <= y) & (y <= QQ[:, 19])).astype(float)
    parts.append(m.drop(columns=QCOLS))
VAL = [c for c in parts[0].columns if c not in KEY + ['season']]
d = pd.concat(parts).groupby(KEY + ['season'], as_index=False)[VAL].mean()
print(f"{len(files)} seed files; {len(d)} scored rows; seasons {sorted(d['season'].unique())}")

SCOPES = {'Sub-national': d[d['location'] != 'US'], 'National': d[d['location'] == 'US']}

# ---------------------------------------------------------------- WIS decomposition + coverage
rows = []
for scope, sub in SCOPES.items():
    for h in range(4):
        g = sub[sub['horizon'] == h]
        r = {'scope': scope, 'horizon': h, 'n': len(g)}
        for c in VAL:
            r[c] = g[c].mean()
        r['imp'] = (1 - r['wis_s'] / r['wis_b']) * 100
        rows.append(r)
dec = pd.DataFrame(rows)
dec.to_csv(os.path.join(BASE, 'report', f'wis_decomposition_team9{SUF}.csv'), index=False)
print("\nWIS decomposition (base -> STS): dispersion / underprediction / overprediction; coverage 50% / 95%")
for _, r in dec.iterrows():
    print(f"  {r['scope']:13s} h{int(r['horizon'])}  WIS {r['wis_b']:6.1f} -> {r['wis_s']:6.1f} ({r['imp']:5.1f}%) | "
          f"disp {r['disp_b']:5.1f} -> {r['disp_s']:5.1f} | under {r['under_b']:5.1f} -> {r['under_s']:5.1f} | "
          f"over {r['over_b']:5.1f} -> {r['over_s']:5.1f} | cov50 {100*r['cov50_b']:4.1f} -> {100*r['cov50_s']:4.1f} | "
          f"cov80 {100*r['cov80_b']:4.1f} -> {100*r['cov80_s']:4.1f} | cov95 {100*r['cov95_b']:4.1f} -> {100*r['cov95_s']:4.1f}")

# ---------------------------------------------------------------- block bootstrap


def block_boot(week_sums, B=B_REP, L=BLOCK):
    """week_sums: DataFrame indexed by reference_date (sorted) with columns season, b, s. Returns B improvements (%)."""
    tot_b = np.zeros(B)
    tot_s = np.zeros(B)
    for se, g in week_sums.groupby('season', sort=True):
        g = g.sort_index()
        n = len(g)
        nb = int(np.ceil(n / L))
        starts = rng.integers(0, n, size=(B, nb))
        idx = ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(B, nb * L)[:, :n]
        tot_b += g['b'].values[idx].sum(axis=1)
        tot_s += g['s'].values[idx].sum(axis=1)
    return (1 - tot_s / tot_b) * 100


def cluster_boot(unit_sums, B=B_REP):
    """unit_sums: DataFrame with columns b, s (one row per location). Resample locations with replacement."""
    n = len(unit_sums)
    idx = rng.integers(0, n, size=(B, n))
    return (1 - unit_sums['s'].values[idx].sum(axis=1) / unit_sums['b'].values[idx].sum(axis=1)) * 100


def summarise(boot, point):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return lo, hi, min(1.0, p)


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, ps[i] * (len(ps) - k))
        adj[i] = min(1.0, run)
    return adj


out = []
for scope, sub in SCOPES.items():
    for season in ['all'] + sorted(sub['season'].unique()):
        ss = sub if season == 'all' else sub[sub['season'] == season]
        recs = []
        for h in range(4):
            g = ss[ss['horizon'] == h]
            wk = g.groupby('reference_date').agg(season=('season', 'first'), b=('wis_b', 'sum'), s=('wis_s', 'sum'))
            point = (1 - g['wis_s'].sum() / g['wis_b'].sum()) * 100
            bt = block_boot(wk)
            lo, hi, p = summarise(bt, point)
            rec = {'scope': scope, 'season': season, 'horizon': h, 'imp': point, 'ci_lo': lo, 'ci_hi': hi, 'p_boot': p,
                   'n_weeks': len(wk)}
            if scope == 'Sub-national':
                loc = g.groupby('location').agg(b=('wis_b', 'sum'), s=('wis_s', 'sum'))
                cb = cluster_boot(loc)
                rec['ci_lo_loc'], rec['ci_hi_loc'], rec['p_loc'] = summarise(cb, point)
            recs.append(rec)
        padj = holm([r['p_boot'] for r in recs])
        for r, pa in zip(recs, padj):
            r['p_holm'] = pa
        out.extend(recs)
ci = pd.DataFrame(out)
ci.to_csv(os.path.join(BASE, 'report', f'bootstrap_ci_team9{SUF}.csv'), index=False)
print(f"\nBlock bootstrap ({B_REP} replicates, block = {BLOCK} weeks, within season; location-cluster CI for Sub-national)")
for _, r in ci.iterrows():
    extra = f" | loc-cluster [{r['ci_lo_loc']:5.1f}, {r['ci_hi_loc']:5.1f}]" if r['scope'] == 'Sub-national' else ''
    print(f"  {r['scope']:13s} {r['season']:8s} h{int(r['horizon'])}  {r['imp']:5.1f}  [{r['ci_lo']:5.1f}, {r['ci_hi']:5.1f}]"
          f"  p={r['p_boot']:.3f} holm={r['p_holm']:.3f}{extra}  ({int(r['n_weeks'])} weeks)")


# ---------------------------------------------------------------- LaTeX rows
def pf(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


tex = []
for scope in SCOPES:
    for h in range(4):
        r = dec[(dec['scope'] == scope) & (dec['horizon'] == h)].iloc[0]
        lead = f"\\multirow{{4}}{{*}}{{{scope}}}" if h == 0 else ""
        tex.append(f"{lead} & {h} & {r['wis_b']:.1f} & {r['disp_b']:.1f} & {r['under_b']:.1f} & {r['over_b']:.1f} & "
                   f"{r['wis_s']:.1f} & {r['disp_s']:.1f} & {r['under_s']:.1f} & {r['over_s']:.1f} & "
                   f"{100*r['cov50_b']:.0f}/{100*r['cov50_s']:.0f} & {100*r['cov80_b']:.0f}/{100*r['cov80_s']:.0f} & {100*r['cov95_b']:.0f}/{100*r['cov95_s']:.0f} \\\\")
    if scope == 'Sub-national':
        tex.append("\\midrule")
open(os.path.join(BASE, 'report', f'tab_decomp_rows{SUF}.tex'), 'w', encoding='utf-8').write("\n".join(tex))

tex = []
for scope in SCOPES:
    for season in ['all'] + sorted(SCOPES[scope]['season'].unique()):
        for h in range(4):
            r = ci[(ci['scope'] == scope) & (ci['season'] == season) & (ci['horizon'] == h)].iloc[0]
            lead = f"\\multirow{{16}}{{*}}{{{scope}}}" if (season == 'all' and h == 0) else ""
            slab = f"\\multirow{{4}}{{*}}{{{'All seasons' if season == 'all' else season.replace('-', '--')}}}" if h == 0 else ""
            loc = f" & [{r['ci_lo_loc']:.1f}, {r['ci_hi_loc']:.1f}]" if scope == 'Sub-national' else " & --"
            tex.append(f"{lead} & {slab} & {h} & {r['imp']:.1f} & [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]{loc} & {pf(r['p_boot'])} & {pf(r['p_holm'])} \\\\")
    if scope == 'Sub-national':
        tex.append("\\midrule")
open(os.path.join(BASE, 'report', f'tab_bootstrap_rows{SUF}.tex'), 'w', encoding='utf-8').write("\n".join(tex))
print("\nwritten: report/wis_decomposition_team9.csv, report/bootstrap_ci_team9.csv, report/tab_decomp_rows.tex, report/tab_bootstrap_rows.tex")
