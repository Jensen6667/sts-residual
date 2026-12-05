# -*- coding: utf-8 -*-
"""Batch 3, ILI dataset (FluSight Network 2010/11-2016/17, 21 models, 11 locations, base = constant-weight ensemble, S = 1):
analyses that need no neural training. Corrections are added to the CW ensemble quantiles (shift, clip >= 0, monotone).
The blend and its branches carry the overcorrection safeguard of the paper (_ili_blend.py), as do the simple baselines.
  A  the manuscript's blend (old_flusight/blend_3way_honest.csv) and its branches alone
  B  simple baselines on the same rows, LOSO and forward (expanding window; 2010/11 has no training season)
  C  block-bootstrap intervals, two-sided p, Holm (4-week circular blocks within season, 2,000 replicates)
  D  WIS decomposition and 50/80/95 % coverage
  E  shared-error statistics of the 21 component models
  F  per-season results and holiday-week split
Outputs report/batch3/ili_*.csv.   usage: python _b3_ili.py"""
import os

import numpy as np
import pandas as pd

import _common_b3 as C
from _ili_blend import load_ili_blend

OLD = os.path.join(C.BASE, 'old_flusight')
MK = ['season', 'model_week', 'location', 'horizon']
QC = C.QCOLS
prep = pd.read_parquet(os.path.join(OLD, 'old_flusight_prepared.parquet'))
cw = pd.read_parquet(os.path.join(OLD, 'cdc_cw_quantiles.parquet'))[MK + QC].drop_duplicates(MK)
SEASONS = sorted(prep['season'].unique())
ens = prep[MK + ['epiweek', 'ensemble_value', 'target_value', 'ensemble_error', 'scale', 'rel_error']].copy()
blend = load_ili_blend(os.path.join(OLD, 'blend_3way_honest.csv'))   # with the overcorrection safeguard (branches limited to +-1)
ROWS = blend[MK]
rng = np.random.default_rng(20261111)


def score(rows, col):
    m = rows.merge(cw, on=MK, how='inner')
    Q = m[QC].values.astype(float)
    y = m['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + m[col].values[:, None]).clip(min=0), axis=1)
    m = m.drop(columns=QC)
    m['wis_o'], m['wis_c'] = C.wis_vec(Q, y), C.wis_vec(Qc, y)
    m['ae_o'], m['ae_c'] = np.abs(Q[:, 11] - y), np.abs(Qc[:, 11] - y)
    for nm, lo, hi in [('cov50', 6, 16), ('cov80', 3, 19), ('cov95', 1, 21)]:
        m[nm + '_o'] = ((Q[:, lo] <= y) & (y <= Q[:, hi])).astype(float)
        m[nm + '_c'] = ((Qc[:, lo] <= y) & (y <= Qc[:, hi])).astype(float)
    # Bracher decomposition (dispersion / underprediction / overprediction), original and corrected
    for tag, QQ in [('o', Q), ('c', Qc)]:
        disp = np.zeros(len(y)); under = 0.5 * np.maximum(0, y - QQ[:, 11]); over = 0.5 * np.maximum(0, QQ[:, 11] - y)
        for i, j in C.PAIRS:
            a = 2 * C.QL[i]
            disp += (a / 2) * (QQ[:, j] - QQ[:, i]); over += np.maximum(0, QQ[:, i] - y); under += np.maximum(0, y - QQ[:, j])
        n = len(C.PAIRS) + 0.5
        m['disp_' + tag], m['under_' + tag], m['over_' + tag] = disp / n, under / n, over / n
    return m


def reg(m):
    return m['location'] != 'US National'


def natl(m):
    return m['location'] == 'US National'


def line(label, m):
    return f"  {label:46s} Regional {C.fmt(C.by_h(m, reg(m)))} | National {C.fmt(C.by_h(m, natl(m)))}"


# ------------------------------------------------------------------ A. manuscript blend and branches
print("===== A. ILI, manuscript blend (LOSO): WIS improvement % vs the CW ensemble, h0 / h1 / h2 / h3 =====")
mb = score(blend, 'blend_correction')
print(line('STS blend (blend_3way_honest.csv)', mb))
print('  MAE improvement:                               Regional ' + C.fmt(C.by_h(mb, reg(mb), 'ae_o', 'ae_c')) + ' | National ' + C.fmt(C.by_h(mb, natl(mb), 'ae_o', 'ae_c')))
for c, lab in [('hybrid_correction', 'Seasonal alone'), ('lstm_correction', 'LSTM alone'), ('gat_correction', 'GAT alone')]:
    print(line(lab, score(blend, c)))
print(line('STS blend without the safeguard', score(blend, 'blend_correction_raw')))
print('  mean blend weights (S/T/G) by horizon: ' + ' | '.join(f"h{h} {blend[blend['horizon'] == h][['w_hybrid', 'w_lstm', 'w_gat']].mean().round(2).tolist()}" for h in range(4)))
changed = (blend['blend_correction'] - blend['blend_correction_raw']).abs() > 1e-9
print(f"  rows {len(mb)}; the safeguard changes the blend on {100 * changed.mean():.1f}% of rows (" +
      ', '.join(f"h{h} {100 * changed[blend['horizon'] == h].mean():.1f}%" for h in range(4)) + ')')

# ------------------------------------------------------------------ B. simple baselines, LOSO and forward
h0 = ens[ens['horizon'] == 0].sort_values(['location', 'season', 'model_week'])
parts = []
for (loc, se), g in h0.groupby(['location', 'season']):
    g = g.sort_values('model_week')
    parts.append(pd.DataFrame({'location': loc, 'season': se, 'model_week': g['model_week'].values,
                               'ma2': g['ensemble_error'].rolling(2, min_periods=1).mean().shift(1).values,
                               'ma4': g['ensemble_error'].rolling(4, min_periods=1).mean().shift(1).values,
                               'ma2_lag1': g['ensemble_error'].rolling(2, min_periods=1).mean().shift(2).values}))
E = ens.merge(pd.concat(parts, ignore_index=True), on=['location', 'season', 'model_week'], how='left')
BL = {}
res = []
for mode in ['loso', 'forward']:
    out = []
    for T in SEASONS:
        tr_s = [s for s in SEASONS if s != T] if mode == 'loso' else [s for s in SEASONS if s < T]
        if not tr_s:
            continue
        tr, te = E[E['season'].isin(tr_s)], E[E['season'] == T].copy()
        look = tr.groupby(['epiweek', 'horizon'])['rel_error'].mean()
        te['const'] = -te['horizon'].map(tr.groupby('horizon')['rel_error'].mean()) * te['scale']
        te['ew'] = -pd.Series(pd.MultiIndex.from_arrays([te['epiweek'], te['horizon']]).map(look), index=te.index).fillna(0) * te['scale']
        for c in ['ma2', 'ma4', 'ma2_lag1']:
            te[c] = -te[c].fillna(0)
        te['0.5ma2'] = 0.5 * te['ma2']
        te['tt'] = 0.5 * te['ew'] + 0.5 * te['ma2']
        te['tt_lag1'] = 0.5 * te['ew'] + 0.5 * te['ma2_lag1']
        for c in ['const', 'ew', 'ma2', 'ma4', '0.5ma2', 'tt', 'tt_lag1']:
            te[c] = te[c].clip(-te['scale'], te['scale'])
        out.append(te)
    te = pd.concat(out, ignore_index=True).merge(ROWS, on=MK, how='inner')
    BL[mode] = te
    print(f"\n===== B. ILI simple baselines, {mode} ({te['season'].nunique()} test seasons): WIS improvement % vs CW =====")
    if mode == 'forward':
        fb = blend[blend['season'] != SEASONS[0]]
        print(line('(reference) manuscript LOSO blend, same rows', score(fb, 'blend_correction')))
    for c, lab in [('const', 'constant bias per horizon'), ('ma2', 'two-week moving-average shift'), ('0.5ma2', 'half of the two-week moving average'), ('ma4', 'four-week moving average'),
                   ('ew', 'epiweek lookup alone'), ('tt', 'fixed two-term shift'), ('tt_lag1', 'fixed two-term, one more week of lag')]:
        m = score(te, c)
        print(line(lab, m))
        for h in range(4):
            res.append({'mode': mode, 'method': lab, 'horizon': h, 'regional': C.by_h(m, reg(m))[h], 'national': C.by_h(m, natl(m))[h]})
pd.DataFrame(res).to_csv(os.path.join(C.OUT, 'ili_baselines.csv'), index=False)


# ------------------------------------------------------------------ C. block bootstrap
def boot(m, mask, B=2000, L=4):
    d = m[mask]
    w = d.groupby(['season', 'model_week'])[['wis_o', 'wis_c']].sum().reset_index()
    seas = [g.sort_values('model_week')[['wis_o', 'wis_c']].values for _, g in w.groupby('season')]
    vals = np.empty(B)
    for b in range(B):
        so = sc = 0.0
        for a in seas:
            n = len(a)
            st = rng.integers(0, n, size=int(np.ceil(n / L)))
            idx = ((st[:, None] + np.arange(L)) % n).ravel()[:n]
            so += a[idx, 0].sum(); sc += a[idx, 1].sum()
        vals[b] = (1 - sc / so) * 100
    p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return np.percentile(vals, [2.5, 97.5]), min(1.0, p)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


print("\n===== C. ILI block bootstrap (4-week blocks): improvement [95% CI], two-sided p (Holm across horizons) =====")
brow = []
for lab, m in [('STS blend, LOSO', mb), ('fixed two-term, LOSO', score(BL['loso'], 'tt')), ('fixed two-term, forward', score(BL['forward'], 'tt'))]:
    for scope, sf in [('Regional', reg), ('National', natl)]:
        ci, ps = zip(*[boot(m, sf(m) & (m['horizon'] == h)) for h in range(4)])
        ph = holm(np.array(ps))
        est = C.by_h(m, sf(m))
        print(f"  {lab:24s} {scope:9s} " + ' | '.join(f"h{h} {est[h]:5.1f} [{ci[h][0]:5.1f},{ci[h][1]:5.1f}] p={ps[h]:.3f} ({ph[h]:.3f})" for h in range(4)))
        for h in range(4):
            brow.append({'method': lab, 'scope': scope, 'horizon': h, 'imp': est[h], 'lo': ci[h][0], 'hi': ci[h][1], 'p': ps[h], 'p_holm': ph[h]})
pd.DataFrame(brow).to_csv(os.path.join(C.OUT, 'ili_bootstrap.csv'), index=False)

# ------------------------------------------------------------------ D. decomposition and coverage
print("\n===== D. ILI WIS decomposition (mean per row) and coverage, manuscript blend: CW -> corrected =====")
for scope, sf in [('Regional', reg), ('National', natl)]:
    for h in range(4):
        d = mb[sf(mb) & (mb['horizon'] == h)]
        print(f"  {scope:9s} h{h}: dispersion {d['disp_o'].mean():.3f}->{d['disp_c'].mean():.3f} | under {d['under_o'].mean():.3f}->{d['under_c'].mean():.3f} | over {d['over_o'].mean():.3f}->{d['over_c'].mean():.3f} | "
              f"cov50 {100 * d['cov50_o'].mean():.0f}->{100 * d['cov50_c'].mean():.0f} cov80 {100 * d['cov80_o'].mean():.0f}->{100 * d['cov80_c'].mean():.0f} cov95 {100 * d['cov95_o'].mean():.0f}->{100 * d['cov95_c'].mean():.0f}")

# ------------------------------------------------------------------ E. shared-error statistics of the 21 models
models = [c[:-4] for c in prep.columns if c.endswith('_rel')]
print(f"\n===== E. ILI shared-error statistics, {len(models)} component models (signed errors, complete cases, 11 locations) =====")
srow = []
for h in range(4):
    X = prep[prep['horizon'] == h][[m + '_rel' for m in models]].dropna()
    X = X.loc[:, X.std() > 0].values
    M = X.shape[1]
    Cm = np.corrcoef(X, rowvar=False)
    pr = Cm[np.triu_indices(M, 1)]
    lam = np.sort(np.linalg.eigvalsh(Cm))[::-1]
    kept = X.mean(axis=1).var() / X.var(axis=0).mean()
    sg = np.sign(X)
    un = ((sg > 0).all(axis=1) | (sg < 0).all(axis=1)).mean()
    print(f"  h{h}: n={len(X)}, models {M}; pairwise rho mean {pr.mean():.2f} (range {pr.min():.2f}..{pr.max():.2f}); PC1 {100 * lam[0] / M:.0f}%; variance kept by averaging {kept:.2f} (independent {1 / M:.2f}); unanimous sign {100 * un:.0f}%")
    srow.append({'horizon': h, 'n': len(X), 'M': M, 'rho_mean': pr.mean(), 'rho_min': pr.min(), 'rho_max': pr.max(), 'pc1': lam[0] / M, 'kept': kept, 'unanimous': un})
pd.DataFrame(srow).to_csv(os.path.join(C.OUT, 'ili_shared_error.csv'), index=False)

# ------------------------------------------------------------------ F. per season and holiday weeks
print("\n===== F. ILI per season (pooled over 11 locations), WIS improvement %: manuscript blend | fixed two-term (LOSO) =====")
mt = score(BL['loso'], 'tt')
for se in SEASONS:
    print(f"  {se}: blend {C.fmt(C.by_h(mb, mb['season'] == se))} | two-term {C.fmt(C.by_h(mt, mt['season'] == se))}")
mb2 = mb.merge(ens[MK + ['epiweek']], on=MK, how='left')
hol = mb2['epiweek'].isin([51, 52, 53, 1])
print(f"  holiday target weeks (EW51-EW01): {100 * hol.mean():.0f}% of rows; blend improvement on holiday weeks {C.fmt(C.by_h(mb2, hol))}, on the other weeks {C.fmt(C.by_h(mb2, ~hol))}")
