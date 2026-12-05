# -*- coding: utf-8 -*-
"""Batch 3: statistical post-processing baselines and scale-and-shift variants (R2#6, R2#10, R2#19, R1#3).
All methods post-process the FluSight-ensemble quantiles, use the same folds (LOSO / forward) and are scored on the rows of the
STS blend. Outputs report/batch3/postproc_baselines.csv.
  tt_add      fixed two-term shift, additive per capita (reference; = the paper's simple baseline)
  tt_mult     fixed two-term shift in log space, applied multiplicatively (shift AND proportional width change)
  tt_add+k    additive two-term shift, then interval widths around the shifted median multiplied by k_h (k_h by nested fit)
  width_only  no shift, widths multiplied by k_h
  sts+k       STS blend (seed 0), widths multiplied by k_h fitted on the other folds' corrected rows (not nested: approximate)
  emos        Gaussian EMOS on the log1p scale: mu = a + b log1p(median), sigma^2 = c + d spread^2, minimum-CRPS fit per horizon
  emos+       EMOS with the lagged own residual (two-week mean h0 log error) and epiweek harmonics in the mean
  qreg        quantile regression of the log residual on [lagged residual, epiweek harmonics (2 pairs), spread], per quantile level
usage: python _b3_postproc.py"""
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import norm

import _common_b3 as C

warnings.filterwarnings('ignore')
Z = norm.ppf(C.QL)
KGRID = np.round(np.arange(0.6, 2.01, 0.05), 2)
ens = C.build_ens()
df = C.forecasts()
fe = C.model_quantiles('FluSight-ensemble')
SEASONS = sorted(ens['season'].unique())
LOG_CLIP = 0.7

# FluSight-ensemble rows with truth, epiweek, own lagged log residual and spread
F = ens[C.KEY + ['season', 'epiweek', 'target_value', 'scale']].merge(fe, on=C.KEY, how='inner')
Q0 = F[C.QCOLS].values.astype(float)
F['lm'] = np.log1p(np.maximum(Q0[:, C.MED], 0))
F['ly'] = np.log1p(F['target_value'].clip(lower=0))
F['spread'] = (np.log1p(np.maximum(Q0[:, 21], 0)) - np.log1p(np.maximum(Q0[:, 1], 0))) / 3.92
F['res'] = F['ly'] - F['lm']
h0 = F[F['horizon'] == 0][['location', 'reference_date', 'res']].sort_values(['location', 'reference_date'])
parts = []
for loc, g in h0.groupby('location'):
    s = g.set_index('reference_date').sort_index()['res']
    parts.append(pd.DataFrame({'location': loc, 'reference_date': s.index, 'lagres': s.rolling('14D', min_periods=1).mean().shift(1).values}))
F = F.merge(pd.concat(parts, ignore_index=True), on=['location', 'reference_date'], how='left')
F['lagres'] = F['lagres'].fillna(0)
for k in (1, 2):
    F[f'sin{k}'] = np.sin(2 * np.pi * k * F['epiweek'] / 52)
    F[f'cos{k}'] = np.cos(2 * np.pi * k * F['epiweek'] / 52)

# the nine-team mean residuals in log space (for the multiplicative two-term shift)
ens['need_log'] = np.log1p(ens['target_value'].clip(lower=0)) - np.log1p(ens['ensemble_mean'].clip(lower=0))
h0e = ens[ens['horizon'] == 0][['location', 'reference_date', 'need_log']].sort_values(['location', 'reference_date'])
parts = []
for loc, g in h0e.groupby('location'):
    s = g.set_index('reference_date').sort_index()['need_log']
    parts.append(pd.DataFrame({'location': loc, 'reference_date': s.index, 'ma_log': s.rolling('14D', min_periods=1).mean().shift(1).values}))
ens = ens.merge(pd.concat(parts, ignore_index=True), on=['location', 'reference_date'], how='left')
ens['ma_log'] = ens['ma_log'].fillna(0)


def crps_norm(mu, sig, y):
    z = (y - mu) / sig
    return sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def fit_emos(tr, cols):
    X = np.column_stack([np.ones(len(tr))] + [tr[c].values for c in cols])
    y, s2 = tr['ly'].values, tr['spread'].values ** 2
    p0 = np.zeros(X.shape[1] + 2)
    p0[1] = 1.0
    p0[-2], p0[-1] = np.log(0.05), np.log(1.0)

    def loss(p):
        mu = X @ p[:-2]
        sig = np.sqrt(np.exp(p[-2]) + np.exp(p[-1]) * s2)
        return crps_norm(mu, sig, y).mean()

    r = minimize(loss, p0, method='L-BFGS-B')
    return r.x


def pred_emos(te, cols, p):
    X = np.column_stack([np.ones(len(te))] + [te[c].values for c in cols])
    mu = X @ p[:-2]
    sig = np.sqrt(np.exp(p[-2]) + np.exp(p[-1]) * te['spread'].values ** 2)
    return np.maximum(np.expm1(mu[:, None] + sig[:, None] * Z[None, :]), 0)


def widen(Qc, k):
    med = Qc[:, [C.MED]]
    return np.maximum.accumulate(np.clip(med + k * (Qc - med), 0, None), axis=1)


def best_k(Qc, y, hz):
    """k per horizon minimising the mean WIS of the width-rescaled quantiles on the given rows."""
    out = {}
    for h in range(4):
        mk = hz == h
        if mk.sum() < 50:
            out[h] = 1.0
            continue
        w = [C.wis_vec(widen(Qc[mk], k), y[mk]).mean() for k in KGRID]
        out[h] = float(KGRID[int(np.argmin(w))])
    return out


def shift_add(Q, c):
    return np.maximum.accumulate(np.clip(Q + c[:, None], 0, None), axis=1)


def shift_mult(Q, c):
    return np.maximum.accumulate(np.clip(np.expm1(np.log1p(np.maximum(Q, 0)) + np.clip(c, -LOG_CLIP, LOG_CLIP)[:, None]), 0, None), axis=1)


def two_term_rows(lookup_seasons, target_rows, space):
    """Two-term correction (counts for 'add', log units for 'mult') for target_rows, lookup built from lookup_seasons."""
    src = ens[ens['season'].isin(lookup_seasons)]
    if space == 'add':
        look = src.groupby(['epiweek', 'horizon'])['rel_error'].mean()
        ewv = -pd.Series(pd.MultiIndex.from_arrays([target_rows['epiweek'], target_rows['horizon']]).map(look), index=target_rows.index).fillna(0) * target_rows['scale']
        return (0.5 * ewv + 0.5 * target_rows['tt_ma']).clip(lower=-target_rows['scale'], upper=target_rows['scale']).values
    look = src.groupby(['epiweek', 'horizon'])['need_log'].mean()
    ewv = pd.Series(pd.MultiIndex.from_arrays([target_rows['epiweek'], target_rows['horizon']]).map(look), index=target_rows.index).fillna(0)
    return (0.5 * ewv + 0.5 * target_rows['ma_log']).values


tt0 = C.two_term(ens, 'loso')[C.KEY + ['ma']].rename(columns={'ma': 'tt_ma'})       # 'ma' = minus the 2-week mean h0 error (counts)
ens = ens.merge(tt0, on=C.KEY, how='left')
G = ens[C.KEY + ['season', 'epiweek', 'target_value', 'scale', 'tt_ma', 'ma_log']].merge(fe, on=C.KEY, how='inner')

res = []
for mode, files in [('loso', C.LOSO_FILES), ('forward', C.FWD_FILES)]:
    blend0 = C.load_blend(files[0])
    rows = blend0[C.KEY]
    OUTQ = {}
    kinfo = {}
    for T in SEASONS:
        tr_s = [s for s in SEASONS if s != T] if mode == 'loso' else [s for s in SEASONS if s < T]
        if not tr_s:
            continue
        te = G[G['season'] == T].merge(rows, on=C.KEY, how='inner').reset_index(drop=True)
        Qte, yte, hte = te[C.QCOLS].values.astype(float), te['target_value'].values.astype(float), te['horizon'].values
        # ---- two-term shifts on the test season
        c_add, c_mult = two_term_rows(tr_s, te, 'add'), two_term_rows(tr_s, te, 'mult')
        # ---- nested corrected training rows for the width factors
        nest = []
        if len(tr_s) > 1:
            for V in tr_s:
                v = G[G['season'] == V].reset_index(drop=True)
                nest.append((v, two_term_rows([s for s in tr_s if s != V], v, 'add')))
        else:   # one training season: lookups from one half of the locations, applied to the other half
            v = G[G['season'] == tr_s[0]].reset_index(drop=True)
            locs = sorted(v['location'].unique())
            for a, b in ((locs[0::2], locs[1::2]), (locs[1::2], locs[0::2])):
                vb = v[v['location'].isin(b)].reset_index(drop=True)
                src = ens[(ens['season'] == tr_s[0]) & ens['location'].isin(a)]
                look = src.groupby(['epiweek', 'horizon'])['rel_error'].mean()
                ewv = -pd.Series(pd.MultiIndex.from_arrays([vb['epiweek'], vb['horizon']]).map(look), index=vb.index).fillna(0) * vb['scale']
                nest.append((vb, (0.5 * ewv + 0.5 * vb['tt_ma']).clip(lower=-vb['scale'], upper=vb['scale']).values))
        Qn = np.vstack([shift_add(v[C.QCOLS].values.astype(float), c) for v, c in nest])
        Q0n = np.vstack([v[C.QCOLS].values.astype(float) for v, c in nest])
        yn = np.concatenate([v['target_value'].values.astype(float) for v, c in nest])
        hn = np.concatenate([v['horizon'].values for v, c in nest])
        k_tt, k_raw = best_k(Qn, yn, hn), best_k(Q0n, yn, hn)
        # STS blend (seed 0) + width factor from the other folds' corrected rows (approximate)
        bt = blend0[blend0['season'] == T].merge(fe, on=C.KEY, how='inner')
        bo = blend0[(blend0['season'] != T)].merge(fe, on=C.KEY, how='inner')
        if len(bo):
            k_sts = best_k(shift_add(bo[C.QCOLS].values.astype(float), bo['blend_correction'].values), bo['target_value'].values.astype(float), bo['horizon'].values)
        else:
            k_sts = k_tt
        kinfo[T] = (k_tt, k_raw, k_sts)
        Qa = shift_add(Qte, c_add)
        put = {'tt_add': Qa, 'tt_mult': shift_mult(Qte, c_mult), 'tt_add+k': np.vstack([widen(Qa[hte == h], k_tt[h]) for h in range(4)]),
               'width_only': np.vstack([widen(Qte[hte == h], k_raw[h]) for h in range(4)])}
        order = np.concatenate([np.where(hte == h)[0] for h in range(4)])
        for kname in ('tt_add+k', 'width_only'):
            tmp = np.empty_like(put[kname])
            tmp[order] = put[kname]
            put[kname] = tmp
        # ---- EMOS / quantile regression on the FluSight-ensemble's own residuals
        ftr = F[F['season'].isin(tr_s)]
        fte = F[F['season'] == T].merge(rows, on=C.KEY, how='inner').reset_index(drop=True)
        assert (fte[C.KEY].values == te[C.KEY].values).all()
        Qe, Qe2, Qq = np.zeros_like(Qte), np.zeros_like(Qte), np.zeros_like(Qte)
        qcols = ['lagres', 'sin1', 'cos1', 'sin2', 'cos2', 'spread']
        for h in range(4):
            a, b = ftr[ftr['horizon'] == h], (fte['horizon'] == h).values
            Qe[b] = pred_emos(fte[b], ['lm'], fit_emos(a, ['lm']))
            cols2 = ['lm', 'lagres', 'sin1', 'cos1']
            Qe2[b] = pred_emos(fte[b], cols2, fit_emos(a, cols2))
            Xa, Xb = sm.add_constant(a[qcols].values, has_constant='add'), sm.add_constant(fte.loc[b, qcols].values, has_constant='add')
            mdl = sm.QuantReg(a['res'].values, Xa)
            pr = np.column_stack([Xb @ mdl.fit(q=float(t), max_iter=2000).params for t in C.QL])
            Qq[b] = np.maximum(np.expm1(fte.loc[b, 'lm'].values[:, None] + np.sort(pr, axis=1)), 0)
        put.update({'emos': np.maximum.accumulate(Qe, axis=1), 'emos+': np.maximum.accumulate(Qe2, axis=1), 'qreg': np.maximum.accumulate(Qq, axis=1)})
        bk = bt.set_index(C.KEY).reindex(pd.MultiIndex.from_frame(te[C.KEY]))
        Qs = shift_add(Qte, bk['blend_correction'].values)
        put['sts'] = Qs
        tmp = np.empty_like(Qs)
        for h in range(4):
            tmp[hte == h] = widen(Qs[hte == h], k_sts[h])
        put['sts+k'] = tmp
        put['FluSight-ensemble'] = Qte
        for kname, Qv in put.items():
            OUTQ.setdefault(kname, []).append((te[C.KEY + ['season']], Qv, yte))
    print(f"\n===== {mode}: WIS improvement % vs FluSight-ensemble h0/h1/h2/h3 | coverage of the 50 / 95 % intervals (Sub-national) =====")
    print('  width factors k_h (two-term / uncorrected / STS): ' + ' ; '.join(f"{T}: {list(k[0].values())} / {list(k[1].values())} / {list(k[2].values())}" for T, k in kinfo.items()))
    base = OUTQ['FluSight-ensemble']
    wb = np.concatenate([C.wis_vec(Qv, y) for _, Qv, y in base])
    meta = pd.concat([m for m, _, _ in base], ignore_index=True)
    for kname in ['FluSight-ensemble', 'sts', 'sts+k', 'tt_add', 'tt_add+k', 'tt_mult', 'width_only', 'emos', 'emos+', 'qreg']:
        Qv = np.vstack([q for _, q, _ in OUTQ[kname]])
        y = np.concatenate([yy for _, _, yy in OUTQ[kname]])
        w = C.wis_vec(Qv, y)
        m = meta.assign(wis_o=wb, wis_c=w, c50=((Qv[:, 6] <= y) & (y <= Qv[:, 16])).astype(float), c95=((Qv[:, 1] <= y) & (y <= Qv[:, 21])).astype(float),
                        ae_o=0.0, ae_c=np.abs(Qv[:, C.MED] - y))
        s, n = C.by_h(m, C.sub(m)), C.by_h(m, C.nat(m))
        c50 = [100 * m[C.sub(m) & (m['horizon'] == h)]['c50'].mean() for h in range(4)]
        c95 = [100 * m[C.sub(m) & (m['horizon'] == h)]['c95'].mean() for h in range(4)]
        n95 = [100 * m[C.nat(m) & (m['horizon'] == h)]['c95'].mean() for h in range(4)]
        print(f"  {kname:18s} Sub {C.fmt(s)} | Nat {C.fmt(n)} | Sub cov50 {C.fmt(c50)} | Sub cov95 {C.fmt(c95)} | Nat cov95 {C.fmt(n95)}")
        for h in range(4):
            res.append({'mode': mode, 'method': kname, 'horizon': h, 'sub_wis_imp': s[h], 'nat_wis_imp': n[h], 'sub_cov50': c50[h], 'sub_cov95': c95[h], 'nat_cov95': n95[h]})
        if kname in ('tt_mult', 'emos+', 'qreg', 'tt_add+k'):
            for se in sorted(m['season'].unique()):
                print(f"      {se}: Sub {C.fmt(C.by_h(m, C.sub(m) & (m['season'] == se)))} | Nat {C.fmt(C.by_h(m, C.nat(m) & (m['season'] == se)))}")
pd.DataFrame(res).to_csv(os.path.join(C.OUT, 'postproc_baselines.csv'), index=False)
print('saved', os.path.join(C.OUT, 'postproc_baselines.csv'))
