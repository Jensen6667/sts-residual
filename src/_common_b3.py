# -*- coding: utf-8 -*-
"""Shared helpers for the revision batch-3 analyses (2026-11-11). Read-only on the stored runs.
Paper conventions: scale S_l = population / 1e5 (STS_SCALE_MODE=pop), training target = mean of the nine team models
(STS_TARGET_POOL=team9), corrections applied to the FluSight-ensemble quantiles (shift, clip >= 0, monotone),
scopes Sub-national = 52 locations without US, National = US."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from epiweeks import Week

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.environ.setdefault('STS_SCALE_MODE', 'pop')
os.environ.setdefault('STS_TARGET_POOL', 'team9')
from config import MODELS, _NON_TEAM, DATA_DIR, STATE_POP, assign_scale  # noqa: E402
from _score_blend import wis_vec, QL, QCOLS, KEY, MED, PAIRS  # noqa: E402

TEAM9 = [m for m in MODELS if m not in _NON_TEAM]
FIG = os.path.join(BASE, 'report', 'figs_batch3')
OUT = os.path.join(BASE, 'report', 'batch3')
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
LOSO_FILES = sorted(glob.glob(os.path.join(BASE, 'correction', '_team9_gat1l_seed[0-4]', 'blend_3way_results_honest.csv')))
FWD_FILES = sorted(glob.glob(os.path.join(BASE, 'correction', '_team9_forward_gat1l_seed[0-4]', 'blend_3way_results_honest.csv')))
COMPS = ['hybrid_correction', 'lstm_correction', 'gat_correction']


def assign_season(d):
    if d.month >= 10:
        return f"{d.year}-{d.year + 1 - 2000:02d}"
    if d.month <= 5:
        return f"{d.year - 1}-{d.year - 2000:02d}"
    return f"{d.year}-{d.year - 2000:02d}"


_DF = None


def forecasts():
    """all_forecasts_with_errors.parquet with season / epiweek columns (all 12 models, horizons -1..3)."""
    global _DF
    if _DF is None:
        df = pd.read_parquet(os.path.join(DATA_DIR, 'all_forecasts_with_errors.parquet'))
        df['reference_date'] = pd.to_datetime(df['reference_date'])
        df['target_end_date'] = pd.to_datetime(df['target_end_date'])
        df['location'] = df['location'].astype(str).str.zfill(2)
        df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)
        df['season'] = df['reference_date'].apply(assign_season)
        _DF = df
    return _DF


def build_ens(base_models=None):
    """Base ensemble rows (mean of the medians of base_models; default the nine team models) with error / scale / rel_error."""
    df = forecasts()
    bm = TEAM9 if base_models is None else list(base_models)
    ens = df[df['model'].isin(bm) & df['horizon'].isin([0, 1, 2, 3])].groupby(['reference_date', 'horizon', 'location', 'season']).agg(
        ensemble_mean=('forecast_median', 'mean'), target_value=('target_value', 'first'), epiweek=('epiweek', 'first')).reset_index()
    ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
    ens = assign_scale(ens)
    ens['rel_error'] = ens['ensemble_error'] / ens['scale']
    return ens


def two_term(ens, mode='loso', lag=0, w_ew=0.5, w_ma=0.5, days=14, exclude_epiweeks=()):
    """Fixed two-term shift (R2#6): w_ew * epiweek lookup of the training seasons + w_ma * mean h0 error of the last
    `days` days (one-week reporting lag, + `lag` weeks), each clipped jointly to +-scale. Returns ens rows of the test
    seasons with columns ew, ma, tt (corrections in counts; add to the forecast)."""
    seasons = sorted(ens['season'].unique())
    h0 = ens[ens['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].sort_values(['location', 'reference_date'])
    parts = []
    for loc, g in h0.groupby('location'):
        s = g.set_index('reference_date').sort_index()['ensemble_error']
        parts.append(pd.DataFrame({'location': loc, 'reference_date': s.index, 'ma_err': s.rolling(f'{days}D', min_periods=1).mean().shift(1 + lag).values}))
    e = ens.merge(pd.concat(parts, ignore_index=True), on=['location', 'reference_date'], how='left')
    out = []
    for T in seasons:
        tr_s = [s for s in seasons if s != T] if mode == 'loso' else [s for s in seasons if s < T]
        if not tr_s:
            continue
        tr = e[e['season'].isin(tr_s)]
        te = e[e['season'] == T].copy()
        look = tr.groupby(['epiweek', 'horizon'])['rel_error'].mean()
        ewv = pd.Series(pd.MultiIndex.from_arrays([te['epiweek'], te['horizon']]).map(look), index=te.index).fillna(0)
        if exclude_epiweeks:
            ewv = ewv.where(~te['epiweek'].isin(list(exclude_epiweeks)), 0.0)
        te['ew'] = -ewv * te['scale']
        te['ma'] = -te['ma_err'].fillna(0)
        te['tt'] = (w_ew * te['ew'] + w_ma * te['ma']).clip(lower=-te['scale'], upper=te['scale'])
        out.append(te)
    return pd.concat(out, ignore_index=True)


_PMQ = None


def model_quantiles(model='FluSight-ensemble'):
    global _PMQ
    if _PMQ is None:
        p = pd.read_parquet(os.path.join(DATA_DIR, 'per_model_quantiles.parquet'))
        p['reference_date'] = pd.to_datetime(p['reference_date'])
        p['location'] = p['location'].astype(str).str.zfill(2)
        _PMQ = p
    q = _PMQ[_PMQ['model'] == model]
    return q[KEY + QCOLS].drop_duplicates(KEY)


def load_blend(path, clip=True):
    """Blend file with the per-branch safeguard re-applied (components clipped to +-scale, blend rebuilt from the weights)."""
    b = pd.read_csv(path, dtype={'location': str})
    b['reference_date'] = pd.to_datetime(b['reference_date'])
    b['location'] = b['location'].str.zfill(2)
    if clip:
        s = b['scale']
        for c in COMPS:
            b[c + '_raw'] = b[c]
            b[c] = b[c].clip(lower=-s, upper=s)
        b['blend_correction'] = b['w_hybrid'] * b['hybrid_correction'] + b['w_lstm'] * b['lstm_correction'] + b['w_gat'] * b['gat_correction']
    return b


def seed_mean(files, cols=('blend_correction', 'hybrid_correction', 'lstm_correction', 'gat_correction')):
    """Row-wise mean of the corrections over seed replicates (rows common to all seeds); also the seed SD of each column."""
    frames = [load_blend(f) for f in files]
    keys = KEY + ['season', 'ensemble_mean', 'target_value', 'epiweek', 'ensemble_error', 'scale', 'rel_error']
    base = frames[0][keys].copy()
    for c in cols:
        M = np.column_stack([fr.set_index(KEY)[c].reindex(pd.MultiIndex.from_frame(base[KEY])).values for fr in frames])
        base[c] = M.mean(axis=1)
        base[c + '_sd'] = M.std(axis=1, ddof=1) if M.shape[1] > 1 else 0.0
    return base.dropna(subset=list(cols)), frames


def apply_and_score(rows, col, model='FluSight-ensemble'):
    """rows: KEY + target_value + correction column -> per-row WIS / MAE / coverage of the model's quantiles before and
    after the shift (clip >= 0, monotone)."""
    m = rows.merge(model_quantiles(model), on=KEY, how='inner')
    Q = m[QCOLS].values.astype(float)
    y = m['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + m[col].values[:, None]).clip(min=0), axis=1)
    m = m.drop(columns=QCOLS)
    m['wis_o'], m['wis_c'] = wis_vec(Q, y), wis_vec(Qc, y)
    m['ae_o'], m['ae_c'] = np.abs(Q[:, MED] - y), np.abs(Qc[:, MED] - y)
    for name, lo, hi in [('cov50', 6, 16), ('cov80', 3, 19), ('cov95', 1, 21)]:
        m[name + '_o'] = ((Q[:, lo] <= y) & (y <= Q[:, hi])).astype(float)
        m[name + '_c'] = ((Qc[:, lo] <= y) & (y <= Qc[:, hi])).astype(float)
    return m


def imp(m, mask=None, o='wis_o', c='wis_c'):
    d = m if mask is None else m[mask]
    return (1 - d[c].sum() / d[o].sum()) * 100 if len(d) and d[o].sum() > 0 else np.nan


def by_h(m, mask=None, o='wis_o', c='wis_c'):
    return [imp(m, (m['horizon'] == h) if mask is None else (mask & (m['horizon'] == h)), o, c) for h in range(4)]


def fmt(v):
    return ' / '.join('  nan' if not np.isfinite(x) else f"{x:5.1f}" for x in v)


def sub(m):
    return m['location'] != 'US'


def nat(m):
    return m['location'] == 'US'
