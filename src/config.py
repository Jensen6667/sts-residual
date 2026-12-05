"""Shared config for all scripts."""
import os

# Third-party inputs are looked for under <repository>/data, where fetch_inputs.sh puts them at the versions listed in
# SNAPSHOTS.md (see also data/README.md); every location can be overridden with the environment variable named on its
# line. Tables built by the scripts and all results live next to the scripts: src/data, src/correction, src/old_flusight,
# src/report.
_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("STS_BASE", os.path.dirname(_HERE))  # repository root
HUB_CLONE = os.environ.get("STS_HUB_CLONE", os.path.join(BASE, "data", "FluSight-forecast-hub"))      # git checkout of the hub at the pinned commit
RAW_OUT = os.environ.get("STS_RAW_OUT", os.path.join(HUB_CLONE, "model-output"))  # <model>/<date>-<model>.csv
TARGET_FILE = os.environ.get("STS_TARGET_FILE", os.path.join(BASE, "data", "target-hospital-admissions.csv"))
HUB_LIVE = os.environ.get("STS_HUB_LIVE", os.path.join(BASE, "data", "hub_2026-27"))                  # hub files of the 2026-27 season (prospective record)
HUB1_CLONE = os.environ.get("STS_HUB1_CLONE", os.path.join(BASE, "data", "Flusight-forecast-data"))  # first hub: 2021-22, 2022-23
ILI_ARCHIVE = os.environ.get("STS_ILI_ARCHIVE", os.path.join(BASE, "data", "cdc-flusight-ensemble"))  # FluSight Network archive
DATA_DIR = os.environ.get("STS_DATA_DIR", os.path.join(_HERE, "data"))  # built tables; relative to this file
CLUSTER_DIR = os.path.join(_HERE, "cluster")
UMAP_DIR = os.path.join(_HERE, "umap")

MODELS = [
    "CEPH-Rtrend_fluH",
    "CMU-TimeSeries",
    "CU-ensemble",
    "FluSight-baseline",
    "FluSight-ensemble",
    "FluSight-lop_norm",
    "MIGHTE-Nsemble",
    "PSI-PROF",
    "SigSci-TSENS",
    "UM-DeepOutbreak",
    "UMass-flusion",
    "UVAFluX-Ensemble",
]

# Revision (R2#5): the training target / base ensemble can be restricted to the nine team models,
# excluding the hub aggregates (FluSight-ensemble, FluSight-lop_norm) and the persistence baseline.
#   STS_TARGET_POOL=team9 (default, the paper)  |  all12 (first version of the manuscript; control of Table S13)
TARGET_POOL = os.environ.get("STS_TARGET_POOL", "team9")
_NON_TEAM = {"FluSight-ensemble", "FluSight-lop_norm", "FluSight-baseline"}
TARGET_MODELS = [m for m in MODELS if m not in _NON_TEAM] if TARGET_POOL == "team9" else list(MODELS)

# ---- Revision batch 3 (2026-11-11) switches; the defaults reproduce the 2026-11-03 runs exactly ----
#   STS_BASE_MODEL=<model>  base / training target = that single finished forecast (own-residual fit, R1#1);
#                           the residual features stay the nine team models
#   STS_DROP_MODEL=<model>  leave-team-out (R2#14): the model is removed from the base mean AND from the residual features
#   STS_EXTRA_LAG=<k>       every "recent" input is shifted back k more weeks (R2#9 reporting-delay sensitivity)
#   STS_EXTRA_FEATS=a,b,..  static state features appended to every window row of the LSTM / GAT inputs (static_feats below)
#   STS_CORR_DIR=<dir>      output / intermediate directory of the chain (default <here>/correction), so that
#                           variants can run concurrently without overwriting the files of another run
BASE_MODEL = os.environ.get("STS_BASE_MODEL", "")
DROP_MODEL = os.environ.get("STS_DROP_MODEL", "")
_TEAM = [m for m in MODELS if m not in _NON_TEAM]
if BASE_MODEL:
    BASE_MODELS = [BASE_MODEL]
    FEATURE_MODELS = list(_TEAM)
elif DROP_MODEL:
    BASE_MODELS = [m for m in TARGET_MODELS if m != DROP_MODEL]
    FEATURE_MODELS = [m for m in BASE_MODELS if m != "FluSight-ensemble"]
else:
    BASE_MODELS = list(TARGET_MODELS)
    FEATURE_MODELS = [m for m in TARGET_MODELS if m != "FluSight-ensemble"]
EXTRA_LAG = int(os.environ.get("STS_EXTRA_LAG", "0"))
EXTRA_FEATS = [f for f in os.environ.get("STS_EXTRA_FEATS", "").split(",") if f]
CORR_DIR = os.environ.get("STS_CORR_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "correction")
TRUTH_WEEKLY = os.path.join(DATA_DIR, "truth_weekly.csv")   # date, location, value (final truth, all weeks)
#   STS_SPACE=rel (default; the paper: additive correction per unit scale) | log (multiplicative: medians and targets
#   are replaced by their log1p, so the chain learns c = log1p(y) - log1p(f) and the correction is applied as
#   q -> expm1(log1p(q) + c)); use with STS_SCALE_MODE=const STS_SCALE_CONST=<bound of |c|, e.g. 0.7>
SPACE = os.environ.get("STS_SPACE", "rel")


def to_space(df):
    if SPACE == "log":
        import numpy as np
        df = df.copy()
        df["forecast_median"] = np.log1p(df["forecast_median"].clip(lower=0))
        df["target_value"] = np.log1p(df["target_value"].clip(lower=0))
        df["error"] = df["forecast_median"] - df["target_value"]
    return df


def static_feats(df, ens, names=None):
    """State features known when the forecast for reference date T is issued: truth through the week ending T-7d
    (minus STS_EXTRA_LAG weeks) and the forecasts issued at T. One row per (location, reference_date, horizon);
    NaN -> 0, clipped to [-3, 3]. Returns None when no feature is requested.
      lvl  log1p(last observed admissions per unit scale)
      gr1  log1p(y[T-1]) - log1p(y[T-2])        gr2  log1p(y[T-1]) - log1p(y[T-3])
      nat  the US value of gr2 (same for every location)
      fcg  log1p(base median at (T, h)) - log1p(y[T-1])            growth implied by the forecast
      spr  SD across the feature models of log1p(median) at (T, h)  model disagreement
      rev  log1p(base median (T, h)) - log1p(base median (T-1, h+1)) revision of the forecast for the same target week"""
    import numpy as np
    import pandas as pd
    names = EXTRA_FEATS if names is None else names
    if not names:
        return None
    tw = pd.read_csv(TRUTH_WEEKLY, dtype={'location': str})
    tw['date'] = pd.to_datetime(tw['date'])
    y = tw.drop_duplicates(['location', 'date']).set_index(['location', 'date'])['value'].astype(float)
    e = ens[ens['horizon'].isin([0, 1, 2, 3])][['location', 'reference_date', 'horizon', 'ensemble_mean', 'scale']].copy()
    e['location'] = e['location'].astype(str)
    e = e.reset_index(drop=True)

    def obs(k):
        idx = pd.MultiIndex.from_arrays([e['location'].values, (e['reference_date'] - pd.Timedelta(weeks=k + EXTRA_LAG)).values])
        return pd.Series(y.reindex(idx).values, index=e.index)

    y1, y2, y3 = obs(1), obs(2), obs(3)
    l1 = np.log1p(y1.clip(lower=0))
    logsp = SPACE == 'log'                      # in log space the medians are already log1p values
    lm_e = e['ensemble_mean'] if logsp else np.log1p(e['ensemble_mean'].clip(lower=0))
    popscale = e['location'].map(lambda l: STATE_POP.get(l, np.nan) / 1e5)
    e['lvl'] = np.log1p((y1 / popscale).clip(lower=0))
    e['gr1'] = l1 - np.log1p(y2.clip(lower=0))
    e['gr2'] = l1 - np.log1p(y3.clip(lower=0))
    e['fcg'] = lm_e - l1
    us = e[e['location'] == 'US'].drop_duplicates('reference_date')[['reference_date', 'gr2']].rename(columns={'gr2': 'nat'})
    e = e.merge(us, on='reference_date', how='left')
    d = df[df['model'].isin(FEATURE_MODELS) & df['horizon'].isin([0, 1, 2, 3])][['location', 'reference_date', 'horizon', 'forecast_median']].copy()
    d['location'] = d['location'].astype(str)
    d['lm'] = d['forecast_median'] if logsp else np.log1p(d['forecast_median'].clip(lower=0))
    spr = d.groupby(['location', 'reference_date', 'horizon'])['lm'].std().rename('spr').reset_index()
    e = e.merge(spr, on=['location', 'reference_date', 'horizon'], how='left')
    prev = e[['location', 'reference_date', 'horizon', 'ensemble_mean']].copy()
    prev['reference_date'] = prev['reference_date'] + pd.Timedelta(weeks=1)
    prev['horizon'] = prev['horizon'] - 1
    e = e.merge(prev.rename(columns={'ensemble_mean': 'prev_mean'}), on=['location', 'reference_date', 'horizon'], how='left')
    e['rev'] = lm_e - (e['prev_mean'] if logsp else np.log1p(e['prev_mean'].clip(lower=0)))
    for c in names:
        assert c in e.columns, f"unknown STS_EXTRA_FEATS entry {c}"
        e[c] = e[c].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3, 3)
    return e[['location', 'reference_date', 'horizon'] + list(names)]


#   STS_TIME_KEY=epiweek (default; the paper) | onset: the 'epiweek' column (key of the Seasonal lookup, argument of the sin/cos
#   time features) is replaced by the position of the target week relative to the season's national onset = the first week whose
#   national admissions reached STS_ONSET_THETA per 100k, as known when the forecast is issued (last observed week = reference
#   week - 1); -1 before the onset; capped at 30.
#   STS_DATA_FILE=<parquet in data/> alternative forecast table (default all_forecasts_with_errors.parquet);
#   STS_POOL_MODELS=a,b,c replaces the team pool (base mean and residual features), e.g. the models present in four seasons.
TIME_KEY = os.environ.get("STS_TIME_KEY", "epiweek")
ONSET_THETA = float(os.environ.get("STS_ONSET_THETA", "1.0"))
DATA_FILE = os.environ.get("STS_DATA_FILE", "all_forecasts_with_errors.parquet")
_POOL = [m for m in os.environ.get("STS_POOL_MODELS", "").split(",") if m]
if _POOL:
    BASE_MODELS = [m for m in _POOL if m != DROP_MODEL] if not BASE_MODEL else [BASE_MODEL]
    FEATURE_MODELS = [m for m in _POOL if m != DROP_MODEL]


def time_key(df):
    if TIME_KEY != "onset":
        return df
    import numpy as np
    import pandas as pd
    tw = pd.read_csv(TRUTH_WEEKLY, dtype={'location': str})
    tw['date'] = pd.to_datetime(tw['date'])
    us = tw[tw['location'] == 'US'].sort_values('date')
    rate = us['value'] / (STATE_POP['US'] / 1e5)
    onset = {}
    for se in df['season'].unique():
        y0 = int(str(se)[:4])
        s = us[(us['date'] >= pd.Timestamp(f'{y0}-08-01')) & (us['date'] < pd.Timestamp(f'{y0 + 1}-08-01')) & (rate >= ONSET_THETA)]
        onset[se] = s['date'].iloc[0] if len(s) else pd.NaT
    od = pd.to_datetime(df['season'].map(onset))
    last_obs = df['reference_date'] - pd.Timedelta(days=7 * (1 + EXTRA_LAG))
    k = (last_obs - od).dt.days // 7
    started = (od.notna() & (last_obs >= od)).values
    key = np.where(started, np.minimum(k.fillna(0).values + df['horizon'].values, 30), -1)
    df = df.copy()
    df['epiweek'] = key.astype(int)
    print(f"  [time key] onset-aligned (theta {ONSET_THETA}): " + ', '.join(f"{s}: {str(d)[:10]}" for s, d in sorted(onset.items())))
    return df


#   STS_TRAIN_SIZE=large | medlarge: train the LSTM on, and restrict the GAT loss to, the large (or medium + large) jurisdictions
#   (population terciles of the 52 sub-national locations: 18 small / 17 medium / 17 large) plus the US. Predictions are still
#   produced for every location. Default: all locations (the paper).
TRAIN_SIZE = os.environ.get("STS_TRAIN_SIZE", "")


def train_locs():
    if not TRAIN_SIZE:
        return None
    assert TRAIN_SIZE in ("large", "medlarge"), TRAIN_SIZE
    order = sorted([l for l in STATE_POP if l != 'US'], key=lambda l: STATE_POP[l])
    return set(order[35:] if TRAIN_SIZE == "large" else order[18:]) | {'US'}


HORIZONS = [0, 1, 2, 3]
K_RANGE = [2, 3, 4, 5]

# ====================================================================
# Normalization scale  S_{l,s}
# --------------------------------------------------------------------
# Controlled by env var STS_SCALE_MODE (default 'pop' = the paper):
#   'full' : per-(location, season) full-season mean of target_value
#            (first version of the manuscript; uses the whole season, so not
#            available in real time. Kept for comparison only).
#   'cum'  : cumulative mean of observed target up to reference_date-1
#            (real-time-safe; first-week warm-start = per-location
#            climatological mean).
#   'pop'  : state population / 1e5  (exogenous; the paper).
# assign_scale(ens) sets ens['scale'] in place and returns ens.  It
# expects columns: location, season, target_value, and -- for 'cum' --
# reference_date and horizon.
# ====================================================================

# 2023 US Census state population estimates (FIPS-keyed); US = national.
STATE_POP = {
    '01':5108468,'02':733406,'04':7431344,'05':3067732,'06':38965193,
    '08':5877610,'09':3617176,'10':1031890,'11':678972,'12':22610726,
    '13':11029227,'15':1435138,'16':1964726,'17':12549689,'18':6862199,
    '19':3207004,'20':2940546,'21':4526154,'22':4573749,'23':1395722,
    '24':6180253,'25':7001399,'26':10037261,'27':5737915,'28':2939690,
    '29':6196156,'30':1132812,'31':1978379,'32':3194176,'33':1402054,
    '34':9290841,'35':2114371,'36':19571216,'37':10835491,'38':783926,
    '39':11785935,'40':4053824,'41':4233358,'42':12961683,'44':1095962,
    '45':5373555,'46':919318,'47':7126489,'48':30503301,'49':3417734,
    '50':647464,'51':8715698,'53':7812880,'54':1770071,'55':5910955,
    '56':584057,'72':3205691,'US':334914895,
}


def _recent_scale(ens, window=4):
    """Trailing mean of the last `window` observed h=0 targets, up to
    reference_date-1. Leak-free, magnitude-tracking; warm-start = per-location
    climatological (training-pooled) mean."""
    h0 = ens[ens['horizon'] == 0][
        ['location', 'season', 'reference_date', 'target_value']].copy()
    h0 = h0.sort_values(['location', 'season', 'reference_date'])
    h0['rec'] = (h0.groupby(['location', 'season'])['target_value']
                   .apply(lambda s: s.rolling(window, min_periods=1).mean().shift(1))
                   .reset_index(level=[0, 1], drop=True))
    clim = ens.groupby('location')['target_value'].mean().clip(lower=1)
    h0['rec'] = h0['rec'].fillna(h0['location'].map(clim)).clip(lower=1)
    lookup = h0.set_index(['location', 'season', 'reference_date'])['rec'].to_dict()
    return ens.apply(lambda r: lookup.get((r['location'], r['season'], r['reference_date']),
                                          clim.get(r['location'], 1)), axis=1)


def intensity_feats(ens):
    """Leak-free real-time 'intensity' features keyed [location, season,
    reference_date], for feeding the deep branches so they can gauge how big/fast
    the current outbreak is WITHOUT relying on a magnitude-tracking scale:
      f_level  = log(recent 4-wk observed level / per-location climatology)
      f_growth = log(recent 2-wk level / that level 2 weeks earlier)
    Both use only observed h=0 targets up to reference_date-1 (shift(1))."""
    import numpy as np
    h0 = ens[ens['horizon'] == 0][
        ['location', 'season', 'reference_date', 'target_value']].copy()
    h0 = h0.sort_values(['location', 'season', 'reference_date'])
    grp = h0.groupby(['location', 'season'])['target_value']
    r4 = grp.apply(lambda s: s.rolling(4, min_periods=1).mean().shift(1)).reset_index(level=[0, 1], drop=True)
    r2 = grp.apply(lambda s: s.rolling(2, min_periods=1).mean().shift(1)).reset_index(level=[0, 1], drop=True)
    r2l = grp.apply(lambda s: s.rolling(2, min_periods=1).mean().shift(3)).reset_index(level=[0, 1], drop=True)
    clim = ens.groupby('location')['target_value'].mean().clip(lower=1)
    cl = h0['location'].map(clim)
    h0['r4'] = r4.fillna(cl).clip(lower=1)
    h0['r2'] = r2.fillna(cl).clip(lower=1)
    h0['r2l'] = r2l.fillna(h0['r2']).clip(lower=1)
    h0['f_level'] = np.log(h0['r4'] / cl)
    h0['f_growth'] = np.log(h0['r2'] / h0['r2l'])
    return h0[['location', 'season', 'reference_date', 'f_level', 'f_growth']]


def assign_scale(ens):
    """Set ens['scale'] according to env var STS_SCALE_MODE. Returns ens."""
    mode = os.environ.get('STS_SCALE_MODE', 'pop')

    if mode == 'const':   # constant scale: the per-branch safeguard then bounds |c| by STS_SCALE_CONST (log-space runs)
        ens['scale'] = float(os.environ.get('STS_SCALE_CONST', '1'))
        return ens

    if mode == 'full':
        lss = ens.groupby(['location', 'season'])['target_value'].mean().clip(lower=1)
        ens['scale'] = ens.apply(
            lambda r: lss.get((r['location'], r['season']), 1), axis=1)

    elif mode == 'cum':
        # Cumulative mean of h=0 observed target, up to reference_date-1.
        h0 = ens[ens['horizon'] == 0][
            ['location', 'season', 'reference_date', 'target_value']].copy()
        h0 = h0.sort_values(['location', 'season', 'reference_date'])
        h0['cum'] = (h0.groupby(['location', 'season'])['target_value']
                       .apply(lambda s: s.expanding(min_periods=1).mean().shift(1))
                       .reset_index(level=[0, 1], drop=True))
        clim = ens.groupby('location')['target_value'].mean().clip(lower=1)
        h0['cum'] = h0['cum'].fillna(h0['location'].map(clim)).clip(lower=1)
        lookup = h0.set_index(['location', 'season', 'reference_date'])['cum'].to_dict()
        ens['scale'] = ens.apply(
            lambda r: lookup.get((r['location'], r['season'], r['reference_date']),
                                 clim.get(r['location'], 1)), axis=1)

    elif mode == 'pop':
        ens['scale'] = ens['location'].map(
            lambda l: STATE_POP.get(l, 1e5) / 1e5).clip(lower=1e-6)

    elif mode == 'ens':
        # S = the ensemble's OWN point forecast for this (location, week, horizon).
        # Real-time-available (it is a forecast made at issue week t, not future
        # truth) and tracks the current outbreak magnitude -> leak-free proxy for
        # the oracle scale E[y]. Floored at 1 to avoid blow-up off-season.
        ens['scale'] = ens['ensemble_mean'].clip(lower=1.0)

    elif mode == 'recent':
        # S = trailing mean of the last 4 observed weekly targets (h=0), up to
        # reference_date-1. Leak-free, magnitude-tracking, more responsive than
        # 'cum' (which averages from season start).
        ens['scale'] = _recent_scale(ens)

    elif mode == 'ensadapt':
        # ens forecast scale for short horizons (h<=1, where the forecast is sharp
        # and the growth signal is what matters); population (stable, the only
        # leak-free scale that stays POSITIVE at h2/h3) for long horizons. Best-of-
        # both: magnitude-aware short, stable long.
        ym = ens['ensemble_mean'].clip(lower=1.0)
        pop = ens['location'].map(lambda l: STATE_POP.get(l, 1e5) / 1e5).clip(lower=1e-6)
        ens['scale'] = ym.where(ens['horizon'] <= 1, pop)

    elif mode == 'ensmax':
        # S = max(ensemble forecast, trailing-recent observed). Uses the forecast
        # magnitude but never lets S fall below the recent observed level -> floors
        # the off-season / long-horizon tail that destabilised plain 'ens'.
        ens['_ym'] = ens['ensemble_mean'].clip(lower=1.0)
        ens['_rec'] = _recent_scale(ens)
        ens['scale'] = ens[['_ym', '_rec']].max(axis=1)
        ens.drop(columns=['_ym', '_rec'], inplace=True)

    else:
        raise ValueError(f"Unknown STS_SCALE_MODE: {mode}")

    return ens
