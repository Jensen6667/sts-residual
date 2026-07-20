"""Shared config for all scripts."""
import os

# Paths default to this repo; override with the env vars below if your data
# live elsewhere (see data/README.md).
BASE = os.environ.get(
    "STS_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
DATA_DIR = os.environ.get("STS_DATA_DIR", os.path.join(BASE, "data"))
RAW_OUT = os.environ.get("STS_RAW_OUT", os.path.join(DATA_DIR, "raw_out"))
TARGET_FILE = os.environ.get(
    "STS_TARGET_FILE", os.path.join(DATA_DIR, "target-hospital-admissions.csv"))
CLUSTER_DIR = os.path.join(BASE, "output", "cluster")
UMAP_DIR = os.path.join(BASE, "output", "umap")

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

HORIZONS = [0, 1, 2, 3]
K_RANGE = [2, 3, 4, 5]

# ====================================================================
# Normalization scale  S_{l,s}
# --------------------------------------------------------------------
# Controlled by env var STS_SCALE_MODE (default 'pop' = paper behavior, leak-free):
#   'pop'  : state population / 1e5  (exogenous, zero leak; PAPER DEFAULT).
#   'full' : per-(location, season) full-season mean of target_value
#            (LEAKY retrospective scale; removed in the revision -- NOT the
#            paper scale. Kept only for comparison; do not use for paper numbers).
#   'cum'  : cumulative mean of observed target up to reference_date-1
#            (real-time-safe; exploratory, non-paper).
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


def assign_scale(ens):
    """Set ens['scale'] according to env var STS_SCALE_MODE. Returns ens."""
    mode = os.environ.get('STS_SCALE_MODE', 'pop')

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

    else:
        raise ValueError(f"Unknown STS_SCALE_MODE: {mode}")

    return ens
