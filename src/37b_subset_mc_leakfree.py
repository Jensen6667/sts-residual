# -*- coding: utf-8 -*-
"""
37_subset_mc.py

Subset Monte-Carlo experiment for robustness under model unavailability.

Design
------
- Each MC iteration samples N=5 models: FIXED (CMU-TimeSeries + UMass-flusion) + 3 random.
- Random 3 drawn from the remaining pool (excluding fixed and optionally FluSight family).
- For each (mc_iter, test_season), we STRICTLY RETRAIN Hybrid + LSTM + GAT on the subset.
- Three-way blend weights selected via inner CV (same grid as script 23).
- Evaluation compares:
    (a) subset_mean      - simple mean of subset quantile-medians (new baseline)
    (b) FluSight-ensemble - the official CDC baseline (kept for continuity with prev reports)
    (c) Hybrid           - epiweek + recent-error correction
    (d) LSTM             - cross-model LSTM correction (input_dim = 5 + 3 = 8)
    (e) GAT              - cross-model spatial GAT correction
    (f) Blend(H+L+G)     - 3-way blend

Outputs
-------
- correction/subset_mc/raw/mc{K}_season{S}.parquet    per-iteration raw predictions
- correction/subset_mc/subset_mc_summary.csv          aggregated MAE per (mc, season, horizon, method)
- correction/subset_mc/sampling_log.csv               records of each MC's subset choice

Usage
-----
    python 37_subset_mc.py --mc 10
    python 37_subset_mc.py --mc 1 --verbose   # pilot run to time single iteration
"""

import os, sys, time, json, argparse, random, gc
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from epiweeks import Week

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, DATA_DIR

# ============================================================
# CLI
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument('--mc', type=int, default=10, help='Number of MC iterations')
parser.add_argument('--n', type=int, default=5, help='Subset size')
parser.add_argument('--fixed', type=str, default='CMU-TimeSeries,UMass-flusion',
                    help='Comma-separated fixed models')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--epochs', type=int, default=300, help='Training epochs for LSTM/GAT')
parser.add_argument('--lookback', type=int, default=4)
parser.add_argument('--exclude-flusight-from-random', action='store_true', default=True,
                    help='Exclude FluSight-* from the random pool')
parser.add_argument('--out', type=str, default='correction/subset_mc')
parser.add_argument('--verbose', action='store_true')
parser.add_argument('--skip-existing', action='store_true', default=True,
                    help='Skip (mc, season) whose checkpoint already exists')
parser.add_argument('--per-season-models', action='store_true', default=False,
                    help='Draw a DIFFERENT random subset for EACH season (transfer test)')
parser.add_argument('--ensemble-only', action='store_true', default=False,
                    help='Use only ensemble-level features (drop per-model errors); '
                         'identity-agnostic, required for the per-season transfer test')
parser.add_argument('--sorted-feats', action='store_true', default=False,
                    help='Order-statistic features: per row, the available models\' '
                         'normalized errors sorted ascending (permutation-invariant). '
                         'Keeps the component-error distribution; identity-agnostic.')
args = parser.parse_args()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT_DIR = os.path.join(os.path.dirname(__file__), args.out)
RAW_DIR = os.path.join(OUT_DIR, 'raw')       # per-MC parquet checkpoints
SUMMARY_DIR = os.path.join(OUT_DIR, 'summary')  # aggregated CSVs
FIG_DIR = os.path.join(OUT_DIR, 'figures')   # plots (created later by a separate script)
LOG_DIR = os.path.join(OUT_DIR, 'logs')      # sampling logs + run metadata
for d in [RAW_DIR, SUMMARY_DIR, FIG_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

print(f"Device: {DEVICE}, MC={args.mc}, N={args.n}, fixed={args.fixed}")

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# ============================================================
# Adjacency (copied from script 22)
# ============================================================
STATE_NEIGHBORS = {
    '01': ['12','13','28','47'], '02': [], '04': ['06','08','32','35','49'],
    '05': ['22','28','29','40','47','48'], '06': ['04','32','41'],
    '08': ['04','20','31','35','40','49','56'], '09': ['25','36','44'],
    '10': ['24','34','42'], '11': ['24','51'], '12': ['01','13'],
    '13': ['01','12','37','45','47'], '15': [],
    '16': ['30','32','41','49','53','56'], '17': ['18','19','21','26','29','55'],
    '18': ['17','21','26','39'], '19': ['17','27','29','31','46','55'],
    '20': ['08','29','31','40'], '21': ['17','18','29','39','47','51','54'],
    '22': ['05','28','48'], '23': ['33'], '24': ['10','11','42','51','54'],
    '25': ['09','33','36','44','50'], '26': ['17','18','39','55'],
    '27': ['19','38','46','55'], '28': ['01','05','22','47'],
    '29': ['05','17','19','20','21','31','40','47'], '30': ['16','38','46','56'],
    '31': ['08','19','20','29','46','56'], '32': ['04','06','16','41','49'],
    '33': ['23','25','50'], '34': ['10','36','42'],
    '35': ['04','08','40','48','49'], '36': ['09','25','34','42','50'],
    '37': ['13','45','47','51'], '38': ['27','30','46'],
    '39': ['18','21','26','42','54'], '40': ['05','08','20','29','35','48'],
    '41': ['06','16','32','53'], '42': ['10','24','34','36','39','54'],
    '44': ['09','25'], '45': ['13','37'],
    '46': ['19','27','30','31','38','56'],
    '47': ['01','05','13','21','28','29','37','51'],
    '48': ['05','22','35','40'], '49': ['04','08','16','32','35','56'],
    '50': ['25','33','36'], '51': ['11','21','24','37','47','54'],
    '53': ['16','41'], '54': ['21','24','39','42','51'],
    '55': ['17','19','26','27'], '56': ['08','16','30','31','46','49'],
    '72': [], 'US': [],
}

def build_adj(locations):
    n = len(locations); idx = {l: i for i, l in enumerate(locations)}
    A = np.eye(n, dtype=np.float32)
    for l in locations:
        for nb in STATE_NEIGHBORS.get(l, []):
            if nb in idx:
                A[idx[l], idx[nb]] = 1.0
                A[idx[nb], idx[l]] = 1.0
    return A

# ============================================================
# Load raw data once
# ============================================================
print("Loading forecasts...")
t0 = time.time()
df_raw = pd.read_parquet(os.path.join(DATA_DIR, 'all_forecasts_with_errors.parquet'))
df_raw['reference_date'] = pd.to_datetime(df_raw['reference_date'])
df_raw['target_end_date'] = pd.to_datetime(df_raw['target_end_date'])
# Submitted version: results used ref_date <= 2026-03-14 (default, reproduces the June run).
# Revision (2026-11-17): SUBSET_MC_CUTOFF=none uses every reference date of the refreshed table (2025-26 to its end).
_cut = os.environ.get('SUBSET_MC_CUTOFF', '2026-03-14')
if _cut and _cut.lower() != 'none':
    df_raw = df_raw[df_raw['reference_date'] <= pd.Timestamp(_cut)].copy()
print(f"  reference-date cutoff: {_cut}")
df_raw['epiweek'] = df_raw['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)

def assign_season(d):
    if d.month >= 10: return f"{d.year}-{d.year+1-2000:02d}"
    if d.month <= 5:  return f"{d.year-1}-{d.year-2000:02d}"
    return f"{d.year}-{d.year-2000:02d}"
df_raw['season'] = df_raw['reference_date'].apply(assign_season)
SEASONS = sorted(df_raw['season'].unique())
print(f"  rows={len(df_raw):,}, seasons={SEASONS}")

# FE reference (for comparison vs CDC official)
fe_raw = df_raw[df_raw['model'] == 'FluSight-ensemble'].copy()

# Candidate pool
FIXED = [m.strip() for m in args.fixed.split(',') if m.strip()]
for m in FIXED:
    assert m in MODELS, f"fixed model {m} not in MODELS"
RANDOM_POOL = [m for m in MODELS if m not in FIXED and m != 'FluSight-ensemble']
if args.exclude_flusight_from_random:
    RANDOM_POOL = [m for m in RANDOM_POOL if not m.startswith('FluSight')]
print(f"  fixed={FIXED}")
print(f"  random pool (size {len(RANDOM_POOL)})={RANDOM_POOL}")

# ============================================================
# Build features for a given subset of models
# ============================================================
def build_subset_frame(subset_models):
    """
    Given a subset of models, recompute ensemble mean, features, target-normalized errors.
    Returns: merged DataFrame with columns
        location, horizon, season, reference_date, epiweek,
        ensemble_mean (of subset), target_value, ensemble_error, scale, rel_error,
        <model>_rel for each model in subset,
        ew_sin, ew_cos
    """
    # subset_models may be a flat list (same models every season) or a dict
    # {season: [models]} (a different subset per season, for the transfer test).
    from config import assign_scale
    if isinstance(subset_models, dict):
        sub = pd.concat([df_raw[(df_raw['season'] == s) & (df_raw['model'].isin(ms))]
                         for s, ms in subset_models.items()], ignore_index=True)
    else:
        sub = df_raw[df_raw['model'].isin(subset_models)].copy()
    ens = sub.groupby(['reference_date', 'horizon', 'location', 'season']).agg(
        ensemble_mean=('forecast_median', 'mean'),
        target_value=('target_value', 'first'),
        epiweek=('epiweek', 'first'),
    ).reset_index()
    ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
    ens = assign_scale(ens)
    ens['rel_error'] = ens['ensemble_error'] / ens['scale']

    if isinstance(subset_models, dict):
        if getattr(args, 'sorted_feats', False):
            # Order-statistic features: per (date,horizon,location), the available
            # models' normalized errors sorted ascending -> permutation-invariant.
            nslot = args.n
            s2 = sub.merge(ens[['reference_date', 'horizon', 'location', 'scale']],
                           on=['reference_date', 'horizon', 'location'], how='left')
            s2['rel'] = s2['error'] / s2['scale']
            s2 = s2.dropna(subset=['rel']).sort_values(
                ['reference_date', 'horizon', 'location', 'rel'])
            s2['rk'] = s2.groupby(['reference_date', 'horizon', 'location']).cumcount()
            s2 = s2[s2['rk'] < nslot]
            sf = s2.pivot_table(index=['reference_date', 'horizon', 'location'],
                                columns='rk', values='rel')
            sf.columns = [f'sorted_{int(c) + 1}' for c in sf.columns]
            sf = sf.reset_index()
            merged = ens.merge(sf, on=['reference_date', 'horizon', 'location'], how='left')
            for i in range(nslot):
                c = f'sorted_{i + 1}'
                if c not in merged.columns:
                    merged[c] = 0.0
                merged[c] = merged[c].fillna(0.0)
        else:
            # A: ensemble-only, identity-agnostic -> no per-model columns.
            merged = ens.copy()
    else:
        me = sub.pivot_table(index=['reference_date', 'horizon', 'location'],
                             columns='model', values='error', aggfunc='first').reset_index()
        merged = ens.merge(me, on=['reference_date', 'horizon', 'location'], how='left')
        for m in subset_models:
            merged[f'{m}_rel'] = (merged[m] / merged['scale']).fillna(0)
    merged['ew_sin'] = np.sin(2 * np.pi * merged['epiweek'] / 52)
    merged['ew_cos'] = np.cos(2 * np.pi * merged['epiweek'] / 52)
    merged = merged[merged['horizon'].isin([0, 1, 2, 3])].copy()
    return ens, merged

# ============================================================
# Hybrid correction (simplified from script 20)
# ============================================================
def compute_rolling(data, lookback):
    h0 = data[data['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].copy()
    h0 = h0.sort_values(['location', 'reference_date'])
    pieces = []
    for loc, g in h0.groupby('location'):
        g = g.set_index('reference_date').sort_index()
        rolled = g['ensemble_error'].rolling(f'{lookback*7}D', min_periods=1).mean().shift(1)
        rdf = rolled.reset_index(); rdf.columns = ['reference_date', 'recent_avg_error']
        rdf['location'] = loc; pieces.append(rdf)
    roll = pd.concat(pieces, ignore_index=True)
    all_p = []
    for h in data['horizon'].unique():
        r = roll.copy(); r['horizon'] = h; all_p.append(r)
    return pd.concat(all_p, ignore_index=True)

def hybrid_correction(ens, test_season, h):
    """Compute Hybrid correction for (test_season, horizon h) using inner-CV."""
    train_seasons = [s for s in SEASONS if s != test_season]
    train = ens[ens['season'] != test_season]
    test  = ens[(ens['season'] == test_season) & (ens['horizon'] == h)].copy()
    if len(test) == 0: return pd.DataFrame()
    ew_avg = train.groupby(['epiweek', 'horizon'])['rel_error'].mean()
    LB = [1, 2, 3, 4, 6, 8]; AL = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    best_a, best_lb, best_mae = 0.5, 4, float('inf')
    for lb in LB:
        roll = compute_rolling(ens, lb)
        for a in AL:
            inner = []
            for iv in train_seasons:
                iv_d = ens[(ens['season'] == iv) & (ens['horizon'] == h)].copy()
                it_d = ens[~ens['season'].isin([test_season, iv])]
                ew_r = it_d.groupby(['epiweek', 'horizon'])['rel_error'].mean()
                iv_d['ew_c'] = iv_d.apply(lambda r: -ew_r.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
                iv_d = iv_d.merge(roll, on=['location', 'horizon', 'reference_date'], how='left')
                iv_d['rc'] = -iv_d['recent_avg_error'].fillna(0)
                iv_d['corr'] = (1-a)*iv_d['ew_c'] + a*iv_d['rc']
                iv_d['cv'] = (iv_d['ensemble_mean'] + iv_d['corr']).clip(lower=0)
                iv_d['ce'] = iv_d['cv'] - iv_d['target_value']
                inner.append(iv_d.groupby('location')['ce'].apply(lambda x: x.abs().mean()).mean())
            avg = np.mean(inner) if inner else float('inf')
            if avg < best_mae: best_mae, best_a, best_lb = avg, a, lb
    test['ew_c'] = test.apply(lambda r: -ew_avg.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
    roll = compute_rolling(ens, best_lb)
    test = test.merge(roll, on=['location', 'horizon', 'reference_date'], how='left')
    test['rc'] = -test['recent_avg_error'].fillna(0)
    test['hybrid_correction'] = (1-best_a)*test['ew_c'] + best_a*test['rc']
    test['hybrid_alpha'] = best_a; test['hybrid_lb'] = best_lb
    return test

# ============================================================
# LSTM model & training
# ============================================================
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 1))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)

def build_seq(merged_full, feat_cols, lookback, target_h):
    """LEAK-FREE: use h=0 residual features in the lookback regardless of
    target horizon. At issue date T, take the last `lookback` h=0 rows
    with reference_date < T. Target is the rel_error at (loc, target_h, T).

    NOTE: pass the FULL merged (all horizons), not pre-filtered, so that
    the function can pull h=0 rows for lookback even when target_h > 0."""
    X, y, meta = [], [], []
    for loc, gl in merged_full.groupby('location'):
        h0 = gl[gl['horizon'] == 0].sort_values('reference_date').reset_index(drop=True)
        if len(h0) < lookback + 1:
            continue
        h0_feats = h0[feat_cols].values
        h0_dates = h0['reference_date'].values
        gh = gl[gl['horizon'] == target_h].sort_values('reference_date').reset_index(drop=True)
        for _, row in gh.iterrows():
            T = row['reference_date']
            sel = np.where(h0_dates < T)[0]
            if len(sel) < lookback:
                continue
            sel_idx = sel[-lookback:]
            X.append(h0_feats[sel_idx])
            y.append(row['rel_error'])
            meta.append({'location': loc, 'horizon': target_h, 'season': row['season'],
                         'reference_date': T, 'scale': row['scale'],
                         'ensemble_mean': row['ensemble_mean'],
                         'target_value': row['target_value'],
                         'ensemble_error': row['ensemble_error']})
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), meta

def train_lstm(X_tr, y_tr, n_feat, epochs, lr=1e-3, bs=256):
    Xt = torch.FloatTensor(X_tr).to(DEVICE); yt = torch.FloatTensor(y_tr).to(DEVICE)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=bs, shuffle=True)
    m = LSTMModel(n_feat, hidden_dim=32).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)
    m.train()
    for ep in range(epochs):
        tot = 0
        for bx, by in loader:
            p = m(bx); l = nn.MSELoss()(p, by)
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(bx)
        sch.step(tot / max(1, len(X_tr)))
    m.eval(); return m

def predict(m, X):
    with torch.no_grad():
        Xt = torch.FloatTensor(X).to(DEVICE)
        out = []
        for i in range(0, len(Xt), 4096):
            out.append(m(Xt[i:i+4096]).cpu().numpy())
        return np.concatenate(out)

# ============================================================
# GAT model & training (compact)
# ============================================================
class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads; self.head_dim = out_dim // n_heads
        assert out_dim % n_heads == 0
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))
        self.lk = nn.LeakyReLU(0.2); self.drop = nn.Dropout(dropout)
    def forward(self, x, adj):
        b, n, _ = x.shape
        h = self.W(x).view(b, n, self.n_heads, self.head_dim)
        sc_s = (h * self.a_src).sum(-1); sc_d = (h * self.a_dst).sum(-1)
        e = self.lk(sc_s.unsqueeze(1) + sc_d.unsqueeze(2))
        mask = adj.unsqueeze(0).unsqueeze(-1)
        e = e.masked_fill(mask == 0, float('-inf'))
        a = torch.softmax(e, dim=2); a = self.drop(a)
        hp = h.permute(0, 2, 1, 3); ap = a.permute(0, 3, 1, 2)
        out = torch.matmul(ap, hp).permute(0, 2, 1, 3).reshape(b, n, -1)
        return out

class LSTM_GAT(nn.Module):
    def __init__(self, input_dim, hidden=32, gat_dim=32, heads=4, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.gat = GATLayer(hidden, gat_dim, n_heads=heads, dropout=dropout)
        self.fc = nn.Sequential(nn.Linear(gat_dim, 16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 1))
    def forward(self, x, adj):
        b, n, lb, f = x.shape
        xf = x.reshape(b*n, lb, f)
        lo, _ = self.lstm(xf)
        h = self.drop(lo[:, -1, :]).reshape(b, n, -1)
        h = F.elu(self.gat(h, adj))
        return self.fc(h).squeeze(-1)

def build_graph_seq(merged, feat_cols, lookback, locations, n_feat):
    """LEAK-FREE GAT: lookback features come from h=0 channel, target is
    h-specific. For each issue date T, build a graph snapshot using each
    location's last `lookback` h=0 rows with date < T."""
    N = len(locations)
    X, y, meta = [], [], []
    # Pre-build per-(loc) h=0 feature matrices and target lookups
    h0_per_loc = {}
    h_per_loc = {}
    for loc in locations:
        ld0 = merged[(merged['location'] == loc) & (merged['horizon'] == 0)
                     ].sort_values('reference_date').reset_index(drop=True)
        if len(ld0) < lookback + 1:
            continue
        h0_per_loc[loc] = (ld0[feat_cols].values, ld0['reference_date'].values)
        h_per_loc[loc] = {}
        for h in sorted(merged['horizon'].unique()):
            ldh = merged[(merged['location'] == loc) & (merged['horizon'] == h)
                         ].sort_values('reference_date').reset_index(drop=True)
            h_per_loc[loc][h] = ldh
    if len(h0_per_loc) != N:
        return np.array([]), np.array([]), []

    for h in sorted(merged['horizon'].unique()):
        # Common issue dates: dates that appear in ALL locations for this h
        sets = [set(h_per_loc[loc][h]['reference_date'].values) for loc in locations]
        common = sorted(set.intersection(*sets))
        for T in common:
            Xg = np.zeros((N, lookback, n_feat), dtype=np.float32)
            yg = np.zeros(N, dtype=np.float32)
            scales = np.zeros(N); ens_means = np.zeros(N)
            targets = np.zeros(N); ens_errors = np.zeros(N)
            ok = True
            for i, loc in enumerate(locations):
                h0_feats, h0_dates = h0_per_loc[loc]
                sel = np.where(h0_dates < T)[0]
                if len(sel) < lookback:
                    ok = False; break
                sel_idx = sel[-lookback:]
                Xg[i] = h0_feats[sel_idx]
                row = h_per_loc[loc][h][h_per_loc[loc][h]['reference_date'] == T].iloc[0]
                yg[i] = row['rel_error']
                scales[i] = row['scale']
                ens_means[i] = row['ensemble_mean']
                targets[i] = row['target_value']
                ens_errors[i] = row['ensemble_error']
            if not ok:
                continue
            X.append(Xg); y.append(yg)
            row0 = h_per_loc[locations[0]][h][h_per_loc[locations[0]][h]['reference_date'] == T].iloc[0]
            meta.append({'horizon': h, 'reference_date': T, 'season': row0['season'],
                         'loc_scales': scales, 'loc_ens_means': ens_means,
                         'loc_targets': targets, 'loc_ens_errors': ens_errors})
    return np.array(X), np.array(y), meta

def train_gat(X_tr, y_tr, n_feat, A, epochs, lr=1e-3, bs=32):
    Xt = torch.FloatTensor(X_tr).to(DEVICE); yt = torch.FloatTensor(y_tr).to(DEVICE)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=bs, shuffle=True)
    m = LSTM_GAT(n_feat).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)
    m.train()
    for ep in range(epochs):
        tot = 0
        for bx, by in loader:
            p = m(bx, A); l = nn.MSELoss()(p, by)
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(bx)
        sch.step(tot / max(1, len(X_tr)))
    m.eval(); return m

def predict_gat(m, X, A):
    with torch.no_grad():
        Xt = torch.FloatTensor(X).to(DEVICE); out = []
        for i in range(0, len(Xt), 64):
            out.append(m(Xt[i:i+64], A).cpu().numpy())
        return np.concatenate(out)

# ============================================================
# Blend: inner CV for 3-way weights
# ============================================================
def find_blend_weights(hyb_by_season, lstm_by_season, gat_by_season, train_seasons, h):
    """Inner CV over train seasons to pick (w_h, w_l, w_g) minimizing MAE. 3-way grid."""
    W = np.arange(0, 1.05, 0.1)
    best = (0.33, 0.33, 0.34, float('inf'))
    for wl in W:
        for wg in W:
            wh = 1 - wl - wg
            if wh < -1e-9: continue
            wh = max(wh, 0)
            inner = []
            for s in train_seasons:
                if s not in hyb_by_season or s not in lstm_by_season or s not in gat_by_season: continue
                hh = hyb_by_season[s]; ll = lstm_by_season[s]; gg = gat_by_season[s]
                hh = hh[hh['horizon'] == h]; ll = ll[ll['horizon'] == h]; gg = gg[gg['horizon'] == h]
                m = hh[['reference_date', 'location', 'hybrid_correction', 'ensemble_mean', 'target_value']].merge(
                    ll[['reference_date', 'location', 'lstm_correction']], on=['reference_date', 'location'], how='inner')
                m = m.merge(gg[['reference_date', 'location', 'gat_correction']], on=['reference_date', 'location'], how='inner')
                if len(m) == 0: continue
                m['bl'] = wh*m['hybrid_correction'] + wl*m['lstm_correction'] + wg*m['gat_correction']
                m['cv'] = (m['ensemble_mean'] + m['bl']).clip(lower=0)
                m['ce'] = (m['cv'] - m['target_value']).abs()
                inner.append(m.groupby('location')['ce'].mean().mean())
            if inner and np.mean(inner) < best[3]:
                best = (wh, wl, wg, np.mean(inner))
    return best[0], best[1], best[2]

# ============================================================
# Per-iteration runner
# ============================================================
def run_one(mc_idx, subset_models):
    """For all (test_season, horizon), train H/L/G, return per-row predictions."""
    print(f"\n>>> MC {mc_idx}: subset = {subset_models}")
    t_start = time.time()

    # 1. Build subset features
    ens, merged = build_subset_frame(subset_models)
    if getattr(args, 'sorted_feats', False):
        feat_cols = [f'sorted_{i + 1}' for i in range(args.n)] + ['rel_error', 'ew_sin', 'ew_cos']
    elif args.ensemble_only:
        feat_cols = ['rel_error', 'ew_sin', 'ew_cos']
    else:
        feat_cols = [f'{m}_rel' for m in subset_models] + ['rel_error', 'ew_sin', 'ew_cos']
    n_feat = len(feat_cols)
    print(f"    features={n_feat}, merged rows={len(merged):,}")

    # 2. Hybrid corrections: all (test_season, h)
    hybrid_by_season = {}
    for s in SEASONS:
        parts = []
        for h in [0, 1, 2, 3]:
            hh = hybrid_correction(ens, s, h)
            if len(hh) > 0: parts.append(hh)
        hybrid_by_season[s] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    t_hyb = time.time() - t_start
    print(f"    [hybrid] {t_hyb:.0f}s")

    # 3. LSTM corrections: per (test_season, horizon)
    lstm_by_season = {}
    t_lstm_start = time.time()
    for test_s in SEASONS:
        rows = []
        for h in [0, 1, 2, 3]:
            # leak-free build_seq: pass FULL merged + target_h so it can
            # fetch h=0 lookback features even when target_h > 0
            X, y, meta = build_seq(merged, feat_cols, args.lookback, h)
            if len(X) == 0: continue
            tr_mask = np.array([mt['season'] != test_s for mt in meta])
            te_mask = ~tr_mask
            if tr_mask.sum() < 10 or te_mask.sum() < 5: continue
            model = train_lstm(X[tr_mask], y[tr_mask], n_feat, epochs=args.epochs)
            preds = predict(model, X[te_mask])
            te_meta = [meta[i] for i in np.where(te_mask)[0]]
            d = pd.DataFrame(te_meta)
            d['lstm_correction'] = -preds * d['scale']
            rows.append(d)
            del model; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
        lstm_by_season[test_s] = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    t_lstm = time.time() - t_lstm_start
    print(f"    [lstm]   {t_lstm:.0f}s")

    # 4. GAT corrections
    gat_by_season = {}
    t_gat_start = time.time()
    LOCATIONS = sorted(merged['location'].unique())
    A_np = build_adj(LOCATIONS); A_t = torch.FloatTensor(A_np).to(DEVICE)
    Xg, yg, mg = build_graph_seq(merged, feat_cols, args.lookback, LOCATIONS, n_feat)
    for test_s in SEASONS:
        tr_mask = np.array([m_['season'] != test_s for m_ in mg])
        te_mask = ~tr_mask
        if tr_mask.sum() < 10 or te_mask.sum() < 5:
            gat_by_season[test_s] = pd.DataFrame(); continue
        model = train_gat(Xg[tr_mask], yg[tr_mask], n_feat, A_t, epochs=args.epochs)
        preds = predict_gat(model, Xg[te_mask], A_t)
        rows = []
        te_idx = np.where(te_mask)[0]
        for bi, gi in enumerate(te_idx):
            meta = mg[gi]
            for li, loc in enumerate(LOCATIONS):
                rows.append({'location': loc, 'horizon': meta['horizon'], 'season': meta['season'],
                             'reference_date': meta['reference_date'],
                             'scale': meta['loc_scales'][li],
                             'ensemble_mean': meta['loc_ens_means'][li],
                             'target_value':  meta['loc_targets'][li],
                             'ensemble_error':meta['loc_ens_errors'][li],
                             'gat_correction': -preds[bi, li] * meta['loc_scales'][li]})
        gat_by_season[test_s] = pd.DataFrame(rows)
        del model; torch.cuda.empty_cache() if DEVICE == 'cuda' else None
    t_gat = time.time() - t_gat_start
    print(f"    [gat]    {t_gat:.0f}s")

    # 5. Blend + evaluation - per test_season
    results = []
    for test_s in SEASONS:
        train_seasons = [s for s in SEASONS if s != test_s]
        for h in [0, 1, 2, 3]:
            hyb = hybrid_by_season.get(test_s, pd.DataFrame())
            lstm = lstm_by_season.get(test_s, pd.DataFrame())
            gat = gat_by_season.get(test_s, pd.DataFrame())
            if len(hyb) == 0 or len(lstm) == 0 or len(gat) == 0: continue
            hyb_h = hyb[hyb['horizon'] == h]
            lstm_h = lstm[lstm['horizon'] == h]
            gat_h = gat[gat['horizon'] == h]
            if len(hyb_h) == 0 or len(lstm_h) == 0 or len(gat_h) == 0: continue
            wh, wl, wg = find_blend_weights(hybrid_by_season, lstm_by_season, gat_by_season, train_seasons, h)
            m = hyb_h[['reference_date','location','hybrid_correction','ensemble_mean','target_value','scale']].merge(
                lstm_h[['reference_date','location','lstm_correction']], on=['reference_date','location'], how='inner')
            m = m.merge(gat_h[['reference_date','location','gat_correction']], on=['reference_date','location'], how='inner')
            if len(m) == 0: continue
            m['blend_correction'] = wh*m['hybrid_correction'] + wl*m['lstm_correction'] + wg*m['gat_correction']
            m['h_pred']     = (m['ensemble_mean'] + m['hybrid_correction']).clip(lower=0)
            m['l_pred']     = (m['ensemble_mean'] + m['lstm_correction']).clip(lower=0)
            m['g_pred']     = (m['ensemble_mean'] + m['gat_correction']).clip(lower=0)
            m['blend_pred'] = (m['ensemble_mean'] + m['blend_correction']).clip(lower=0)
            m['subset_mean_pred'] = m['ensemble_mean']  # the subset simple mean IS ensemble_mean here
            m['target'] = m['target_value']
            m['mc_iter'] = mc_idx
            m['test_season'] = test_s
            m['horizon'] = h
            m['w_hybrid'] = wh; m['w_lstm'] = wl; m['w_gat'] = wg
            results.append(m[['mc_iter','test_season','horizon','reference_date','location',
                              'target','subset_mean_pred','h_pred','l_pred','g_pred','blend_pred',
                              'w_hybrid','w_lstm','w_gat']])
    total = time.time() - t_start
    print(f"    [total]  {total:.0f}s ({total/60:.1f} min)")
    if not results: return pd.DataFrame()
    return pd.concat(results, ignore_index=True)

# ============================================================
# MC loop
# ============================================================
sampling_log = []
rng = random.Random(args.seed)
# Per-season transfer mode draws a different subset for each season from the
# 9 individual-team models (exclude FluSight-ensemble/baseline/lop_norm) for 7-of-9.
PS_POOL = [m for m in MODELS if not m.startswith('FluSight')]

for mc in range(1, args.mc + 1):
    # Always advance RNG per MC iteration so --skip-existing doesn't change later draws
    if args.per_season_models:
        subset = {s: rng.sample(PS_POOL, args.n) for s in SEASONS}
    else:
        rand3 = rng.sample(RANDOM_POOL, args.n - len(FIXED))
        subset = FIXED + rand3
    ckpt = os.path.join(RAW_DIR, f'mc{mc:02d}.parquet')
    if args.skip_existing and os.path.exists(ckpt):
        print(f"Skip mc={mc}: checkpoint exists")
        continue
    if args.per_season_models:
        sampling_log.append({'mc_iter': mc,
                             **{f'season::{s}': ';'.join(subset[s]) for s in SEASONS}})
    else:
        sampling_log.append({'mc_iter': mc, 'subset': ';'.join(subset),
                             'fixed': ';'.join(FIXED), 'random': ';'.join(rand3)})
    df_out = run_one(mc, subset)
    if len(df_out) > 0:
        df_out.to_parquet(ckpt, index=False)
        print(f"    saved {ckpt} ({len(df_out):,} rows)")
    pd.DataFrame(sampling_log).to_csv(os.path.join(LOG_DIR, 'sampling_log.csv'), index=False)
    gc.collect()
    if DEVICE == 'cuda': torch.cuda.empty_cache()

# ============================================================
# Aggregate
# ============================================================
print("\n=== Aggregating ===")
all_parts = []
for f in sorted(os.listdir(RAW_DIR)):
    if f.startswith('mc') and f.endswith('.parquet'):
        all_parts.append(pd.read_parquet(os.path.join(RAW_DIR, f)))
if not all_parts:
    print("No results to aggregate. Done.")
    sys.exit(0)
allr = pd.concat(all_parts, ignore_index=True)

# Also pull FluSight-ensemble predictions for the matched (date, location, horizon) as baseline
fe_small = fe_raw[['reference_date', 'location', 'horizon', 'forecast_median']].rename(
    columns={'forecast_median': 'fe_pred'})
allr = allr.merge(fe_small, on=['reference_date', 'location', 'horizon'], how='left')

# Compute |err| per method
methods = ['subset_mean_pred', 'fe_pred', 'h_pred', 'l_pred', 'g_pred', 'blend_pred']
for col in methods:
    allr[f'ae_{col}'] = (allr[col] - allr['target']).abs()

# Per (mc, season, horizon, method): location-mean MAE
summary_rows = []
for (mc, ts, h), g in allr.groupby(['mc_iter', 'test_season', 'horizon']):
    row = {'mc_iter': mc, 'test_season': ts, 'horizon': h, 'n_rows': len(g)}
    for col in methods:
        loc_mae = g.groupby('location')[f'ae_{col}'].mean().mean()
        row[col.replace('_pred', '_mae')] = loc_mae
    # relative improvements
    sm = row['subset_mean_mae']
    for col in ['fe_mae', 'h_mae', 'l_mae', 'g_mae', 'blend_mae']:
        row[f'{col[:-4]}_imp_vs_subset'] = (sm - row[col]) / sm * 100 if sm > 0 else np.nan
    fe = row['fe_mae']
    for col in ['h_mae', 'l_mae', 'g_mae', 'blend_mae']:
        row[f'{col[:-4]}_imp_vs_fe'] = (fe - row[col]) / fe * 100 if fe > 0 else np.nan
    summary_rows.append(row)
summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(SUMMARY_DIR, 'subset_mc_summary.csv'), index=False)
print(f"Saved {os.path.join(SUMMARY_DIR, 'subset_mc_summary.csv')} ({len(summary)} rows)")

# Aggregate across MC iterations
agg = summary.groupby(['horizon']).agg(
    blend_imp_vs_subset_mean=('blend_imp_vs_subset', 'mean'),
    blend_imp_vs_subset_std=('blend_imp_vs_subset', 'std'),
    blend_imp_vs_fe_mean=('blend_imp_vs_fe', 'mean'),
    blend_imp_vs_fe_std=('blend_imp_vs_fe', 'std'),
    h_imp_vs_subset_mean=('h_imp_vs_subset', 'mean'),
    l_imp_vs_subset_mean=('l_imp_vs_subset', 'mean'),
    g_imp_vs_subset_mean=('g_imp_vs_subset', 'mean'),
).reset_index()
agg.to_csv(os.path.join(SUMMARY_DIR, 'subset_mc_horizon_agg.csv'), index=False)
print("\nHorizon-level aggregation (mean across MC x seasons):")
print(agg.to_string(index=False))
print("\n[DONE]")
