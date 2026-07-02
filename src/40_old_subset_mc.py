# -*- coding: utf-8 -*-
"""
40_old_subset_mc.py
Subset Monte-Carlo experiment on OLD FluSight (2010-2017, ILI wILI%).

Design (matches 37_subset_mc.py but for ILI):
- 21 team models pool (no FluSight-family here).
- N = 5 models per MC iter, FULLY RANDOM (no fixed), sampled without replacement.
- Strict retraining of Hybrid + LSTM + GAT + 3-way Blend per (MC, test_season).
- Ensemble = MEDIAN of subset models (matches 27_old_data_prep.py recipe).
- LOSO = 7-fold; inner val season = temporally closest to test season.
- Baseline = subset_median (the subset's own ensemble, uncorrected).

Outputs:
  old_flusight/subset_mc/raw/mc##.parquet         per-iter predictions
  old_flusight/subset_mc/summary/*.csv            aggregates
  old_flusight/subset_mc/logs/sampling_log.csv    subset draws
"""
import os, sys, time, json, argparse, random, gc
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))

# ---------- CLI ----------
parser = argparse.ArgumentParser()
parser.add_argument('--mc', type=int, default=10)
parser.add_argument('--n', type=int, default=5)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--epochs', type=int, default=300)
parser.add_argument('--lookback', type=int, default=4)
parser.add_argument('--out', type=str, default='old_flusight/subset_mc')
parser.add_argument('--skip-existing', action='store_true', default=True)
parser.add_argument('--per-season-models', action='store_true', default=False,
                    help='Draw a DIFFERENT random subset for EACH season (transfer test)')
parser.add_argument('--ensemble-only', action='store_true', default=False,
                    help='Use only ensemble-level features (drop per-model errors); '
                         'identity-agnostic, required for the per-season transfer test')
args = parser.parse_args()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_OUT = os.path.join(os.path.dirname(__file__), args.out)
RAW = os.path.join(BASE_OUT, 'raw')
SUM = os.path.join(BASE_OUT, 'summary')
LOG = os.path.join(BASE_OUT, 'logs')
for d in [RAW, SUM, LOG]:
    os.makedirs(d, exist_ok=True)
print(f"Device: {DEVICE}, MC={args.mc}, N={args.n}")
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

# ---------- Load raw point forecasts once ----------
print("Loading raw point forecasts...")
RAW_CSV = os.environ.get(
    "STS_ILI_POINT_ESTS",
    os.path.join(os.path.dirname(__file__), "..", "data",
                 "cdc-flusight-ensemble", "scores", "point_ests.csv"))
TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}
raw = pd.read_csv(RAW_CSV)
raw = raw[raw['Target'].isin(TARGET_MAP.keys())].copy()
raw['horizon'] = raw['Target'].map(TARGET_MAP)
raw.rename(columns={'model_name': 'model', 'Location': 'location',
                    'Season': 'season', 'Model.Week': 'model_week',
                    'Calendar.Week': 'calendar_week', 'Value': 'forecast_value',
                    'obs_value': 'target_value'}, inplace=True)
raw['epiweek'] = raw['calendar_week'].astype(int)
raw = raw.dropna(subset=['target_value'])
ALL_MODELS = sorted(raw['model'].unique())
SEASONS = sorted(raw['season'].unique())
LOCATIONS = sorted(raw['location'].unique())
N_LOC = len(LOCATIONS)
print(f"  {len(raw):,} rows, {len(ALL_MODELS)} models, {len(SEASONS)} seasons, {N_LOC} locations")

# ---------- HHS adjacency (copied from 30_old_gat.py) ----------
HHS_NEIGHBORS = {
    'HHS Region 1':  ['HHS Region 2'],
    'HHS Region 2':  ['HHS Region 1', 'HHS Region 3'],
    'HHS Region 3':  ['HHS Region 2', 'HHS Region 4', 'HHS Region 5'],
    'HHS Region 4':  ['HHS Region 3', 'HHS Region 5', 'HHS Region 6'],
    'HHS Region 5':  ['HHS Region 3', 'HHS Region 4', 'HHS Region 7', 'HHS Region 8'],
    'HHS Region 6':  ['HHS Region 4', 'HHS Region 7', 'HHS Region 8', 'HHS Region 9'],
    'HHS Region 7':  ['HHS Region 5', 'HHS Region 6', 'HHS Region 8'],
    'HHS Region 8':  ['HHS Region 5', 'HHS Region 6', 'HHS Region 7', 'HHS Region 9', 'HHS Region 10'],
    'HHS Region 9':  ['HHS Region 6', 'HHS Region 8', 'HHS Region 10'],
    'HHS Region 10': ['HHS Region 8', 'HHS Region 9'],
    'US National':    [],
}

def build_adj(locs):
    n = len(locs); idx = {l: i for i, l in enumerate(locs)}
    A = np.eye(n, dtype=np.float32)
    for l in locs:
        for nb in HHS_NEIGHBORS.get(l, []):
            if nb in idx:
                A[idx[l], idx[nb]] = 1.0
                A[idx[nb], idx[l]] = 1.0
    return A

A_np = build_adj(LOCATIONS)
A_t = torch.FloatTensor(A_np).to(DEVICE)

# Temporally closest val season
def val_season_for(test_s):
    idx = SEASONS.index(test_s)
    return SEASONS[idx-1] if idx > 0 else SEASONS[idx+1]

# ---------- Build subset frame ----------
def build_subset(subset_models):
    # subset_models may be a flat list (same models every season) or a dict
    # {season: [models]} (a different subset per season, for the transfer test).
    if isinstance(subset_models, dict):
        sub = pd.concat([raw[(raw['season'] == s) & (raw['model'].isin(ms))]
                         for s, ms in subset_models.items()], ignore_index=True)
    else:
        sub = raw[raw['model'].isin(subset_models)].copy()
    ens = sub.groupby(['season','model_week','calendar_week','epiweek','location','horizon']).agg(
        ensemble_value=('forecast_value', 'median'),
        target_value=('target_value', 'first'),
    ).reset_index()
    ens['ensemble_error'] = ens['ensemble_value'] - ens['target_value']
    SCALE_MODE = os.environ.get('STS_SCALE_MODE', 'full').lower()
    if SCALE_MODE == 'none':
        ens['scale'] = 1.0
    else:
        loc_s = ens.groupby(['location','season'])['target_value'].mean().clip(lower=0.1)
        ens['scale'] = ens.apply(lambda r: loc_s.get((r['location'], r['season']), 0.1), axis=1)
    ens['rel_error'] = ens['ensemble_error'] / ens['scale']

    if isinstance(subset_models, dict):
        # Per-season transfer + ensemble-only mode -> no per-model columns.
        merged = ens.copy()
    else:
        me = sub.pivot_table(index=['season','model_week','location','horizon'],
                             columns='model', values='err', aggfunc='first').reset_index()
        merged = ens.merge(me, on=['season','model_week','location','horizon'], how='left')
        for m in subset_models:
            merged[f'{m}_rel'] = (merged[m] / merged['scale']).fillna(0)
    merged['ew_sin'] = np.sin(2 * np.pi * merged['epiweek'] / 52)
    merged['ew_cos'] = np.cos(2 * np.pi * merged['epiweek'] / 52)
    merged = merged[merged['horizon'].isin([0,1,2,3])]
    return ens, merged

# ---------- Hybrid correction ----------
def rolling(data, lookback):
    h0 = data[data['horizon']==0][['location','season','model_week','ensemble_error']].copy()
    pieces = []
    for (loc, s), g in h0.groupby(['location','season']):
        g = g.sort_values('model_week').reset_index(drop=True)
        g['recent_avg_error'] = g['ensemble_error'].rolling(lookback, min_periods=1).mean().shift(1)
        pieces.append(g[['location','season','model_week','recent_avg_error']])
    r0 = pd.concat(pieces, ignore_index=True)
    out = []
    for h in data['horizon'].unique():
        rc = r0.copy(); rc['horizon'] = h; out.append(rc)
    return pd.concat(out, ignore_index=True)

def hybrid_correction(ens, test_s, h):
    train_s = [s for s in SEASONS if s != test_s]
    train = ens[ens['season'] != test_s]
    test = ens[(ens['season']==test_s) & (ens['horizon']==h)].copy()
    if len(test)==0: return pd.DataFrame()
    ew_avg = train.groupby(['epiweek','horizon'])['rel_error'].mean()
    LB = [1,2,3,4,6,8]; AL = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    best = (0.5, 4, float('inf'))
    for lb in LB:
        roll = rolling(ens, lb)
        for a in AL:
            inner = []
            for iv in train_s:
                ivd = ens[(ens['season']==iv) & (ens['horizon']==h)].copy()
                itd = ens[~ens['season'].isin([test_s, iv])]
                ew_r = itd.groupby(['epiweek','horizon'])['rel_error'].mean()
                ivd['ew_c'] = ivd.apply(lambda r: -ew_r.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
                ivd = ivd.merge(roll, on=['location','horizon','season','model_week'], how='left')
                ivd['rc'] = -ivd['recent_avg_error'].fillna(0)
                ivd['corr'] = (1-a)*ivd['ew_c'] + a*ivd['rc']
                ivd['cv'] = (ivd['ensemble_value'] + ivd['corr']).clip(lower=0)
                ivd['ce'] = ivd['cv'] - ivd['target_value']
                inner.append(ivd.groupby('location')['ce'].apply(lambda x: x.abs().mean()).mean())
            avg = np.mean(inner) if inner else float('inf')
            if avg < best[2]: best = (a, lb, avg)
    a, lb, _ = best
    test['ew_c'] = test.apply(lambda r: -ew_avg.get((r['epiweek'], r['horizon']), 0) * r['scale'], axis=1)
    roll = rolling(ens, lb)
    test = test.merge(roll, on=['location','horizon','season','model_week'], how='left')
    test['rc'] = -test['recent_avg_error'].fillna(0)
    test['hybrid_correction'] = (1-a)*test['ew_c'] + a*test['rc']
    return test

# ---------- LSTM ----------
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden=32, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 1))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)

def build_seq(data, feat_cols, lookback):
    X, y, meta = [], [], []
    for (loc, h, s), g in data.groupby(['location', 'horizon', 'season']):
        g = g.sort_values('model_week').reset_index(drop=True)
        feats = g[feat_cols].values; tgt = g['rel_error'].values
        for i in range(lookback, len(g)):
            X.append(feats[i-lookback:i]); y.append(tgt[i])
            meta.append({'location': loc, 'horizon': h, 'season': s,
                         'model_week': g.iloc[i]['model_week'],
                         'scale': g.iloc[i]['scale'],
                         'ensemble_value': g.iloc[i]['ensemble_value'],
                         'target_value': g.iloc[i]['target_value'],
                         'ensemble_error': g.iloc[i]['ensemble_error']})
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), meta

def train_lstm(X, y, n_feat, epochs, lr=1e-3, bs=256):
    Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.FloatTensor(y).to(DEVICE)
    ld = DataLoader(TensorDataset(Xt, yt), batch_size=bs, shuffle=True)
    m = LSTMModel(n_feat).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)
    m.train()
    for ep in range(epochs):
        tot = 0
        for bx, by in ld:
            p = m(bx); l = nn.MSELoss()(p, by)
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(bx)
        sch.step(tot / max(1, len(X)))
    m.eval(); return m

def predict_lstm(m, X):
    with torch.no_grad():
        Xt = torch.FloatTensor(X).to(DEVICE); out = []
        for i in range(0, len(Xt), 4096):
            out.append(m(Xt[i:i+4096]).cpu().numpy())
        return np.concatenate(out)

# ---------- GAT ----------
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
        ss = (h * self.a_src).sum(-1); sd = (h * self.a_dst).sum(-1)
        e = self.lk(ss.unsqueeze(1) + sd.unsqueeze(2))
        mask = adj.unsqueeze(0).unsqueeze(-1)
        e = e.masked_fill(mask == 0, float('-inf'))
        a = torch.softmax(e, dim=2); a = self.drop(a)
        hp = h.permute(0, 2, 1, 3); ap = a.permute(0, 3, 1, 2)
        return torch.matmul(ap, hp).permute(0, 2, 1, 3).reshape(b, n, -1)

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

def build_graph_seq(data, feat_cols, lookback, n_feat):
    X, y, meta = [], [], []
    for (h, season), hd in data.groupby(['horizon','season']):
        week_cnt = hd.groupby('model_week')['location'].nunique()
        full = sorted(week_cnt[week_cnt == N_LOC].index)
        if len(full) < lookback + 1: continue
        per_loc = {}
        for loc in LOCATIONS:
            ld = hd[(hd['location']==loc) & (hd['model_week'].isin(full))].sort_values('model_week')
            per_loc[loc] = (ld[feat_cols].values, ld['rel_error'].values,
                            ld[['model_week','scale','ensemble_value','target_value','ensemble_error']].reset_index(drop=True))
        for t in range(lookback, len(full)):
            Xg = np.zeros((N_LOC, lookback, n_feat), dtype=np.float32)
            yg = np.zeros(N_LOC, dtype=np.float32)
            for i, loc in enumerate(LOCATIONS):
                Xg[i] = per_loc[loc][0][t-lookback:t]
                yg[i] = per_loc[loc][1][t]
            X.append(Xg); y.append(yg)
            ref = per_loc[LOCATIONS[0]][2].iloc[t]
            meta.append({'horizon': h, 'season': season, 'model_week': ref['model_week'],
                         'loc_scales':     np.array([per_loc[l][2].iloc[t]['scale'] for l in LOCATIONS]),
                         'loc_ens_vals':   np.array([per_loc[l][2].iloc[t]['ensemble_value'] for l in LOCATIONS]),
                         'loc_targets':    np.array([per_loc[l][2].iloc[t]['target_value'] for l in LOCATIONS]),
                         'loc_ens_errors': np.array([per_loc[l][2].iloc[t]['ensemble_error'] for l in LOCATIONS])})
    return np.array(X), np.array(y), meta

def train_gat(X, y, n_feat, A, epochs, lr=1e-3, bs=32):
    Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.FloatTensor(y).to(DEVICE)
    ld = DataLoader(TensorDataset(Xt, yt), batch_size=bs, shuffle=True)
    m = LSTM_GAT(n_feat).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)
    m.train()
    for ep in range(epochs):
        tot = 0
        for bx, by in ld:
            p = m(bx, A); l = nn.MSELoss()(p, by)
            opt.zero_grad(); l.backward(); opt.step()
            tot += l.item() * len(bx)
        sch.step(tot / max(1, len(X)))
    m.eval(); return m

def predict_gat(m, X, A):
    with torch.no_grad():
        Xt = torch.FloatTensor(X).to(DEVICE); out = []
        for i in range(0, len(Xt), 64):
            out.append(m(Xt[i:i+64], A).cpu().numpy())
        return np.concatenate(out)

# ---------- Blend inner CV ----------
def find_blend(hyb_by, lstm_by, gat_by, train_s, h):
    W = np.arange(0, 1.05, 0.1)
    best = (0.33, 0.33, 0.34, float('inf'))
    for wl in W:
        for wg in W:
            wh = 1 - wl - wg
            if wh < -1e-9: continue
            wh = max(wh, 0)
            inner = []
            for s in train_s:
                if s not in hyb_by or s not in lstm_by or s not in gat_by: continue
                hh = hyb_by[s][hyb_by[s]['horizon']==h]
                ll = lstm_by[s][lstm_by[s]['horizon']==h]
                gg = gat_by[s][gat_by[s]['horizon']==h]
                m = hh[['model_week','location','hybrid_correction','ensemble_value','target_value']].merge(
                    ll[['model_week','location','lstm_correction']], on=['model_week','location'])
                m = m.merge(gg[['model_week','location','gat_correction']], on=['model_week','location'])
                if len(m)==0: continue
                m['bl'] = wh*m['hybrid_correction'] + wl*m['lstm_correction'] + wg*m['gat_correction']
                m['cv'] = (m['ensemble_value'] + m['bl']).clip(lower=0)
                m['ae'] = (m['cv'] - m['target_value']).abs()
                inner.append(m.groupby('location')['ae'].mean().mean())
            if inner and np.mean(inner) < best[3]:
                best = (wh, wl, wg, np.mean(inner))
    return best[0], best[1], best[2]

# ---------- Per-iteration runner ----------
def run_one(mc_idx, subset_models):
    print(f"\n>>> MC {mc_idx}: {subset_models}")
    t0 = time.time()
    ens, merged = build_subset(subset_models)
    if args.ensemble_only:
        feat_cols = ['rel_error', 'ew_sin', 'ew_cos']
    else:
        feat_cols = [f'{m}_rel' for m in subset_models] + ['rel_error', 'ew_sin', 'ew_cos']
    n_feat = len(feat_cols)
    print(f"    merged rows={len(merged):,}, n_feat={n_feat}")

    # Hybrid
    hyb_by = {}
    for s in SEASONS:
        parts = [hybrid_correction(ens, s, h) for h in [0,1,2,3]]
        parts = [p for p in parts if len(p)>0]
        hyb_by[s] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"    [hybrid] {time.time()-t0:.0f}s")
    t1 = time.time()

    # LSTM
    lstm_by = {}
    for test_s in SEASONS:
        rows = []
        for h in [0,1,2,3]:
            hd = merged[merged['horizon']==h]
            X, y, meta = build_seq(hd, feat_cols, args.lookback)
            if len(X)==0: continue
            tr_mask = np.array([mt['season'] != test_s for mt in meta])
            te_mask = ~tr_mask
            if tr_mask.sum() < 10 or te_mask.sum() < 5: continue
            m = train_lstm(X[tr_mask], y[tr_mask], n_feat, args.epochs)
            preds = predict_lstm(m, X[te_mask])
            tm = [meta[i] for i in np.where(te_mask)[0]]
            d = pd.DataFrame(tm)
            d['lstm_correction'] = -preds * d['scale']
            rows.append(d)
            del m; torch.cuda.empty_cache() if DEVICE=='cuda' else None
        lstm_by[test_s] = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    print(f"    [lstm]   {time.time()-t1:.0f}s")
    t2 = time.time()

    # GAT
    gat_by = {}
    Xg, yg, mg = build_graph_seq(merged, feat_cols, args.lookback, n_feat)
    for test_s in SEASONS:
        tr_mask = np.array([m_['season'] != test_s for m_ in mg])
        te_mask = ~tr_mask
        if tr_mask.sum() < 10 or te_mask.sum() < 5:
            gat_by[test_s] = pd.DataFrame(); continue
        m = train_gat(Xg[tr_mask], yg[tr_mask], n_feat, A_t, args.epochs)
        preds = predict_gat(m, Xg[te_mask], A_t)
        rows = []
        for bi, gi in enumerate(np.where(te_mask)[0]):
            meta = mg[gi]
            for li, loc in enumerate(LOCATIONS):
                rows.append({'location': loc, 'horizon': meta['horizon'], 'season': meta['season'],
                             'model_week': meta['model_week'],
                             'scale': meta['loc_scales'][li],
                             'ensemble_value': meta['loc_ens_vals'][li],
                             'target_value':   meta['loc_targets'][li],
                             'ensemble_error': meta['loc_ens_errors'][li],
                             'gat_correction': -preds[bi, li] * meta['loc_scales'][li]})
        gat_by[test_s] = pd.DataFrame(rows)
        del m; torch.cuda.empty_cache() if DEVICE=='cuda' else None
    print(f"    [gat]    {time.time()-t2:.0f}s")

    # Blend + evaluate
    out = []
    for test_s in SEASONS:
        train_s = [s for s in SEASONS if s != test_s]
        for h in [0,1,2,3]:
            hy = hyb_by.get(test_s, pd.DataFrame())
            ls = lstm_by.get(test_s, pd.DataFrame())
            ga = gat_by.get(test_s, pd.DataFrame())
            if len(hy)==0 or len(ls)==0 or len(ga)==0: continue
            hh = hy[hy['horizon']==h]; ll = ls[ls['horizon']==h]; gg = ga[ga['horizon']==h]
            if len(hh)==0 or len(ll)==0 or len(gg)==0: continue
            wh, wl, wg = find_blend(hyb_by, lstm_by, gat_by, train_s, h)
            m = hh[['model_week','location','hybrid_correction','ensemble_value','target_value','scale']].merge(
                ll[['model_week','location','lstm_correction']], on=['model_week','location'])
            m = m.merge(gg[['model_week','location','gat_correction']], on=['model_week','location'])
            if len(m)==0: continue
            m['blend_correction'] = wh*m['hybrid_correction'] + wl*m['lstm_correction'] + wg*m['gat_correction']
            m['h_pred']     = (m['ensemble_value'] + m['hybrid_correction']).clip(lower=0)
            m['l_pred']     = (m['ensemble_value'] + m['lstm_correction']).clip(lower=0)
            m['g_pred']     = (m['ensemble_value'] + m['gat_correction']).clip(lower=0)
            m['blend_pred'] = (m['ensemble_value'] + m['blend_correction']).clip(lower=0)
            m['subset_median_pred'] = m['ensemble_value']  # baseline = uncorrected subset median
            m['target'] = m['target_value']
            m['mc_iter'] = mc_idx
            m['test_season'] = test_s
            m['horizon'] = h
            m['w_hybrid'] = wh; m['w_lstm'] = wl; m['w_gat'] = wg
            out.append(m[['mc_iter','test_season','horizon','model_week','location',
                          'target','subset_median_pred','h_pred','l_pred','g_pred','blend_pred',
                          'w_hybrid','w_lstm','w_gat']])
    print(f"    [total]  {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f} min)")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

# ---------- MC loop ----------
RANDOM_POOL = ALL_MODELS[:]  # all 21 models eligible
sampling_log = []
rng = random.Random(args.seed)

for mc in range(1, args.mc + 1):
    if args.per_season_models:
        subset = {s: rng.sample(RANDOM_POOL, args.n) for s in SEASONS}
    else:
        subset = rng.sample(RANDOM_POOL, args.n)
    ckpt = os.path.join(RAW, f'mc{mc:02d}.parquet')
    if args.skip_existing and os.path.exists(ckpt):
        print(f"Skip mc={mc}: exists"); continue
    if args.per_season_models:
        sampling_log.append({'mc_iter': mc,
                             **{f'season::{s}': ';'.join(subset[s]) for s in SEASONS}})
    else:
        sampling_log.append({'mc_iter': mc, 'subset': ';'.join(subset)})
    r = run_one(mc, subset)
    if len(r) > 0:
        r.to_parquet(ckpt, index=False)
        print(f"    saved {ckpt} ({len(r):,} rows)")
    pd.DataFrame(sampling_log).to_csv(os.path.join(LOG, 'sampling_log.csv'), index=False)
    gc.collect()
    if DEVICE=='cuda': torch.cuda.empty_cache()

# ---------- Aggregate ----------
print("\n=== Aggregating ===")
import glob
parts = []
for f in sorted(glob.glob(os.path.join(RAW, 'mc*.parquet'))):
    parts.append(pd.read_parquet(f))
if not parts:
    print("nothing to aggregate"); sys.exit(0)
allr = pd.concat(parts, ignore_index=True)

methods = ['subset_median_pred','h_pred','l_pred','g_pred','blend_pred']
for c in methods:
    allr[f'ae_{c}'] = (allr[c] - allr['target']).abs()

rows = []
for (mc, ts, h), g in allr.groupby(['mc_iter','test_season','horizon']):
    row = {'mc_iter': mc, 'test_season': ts, 'horizon': h, 'n_rows': len(g)}
    for c in methods:
        row[c.replace('_pred','_mae')] = g.groupby('location')[f'ae_{c}'].mean().mean()
    sm = row['subset_median_mae']
    for c in ['h_mae','l_mae','g_mae','blend_mae']:
        row[f'{c[:-4]}_imp_vs_subset'] = (sm - row[c]) / sm * 100 if sm > 0 else np.nan
    rows.append(row)
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(SUM, 'subset_mc_summary.csv'), index=False)
print(f"Saved summary.csv ({len(summ)} rows)")

agg = summ.groupby('horizon').agg(
    blend_imp_mean=('blend_imp_vs_subset', 'mean'),
    blend_imp_std=('blend_imp_vs_subset', 'std'),
    h_imp_mean=('h_imp_vs_subset', 'mean'),
    l_imp_mean=('l_imp_vs_subset', 'mean'),
    g_imp_mean=('g_imp_vs_subset', 'mean'),
).round(2)
agg.to_csv(os.path.join(SUM, 'subset_mc_horizon_agg.csv'))
print("\nHorizon-level agg:")
print(agg.to_string())
print("\n[DONE]")
