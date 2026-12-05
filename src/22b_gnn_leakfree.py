# -*- coding: utf-8 -*-
"""
22_gnn_spatial.py
GNN-enhanced LSTM for spatial error correction.

Architecture:
  1. Each state runs through shared LSTM -> hidden vector (temporal features)
  2. GCN layer aggregates neighbor information via state adjacency graph
  3. FC head outputs correction per state

All states at the same (reference_date, horizon) are processed together,
so one state's error pattern can inform neighboring states' corrections.

Evaluation: LOSO (leave-one-season-out), same as 16_lstm_tuning.py.
"""

import os, sys, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from epiweeks import Week

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, TARGET_MODELS, TARGET_POOL, DATA_DIR, assign_scale
from config import BASE_MODELS, FEATURE_MODELS, EXTRA_LAG, EXTRA_FEATS, CORR_DIR, static_feats, to_space, time_key, DATA_FILE, train_locs

OUT_DIR = CORR_DIR
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# Reproducibility (R1#4 / R2#7): deterministic seeds; STS_SEED selects the replicate.
import random as _random
SEED = int(os.environ.get("STS_SEED", "0"))
_random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
print(f"  [seed] STS_SEED={SEED}")
# Cross-validation mode (R1#2 / R2#8): loso = leave-one-season-out (v1); forward = train on earlier seasons only.
CV_MODE = os.environ.get("STS_CV_MODE", "loso")
assert CV_MODE in ("loso", "forward"), CV_MODE
# STS_GNN_CONFIG=GAT_1L_h32 runs and saves that architecture only (the manuscript's GAT) instead of selecting the best
# of the four configs by their LOSO test improvement.
GNN_CONFIG = os.environ.get("STS_GNN_CONFIG", "")
print(f"  [cv] STS_CV_MODE={CV_MODE}  STS_GNN_CONFIG={GNN_CONFIG or '(select best of 4 on test folds)'}")

print(f"Device: {DEVICE}")

# ============================================================
# 1. State adjacency graph (FIPS codes, geographic borders)
# ============================================================
# US state FIPS -> neighboring FIPS (contiguous borders only)
# AK (02), HI (15), PR (72) have no land neighbors -> isolated nodes
# US (national) connects to no state

STATE_NEIGHBORS = {
    '01': ['12', '13', '28', '47'],           # AL
    '02': [],                                   # AK
    '04': ['06', '08', '32', '35', '49'],      # AZ
    '05': ['22', '28', '29', '40', '47', '48'],# AR
    '06': ['04', '32', '41'],                   # CA
    '08': ['04', '20', '31', '35', '40', '49', '56'],  # CO
    '09': ['25', '36', '44'],                   # CT
    '10': ['24', '34', '42'],                   # DE
    '11': ['24', '51'],                         # DC
    '12': ['01', '13'],                         # FL
    '13': ['01', '12', '37', '45', '47'],      # GA
    '15': [],                                   # HI
    '16': ['30', '32', '41', '49', '53', '56'],# ID
    '17': ['18', '19', '21', '26', '29', '55'],# IL
    '18': ['17', '21', '26', '39'],            # IN
    '19': ['17', '27', '29', '31', '46', '55'],# IA
    '20': ['08', '29', '31', '40'],            # KS
    '21': ['17', '18', '29', '39', '47', '51', '54'],  # KY
    '22': ['05', '28', '48'],                   # LA
    '23': ['33'],                               # ME
    '24': ['10', '11', '42', '51', '54'],      # MD
    '25': ['09', '33', '36', '44', '50'],      # MA
    '26': ['17', '18', '39', '55'],            # MI
    '27': ['19', '38', '46', '55'],            # MN
    '28': ['01', '05', '22', '47'],            # MS
    '29': ['05', '17', '19', '20', '21', '31', '40', '47'],  # MO
    '30': ['16', '38', '46', '56'],            # MT
    '31': ['08', '19', '20', '29', '46', '56'],# NE
    '32': ['04', '06', '16', '41', '49'],      # NV
    '33': ['23', '25', '50'],                   # NH
    '34': ['10', '36', '42'],                   # NJ
    '35': ['04', '08', '40', '48', '49'],      # NM
    '36': ['09', '25', '34', '42', '50'],      # NY
    '37': ['13', '45', '47', '51'],            # NC
    '38': ['27', '30', '46'],                   # ND
    '39': ['18', '21', '26', '42', '54'],      # OH
    '40': ['05', '08', '20', '29', '35', '48'],# OK
    '41': ['06', '16', '32', '53'],            # OR
    '42': ['10', '24', '34', '36', '39', '54'],# PA
    '44': ['09', '25'],                         # RI
    '45': ['13', '37'],                         # SC
    '46': ['19', '27', '30', '31', '38', '56'],# SD
    '47': ['01', '05', '13', '21', '28', '29', '37', '51'],  # TN
    '48': ['05', '22', '35', '40'],            # TX
    '49': ['04', '08', '16', '32', '35', '56'],# UT
    '50': ['25', '33', '36'],                   # VT
    '51': ['11', '21', '24', '37', '47', '54'],# VA
    '53': ['16', '41'],                         # WA
    '54': ['21', '24', '39', '42', '51'],      # WV
    '55': ['17', '19', '26', '27'],            # WI
    '56': ['08', '16', '30', '31', '46', '49'],# WY
    '72': [],                                   # PR
    'US': [],                                   # US national
}


def build_adjacency_mask(locations):
    """Build binary adjacency mask with self-loops for GAT."""
    n = len(locations)
    loc_to_idx = {loc: i for i, loc in enumerate(locations)}
    A = np.eye(n, dtype=np.float32)  # self-loops
    for loc in locations:
        i = loc_to_idx[loc]
        for nb in STATE_NEIGHBORS.get(loc, []):
            if nb in loc_to_idx:
                j = loc_to_idx[nb]
                A[i, j] = 1.0
                A[j, i] = 1.0
    return A


# ============================================================
# 2. Load and prepare data (same as 16)
# ============================================================
print("[1/5] Loading data...")
t0 = time.time()

df = pd.read_parquet(os.path.join(DATA_DIR, DATA_FILE))
df = to_space(df)
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)

def assign_season(date):
    if date.month >= 10: return f"{date.year}-{date.year+1-2000:02d}"
    elif date.month <= 5: return f"{date.year-1}-{date.year-2000:02d}"
    else: return f"{date.year}-{date.year-2000:02d}"

df['season'] = df['reference_date'].apply(assign_season)
df = time_key(df)
seasons = sorted(df['season'].unique())

INPUT_MODELS = list(FEATURE_MODELS)
print(f"  [target pool] {TARGET_POOL}: base = mean of {len(BASE_MODELS)} model(s) {BASE_MODELS if len(BASE_MODELS) < 8 else ''}; {len(INPUT_MODELS)} residual features")

ens = df[df['model'].isin(BASE_MODELS)].groupby(['reference_date', 'horizon', 'location', 'season']).agg(
    ensemble_mean=('forecast_median', 'mean'),
    target_value=('target_value', 'first'),
    epiweek=('epiweek', 'first'),
).reset_index()
ens['ensemble_error'] = ens['ensemble_mean'] - ens['target_value']
ens = assign_scale(ens)
ens['rel_error'] = ens['ensemble_error'] / ens['scale']

model_errors = df[df['model'].isin(INPUT_MODELS)].pivot_table(
    index=['reference_date', 'horizon', 'location'],
    columns='model', values='error', aggfunc='first'
).reset_index()

merged = ens.merge(model_errors, on=['reference_date', 'horizon', 'location'], how='left')
for m in INPUT_MODELS:
    merged[f'{m}_rel'] = merged[m] / merged['scale']
    merged[f'{m}_rel'] = merged[f'{m}_rel'].fillna(0)

merged['ew_sin'] = np.sin(2 * np.pi * merged['epiweek'] / 52)
merged['ew_cos'] = np.cos(2 * np.pi * merged['epiweek'] / 52)

FEATURE_COLS = [f'{m}_rel' for m in INPUT_MODELS] + ['rel_error', 'ew_sin', 'ew_cos']
N_FEATURES = len(FEATURE_COLS)
if os.environ.get('STS_INTENSITY_FEATS') == '1':
    from config import intensity_feats
    _ifeat = intensity_feats(ens)
    merged = merged.merge(_ifeat, on=['location', 'season', 'reference_date'], how='left')
    merged['f_level'] = merged['f_level'].fillna(0.0)
    merged['f_growth'] = merged['f_growth'].fillna(0.0)
    FEATURE_COLS = FEATURE_COLS + ['f_level', 'f_growth']
    N_FEATURES = len(FEATURE_COLS)
    print(f"  [intensity feats ON] N_FEATURES = {N_FEATURES}")

merged = merged[merged['horizon'].isin([0, 1, 2, 3])]
N_BASE_FEATURES = N_FEATURES
SFEAT = static_feats(df, ens)
SF_LOOKUP = None
if SFEAT is not None:
    SF_LOOKUP = {(l, r, int(h)): v for l, r, h, v in zip(SFEAT['location'], SFEAT['reference_date'], SFEAT['horizon'],
                                                         SFEAT[EXTRA_FEATS].values.astype(np.float32))}
    N_FEATURES += len(EXTRA_FEATS)
    print(f"  [static feats ON] {EXTRA_FEATS} -> N_FEATURES = {N_FEATURES}")
if EXTRA_LAG:
    print(f"  [extra lag] windows end {EXTRA_LAG} week(s) earlier")
LOCATIONS = sorted(merged['location'].unique())
N_LOCATIONS = len(LOCATIONS)
loc_to_idx = {loc: i for i, loc in enumerate(LOCATIONS)}

A_mask = build_adjacency_mask(LOCATIONS)
A_tensor = torch.FloatTensor(A_mask).to(DEVICE)

print(f"  Features: {N_FEATURES}, Locations: {N_LOCATIONS}, Rows: {len(merged):,}")
print(f"  Adjacency: {int(A_mask.sum()) - N_LOCATIONS} edges (excluding self-loops)")


# ============================================================
# 3. Build graph-structured sequences
# ============================================================
def build_graph_sequences(data, lookback):
    """
    Build sequences grouped by (reference_date, horizon).
    For each (date, horizon), we need ALL locations to have data.
    Returns:
      X: (n_samples, n_locations, lookback, n_features)
      y: (n_samples, n_locations)
      meta: list of dicts with date/horizon/season info
    """
    X_list, y_list, meta_list = [], [], []

    for h, h_data in data.groupby('horizon'):
        # Get all (date, location) pairs
        dates_per_loc = {}
        for loc in LOCATIONS:
            loc_data = h_data[h_data['location'] == loc].sort_values('reference_date')
            dates_per_loc[loc] = loc_data

        # Find dates where ALL locations have data
        all_dates = h_data.groupby('reference_date')['location'].nunique()
        full_dates = sorted(all_dates[all_dates == N_LOCATIONS].index)

        if len(full_dates) < lookback + 1:
            continue

        # Build per-location time series aligned on full_dates
        loc_features = {}  # loc -> (n_full_dates, n_features)
        loc_targets = {}
        loc_meta = {}
        for loc in LOCATIONS:
            ld = dates_per_loc[loc]
            ld = ld[ld['reference_date'].isin(full_dates)].sort_values('reference_date')
            loc_features[loc] = ld[FEATURE_COLS].values
            loc_targets[loc] = ld['rel_error'].values
            loc_meta[loc] = ld[['reference_date', 'season', 'scale',
                                'ensemble_mean', 'target_value', 'ensemble_error']].reset_index(drop=True)

        n_dates = len(full_dates)
        # LEAK-FREE: shift lookback by (h+1) issue dates so every lookback
        # row's target_week is observable at the current issue date.
        shift = int(h) + 1 + EXTRA_LAG
        start_t = lookback + shift - 1
        for t in range(start_t, n_dates):
            X_graph = np.zeros((N_LOCATIONS, lookback, N_FEATURES), dtype=np.float32)
            y_graph = np.zeros(N_LOCATIONS, dtype=np.float32)
            for i, loc in enumerate(LOCATIONS):
                lo = t - shift - lookback + 1
                hi = t - shift + 1
                X_graph[i, :, :N_BASE_FEATURES] = loc_features[loc][lo:hi]
                if SF_LOOKUP is not None:
                    sv = SF_LOOKUP.get((loc, pd.Timestamp(full_dates[t]), int(h)))
                    if sv is not None:
                        X_graph[i, :, N_BASE_FEATURES:] = sv
                y_graph[i] = loc_targets[loc][t]

            X_list.append(X_graph)
            y_list.append(y_graph)

            # Meta from first location (date/season same for all)
            ref_meta = loc_meta[LOCATIONS[0]].iloc[t]
            meta_list.append({
                'horizon': h,
                'reference_date': ref_meta['reference_date'],
                'season': ref_meta['season'],
                # Per-location meta stored separately
                'loc_scales': np.array([loc_meta[loc].iloc[t]['scale'] for loc in LOCATIONS]),
                'loc_ens_means': np.array([loc_meta[loc].iloc[t]['ensemble_mean'] for loc in LOCATIONS]),
                'loc_target_vals': np.array([loc_meta[loc].iloc[t]['target_value'] for loc in LOCATIONS]),
                'loc_ens_errors': np.array([loc_meta[loc].iloc[t]['ensemble_error'] for loc in LOCATIONS]),
            })

    return np.array(X_list), np.array(y_list), meta_list


# ============================================================
# 4. Model: LSTM + GCN
# ============================================================
class GCNLayer(nn.Module):
    """Simple Graph Convolutional layer (fixed weights from adjacency)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x, A):
        # A: normalized adjacency (D^{-1/2} A D^{-1/2})
        Ax = torch.matmul(A, x)
        return self.W(Ax)


class LSTM_GCN_Model(nn.Module):
    """LSTM + GCN baseline (fixed neighbor weights)."""
    def __init__(self, input_dim, hidden_dim=32, gcn_dim=32, num_layers=1,
                 n_gcn_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GCNLayer(hidden_dim, gcn_dim))
        for _ in range(n_gcn_layers - 1):
            self.gcn_layers.append(GCNLayer(gcn_dim, gcn_dim))
        self.fc = nn.Sequential(
            nn.Linear(gcn_dim, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
        # Precompute normalized adjacency
        self._A_norm = None

    def _get_norm_adj(self, A_mask):
        if self._A_norm is None:
            A = A_mask.clone()
            D_inv_sqrt = torch.diag(1.0 / torch.sqrt(A.sum(dim=1)))
            self._A_norm = D_inv_sqrt @ A @ D_inv_sqrt
        return self._A_norm

    def forward(self, x, adj_mask):
        batch, n_nodes, lookback, n_feat = x.shape
        x_flat = x.reshape(batch * n_nodes, lookback, n_feat)
        lstm_out, _ = self.lstm(x_flat)
        h = self.drop(lstm_out[:, -1, :])
        h = h.reshape(batch, n_nodes, -1)
        A_norm = self._get_norm_adj(adj_mask)
        for gcn in self.gcn_layers:
            h = F.relu(gcn(h, A_norm))
        out = self.fc(h).squeeze(-1)
        return out


class GATLayer(nn.Module):
    """Graph Attention Network layer.

    Dynamically computes attention weights between neighbors:
    states with strong error signals get higher weights.
    """
    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        assert out_dim % n_heads == 0

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        # Attention parameters: one per head
        self.a_src = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj_mask):
        """
        x: (batch, n_nodes, in_dim)
        adj_mask: (n_nodes, n_nodes) binary mask (1 = connected, 0 = not)
        Returns: (batch, n_nodes, out_dim)
        """
        batch, n_nodes, _ = x.shape
        h = self.W(x)  # (batch, n_nodes, out_dim)
        h = h.view(batch, n_nodes, self.n_heads, self.head_dim)
        # h: (batch, n_nodes, n_heads, head_dim)

        # Compute attention scores
        # src score: how much info this node wants to send
        # dst score: how much this node wants to receive
        score_src = (h * self.a_src).sum(dim=-1)  # (batch, n_nodes, n_heads)
        score_dst = (h * self.a_dst).sum(dim=-1)  # (batch, n_nodes, n_heads)

        # e_ij = LeakyReLU(score_src_j + score_dst_i) for edge j->i
        # score_src: (batch, 1, n_nodes, n_heads) - source nodes (j)
        # score_dst: (batch, n_nodes, 1, n_heads) - destination nodes (i)
        e = self.leaky_relu(
            score_src.unsqueeze(1) + score_dst.unsqueeze(2)
        )  # (batch, n_nodes, n_nodes, n_heads)

        # Mask: only compute attention for connected nodes
        # adj_mask: (n_nodes, n_nodes) -> (1, n_nodes, n_nodes, 1)
        mask = adj_mask.unsqueeze(0).unsqueeze(-1)  # (1, n_nodes, n_nodes, 1)
        e = e.masked_fill(mask == 0, float('-inf'))

        # Softmax over neighbors
        alpha = torch.softmax(e, dim=2)  # (batch, n_nodes, n_nodes, n_heads)
        alpha = self.dropout(alpha)

        # Aggregate: for each node i, weighted sum of neighbor features
        # h: (batch, n_nodes, n_heads, head_dim) -> (batch, n_nodes, n_heads, head_dim)
        # alpha: (batch, n_nodes(i), n_nodes(j), n_heads)
        h_perm = h.permute(0, 2, 1, 3)  # (batch, n_heads, n_nodes, head_dim)
        alpha_perm = alpha.permute(0, 3, 1, 2)  # (batch, n_heads, n_nodes_i, n_nodes_j)
        out = torch.matmul(alpha_perm, h_perm)  # (batch, n_heads, n_nodes, head_dim)
        out = out.permute(0, 2, 1, 3).reshape(batch, n_nodes, -1)  # (batch, n_nodes, out_dim)

        return out, alpha.detach()


class LSTM_GAT_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, gat_dim=32, num_layers=1,
                 n_gat_layers=1, n_heads=4, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)

        # GAT layers
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATLayer(hidden_dim, gat_dim, n_heads=n_heads, dropout=dropout))
        for _ in range(n_gat_layers - 1):
            self.gat_layers.append(GATLayer(gat_dim, gat_dim, n_heads=n_heads, dropout=dropout))

        self.fc = nn.Sequential(
            nn.Linear(gat_dim, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x, adj_mask):
        """
        x: (batch, n_nodes, lookback, n_features)
        adj_mask: (n_nodes, n_nodes) binary adjacency (with self-loops)
        Returns: (batch, n_nodes)
        """
        batch, n_nodes, lookback, n_feat = x.shape

        # Shared LSTM for all nodes
        x_flat = x.reshape(batch * n_nodes, lookback, n_feat)
        lstm_out, _ = self.lstm(x_flat)
        h = self.drop(lstm_out[:, -1, :])  # (batch*n_nodes, hidden_dim)
        h = h.reshape(batch, n_nodes, -1)  # (batch, n_nodes, hidden_dim)

        # GAT layers
        self.last_attention = None
        for gat in self.gat_layers:
            h_new, attn = gat(h, adj_mask)
            h = F.elu(h_new)
            self.last_attention = attn

        # Output
        out = self.fc(h).squeeze(-1)  # (batch, n_nodes)
        return out


# ============================================================
# 5. Training and evaluation
# ============================================================
def train_gnn(model, X_train, y_train, A, epochs=300, lr=1e-3, batch_size=32):
    _tl = train_locs()
    node_w = None
    if _tl is not None:
        node_w = torch.FloatTensor([1.0 if loc in _tl else 0.0 for loc in LOCATIONS]).to(DEVICE)
    X_t = torch.FloatTensor(X_train).to(DEVICE)
    y_t = torch.FloatTensor(y_train).to(DEVICE)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for bx, by in loader:
            pred = model(bx, A)
            if node_w is None:
                loss = nn.MSELoss()(pred, by)
            else:
                loss = (((pred - by) ** 2) * node_w).sum() / (node_w.sum() * len(bx))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        scheduler.step(total_loss / len(X_train))
    model.eval()
    return model


def predict_gnn(model, X_test, A):
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test).to(DEVICE)
        preds = []
        for i in range(0, len(X_t), 64):
            preds.append(model(X_t[i:i+64], A).cpu().numpy())
        return np.concatenate(preds)


# ============================================================
# 6. LOSO evaluation
# ============================================================
LOOKBACK = 4
CONFIGS = [
    # GCN baselines (fixed neighbor weights)
    ('GCN_1L_h32', LSTM_GCN_Model, {'hidden_dim': 32, 'gcn_dim': 32, 'n_gcn_layers': 1, 'dropout': 0.1}),
    ('GCN_2L_h32', LSTM_GCN_Model, {'hidden_dim': 32, 'gcn_dim': 32, 'n_gcn_layers': 2, 'dropout': 0.1}),
    # GAT (attention-based neighbor weights)
    ('GAT_1L_h32', LSTM_GAT_Model, {'hidden_dim': 32, 'gat_dim': 32, 'n_gat_layers': 1, 'n_heads': 4, 'dropout': 0.1}),
    ('GAT_2L_h32', LSTM_GAT_Model, {'hidden_dim': 32, 'gat_dim': 32, 'n_gat_layers': 2, 'n_heads': 4, 'dropout': 0.1}),
]

print(f"\n[2/5] Building graph sequences (lookback={LOOKBACK})...")
if GNN_CONFIG:
    CONFIGS = [c for c in CONFIGS if c[0] == GNN_CONFIG]
    assert CONFIGS, f'unknown STS_GNN_CONFIG {GNN_CONFIG}'
X_all, y_all, meta_all = build_graph_sequences(merged, LOOKBACK)
print(f"  Total graph samples: {len(X_all)}")
print(f"  X shape: {X_all.shape}, y shape: {y_all.shape}")

# Show season breakdown
for s in seasons:
    count = sum(1 for m in meta_all if m['season'] == s)
    print(f"  {s}: {count} samples")

print(f"\n[3/5] Running LOSO evaluation...")

fe = df[df['model'] == 'FluSight-ensemble'].copy()

all_config_results = {}

for config_name, model_cls, config_kwargs in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Config: {config_name}")
    print(f"{'='*60}")

    config_results = []

    for test_season in seasons:
        if CV_MODE == 'forward':
            train_mask = np.array([m['season'] < test_season for m in meta_all])
        else:
            train_mask = np.array([m['season'] != test_season for m in meta_all])
        test_mask = np.array([m['season'] == test_season for m in meta_all])

        if train_mask.sum() < 10 or test_mask.sum() < 5:
            continue

        model = model_cls(N_FEATURES, **config_kwargs).to(DEVICE)
        model = train_gnn(model, X_all[train_mask], y_all[train_mask], A_tensor,
                         epochs=300, lr=1e-3)
        preds = predict_gnn(model, X_all[test_mask], A_tensor)
        counter = -preds  # counter-error

        # Unpack per-location results
        test_indices = np.where(test_mask)[0]
        for idx_in_batch, idx_global in enumerate(test_indices):
            meta = meta_all[idx_global]
            for loc_i, loc in enumerate(LOCATIONS):
                config_results.append({
                    'location': loc,
                    'horizon': meta['horizon'],
                    'season': meta['season'],
                    'reference_date': meta['reference_date'],
                    'scale': meta['loc_scales'][loc_i],
                    'ensemble_mean': meta['loc_ens_means'][loc_i],
                    'target_value': meta['loc_target_vals'][loc_i],
                    'ensemble_error': meta['loc_ens_errors'][loc_i],
                    'counter_rel': counter[idx_in_batch, loc_i],
                    'counter_raw': counter[idx_in_batch, loc_i] * meta['loc_scales'][loc_i],
                })

        print(f"  Test={test_season} done")

    if config_results:
        rdf = pd.DataFrame(config_results)
        rdf['corrected'] = (rdf['ensemble_mean'] + rdf['counter_raw']).clip(lower=0)
        rdf['corrected_error'] = rdf['corrected'] - rdf['target_value']
        all_config_results[config_name] = rdf

        # Quick eval
        for h in [0, 1, 2, 3]:
            hd = rdf[rdf['horizon'] == h]
            if len(hd) == 0:
                continue
            loc_corr = hd.groupby('location')['corrected_error'].apply(
                lambda x: x.abs().mean()).mean()
            fe_h = fe[fe['horizon'] == h]
            fe_matched = fe_h.merge(hd[['reference_date', 'location']].drop_duplicates(),
                                    on=['reference_date', 'location'])
            fe_mae = fe_matched.groupby('location')['error'].apply(
                lambda x: x.abs().mean()).mean() if len(fe_matched) > 0 else float('nan')
            imp = (fe_mae - loc_corr) / fe_mae * 100 if not np.isnan(fe_mae) else float('nan')
            print(f"    h{h}: MAE={loc_corr:.1f}, vs FE ({imp:+.1f}%)")


# ============================================================
# 7. Summary and comparison with previous methods
# ============================================================
print(f"\n{'='*60}")
print("[4/5] SUMMARY")
print(f"{'='*60}")

# First-version LSTM results (16_lstm_tuning.py), used only for the printed comparison below; skipped if the file is absent
_prev_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'correction', 'best_tuned_results.csv')
prev_tuned = pd.read_csv(_prev_path) if os.path.exists(_prev_path) else None
if prev_tuned is not None:
    prev_tuned['reference_date'] = pd.to_datetime(prev_tuned['reference_date'])

print(f"\n  {'Config':<22s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 54)

summary_rows = []
for config_name, rdf in all_config_results.items():
    vals = []
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        if len(hd) == 0:
            vals.append("N/A")
            continue
        loc_corr = hd.groupby('location')['corrected_error'].apply(
            lambda x: x.abs().mean()).mean()
        fe_h = fe[fe['horizon'] == h]
        fe_matched = fe_h.merge(hd[['reference_date', 'location']].drop_duplicates(),
                                on=['reference_date', 'location'])
        fe_mae = fe_matched.groupby('location')['error'].apply(
            lambda x: x.abs().mean()).mean()
        imp = (fe_mae - loc_corr) / fe_mae * 100
        vals.append(f"{imp:+.1f}%")
        summary_rows.append({
            'config': config_name, 'horizon': h,
            'mae': loc_corr, 'fe_mae': fe_mae, 'imp_vs_fe': imp
        })
    print(f"  {config_name:<22s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

# Compare with LSTM tuned (on common rows)
print(f"\n  Comparison with LSTM tuned (on GNN's row set):")
print(f"  {'Method':<22s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 54)

# Find best GNN config
if summary_rows:
    sdf = pd.DataFrame(summary_rows)
    best_gnn_name = None
    best_gnn_avg = -999
    for cn in sdf['config'].unique():
        avg_imp = sdf[sdf['config'] == cn]['imp_vs_fe'].mean()
        if avg_imp > best_gnn_avg:
            best_gnn_avg = avg_imp
            best_gnn_name = cn

    best_gnn_df = all_config_results[best_gnn_name]

    for method_name, method_df in ([('LSTM_tuned', prev_tuned)] if prev_tuned is not None else []) + [(f'GNN ({best_gnn_name})', best_gnn_df)]:
        vals = []
        for h in [0, 1, 2, 3]:
            hd = method_df[method_df['horizon'] == h]
            if len(hd) == 0:
                vals.append("N/A")
                continue
            # Use GNN's rows as common set
            gnn_h = best_gnn_df[best_gnn_df['horizon'] == h]
            gnn_keys = gnn_h[['reference_date', 'location']].drop_duplicates()

            hd_matched = hd.merge(gnn_keys, on=['reference_date', 'location'])
            loc_mae = hd_matched.groupby('location')['corrected_error'].apply(
                lambda x: x.abs().mean()).mean()

            fe_h = fe[fe['horizon'] == h].merge(gnn_keys, on=['reference_date', 'location'])
            fe_mae = fe_h.groupby('location')['error'].apply(
                lambda x: x.abs().mean()).mean()
            imp = (fe_mae - loc_mae) / fe_mae * 100
            vals.append(f"{imp:+.1f}%")
        print(f"  {method_name:<22s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")


# ============================================================
# 8. Save best GNN results
# ============================================================
print(f"\n[5/5] Saving results...")

if summary_rows:
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(os.path.join(OUT_DIR, 'gnn_summary_leakfree.csv'), index=False)

    # Save best config results
    best_gnn_df.to_csv(os.path.join(OUT_DIR, 'gnn_results_leakfree.csv'), index=False)
    print(f"  Saved gnn_summary_leakfree.csv and gnn_results_leakfree.csv ({len(best_gnn_df)} rows)")

    # Plot comparison
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i, h in enumerate([0, 1, 2, 3]):
        ax = axes[i]
        h_data = sdf[sdf['horizon'] == h]
        configs = h_data['config'].values
        imps = h_data['imp_vs_fe'].values
        colors = ['#3498db', '#2980b9', '#e74c3c', '#c0392b'][:len(configs)]
        bars = ax.bar(range(len(configs)), imps, color=colors)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels(configs, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('% improvement vs FE')
        ax.set_title(f'Horizon {h}')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        for bar, v in zip(bars, imps):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{v:+.1f}%', ha='center', va='bottom', fontsize=9)
    plt.suptitle('GNN Spatial: % Improvement vs FluSight-ensemble (MAE)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gnn_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"  Saved gnn_comparison.png")

print(f"\n[DONE] {time.time()-t0:.1f}s")
