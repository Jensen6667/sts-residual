# -*- coding: utf-8 -*-
"""
30_old_gat.py
GAT spatial error correction on old FluSight data (2010-2017).

Same approach as 22_gnn_spatial.py but with HHS Region adjacency.
11 locations: US National + 10 HHS Regions (geographic neighbors).

Evaluation: 7-fold LOSO with val = temporally closest season.
"""

import os, sys, json, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")
# Revision (2026-11-11): seeds, forward mode, fixed configuration, separate result directory.
import random as _random
SEED = int(os.environ.get("STS_SEED", "0"))
_random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
CV_MODE = os.environ.get("STS_CV_MODE", "loso")
assert CV_MODE in ("loso", "forward"), CV_MODE
RES_DIR = os.environ.get("STS_ILI_DIR") or OUT_DIR
os.makedirs(RES_DIR, exist_ok=True)
print(f"  [seed] {SEED}  [cv] {CV_MODE}  [results] {RES_DIR}")


def fold_masks(meta_all, test_season):
    """(train, val, test) boolean masks. loso: validation = the neighbouring season (as in the submission), training = the rest.
    forward: only seasons before the test season; validation = the latest of them when there are at least two, else none."""
    seas = np.array([m['season'] for m in meta_all])
    test = seas == test_season
    if CV_MODE == 'forward':
        earlier = [s for s in SEASONS if s < test_season]
        if not earlier:
            return None
        val_season = earlier[-1] if len(earlier) >= 2 else None
        train = np.isin(seas, earlier) & (seas != val_season)
    else:
        val_season = get_val_season(test_season)
        train = (seas != test_season) & (seas != val_season)
    val = seas == val_season if val_season is not None else np.zeros(len(seas), bool)
    return train, val, test, val_season

# ============================================================
# 1. HHS Region adjacency
# ============================================================
# Regions share a border if any state in one region borders any state in another.
# R1: CT,ME,MA,NH,RI,VT
# R2: NJ,NY
# R3: DE,DC,MD,PA,VA,WV
# R4: AL,FL,GA,KY,MS,NC,SC,TN
# R5: IL,IN,MI,MN,OH,WI
# R6: AR,LA,NM,OK,TX
# R7: IA,KS,MO,NE
# R8: CO,MT,ND,SD,UT,WY
# R9: AZ,CA,HI,NV
# R10: AK,ID,OR,WA
# US National: isolated (not connected to any region)

HHS_NEIGHBORS = {
    'HHS Region 1':  ['HHS Region 2'],                                          # NY borders CT/MA/VT
    'HHS Region 2':  ['HHS Region 1', 'HHS Region 3'],                         # NJ borders PA/DE; NY borders CT/VT/MA/PA
    'HHS Region 3':  ['HHS Region 2', 'HHS Region 4', 'HHS Region 5'],         # PA-NJ/NY, VA-NC/TN/KY, WV-OH/KY
    'HHS Region 4':  ['HHS Region 3', 'HHS Region 5', 'HHS Region 6'],         # KY-OH/IN/IL/WV/VA, TN-MO/AR, MS-AR/LA, AL-FL/GA
    'HHS Region 5':  ['HHS Region 3', 'HHS Region 4', 'HHS Region 7', 'HHS Region 8'],  # OH-PA/WV, IL-IA/MO, MN-ND/SD/IA, IN-KY
    'HHS Region 6':  ['HHS Region 4', 'HHS Region 7', 'HHS Region 8', 'HHS Region 9'],  # AR-MO/TN/MS, TX-LA, OK-KS/MO, NM-CO/AZ
    'HHS Region 7':  ['HHS Region 5', 'HHS Region 6', 'HHS Region 8'],         # IA-MN/SD/NE/IL, MO-IL/KY/TN/AR/OK/KS/NE, KS-CO/NE/OK
    'HHS Region 8':  ['HHS Region 5', 'HHS Region 6', 'HHS Region 7', 'HHS Region 9', 'HHS Region 10'],  # CO-NM/OK/KS/NE/WY/UT, MT-ND/SD/ID, UT-NV/AZ/ID
    'HHS Region 9':  ['HHS Region 6', 'HHS Region 8', 'HHS Region 10'],        # AZ-NM/UT/NV, CA-OR/NV, NV-ID/UT/OR
    'HHS Region 10': ['HHS Region 8', 'HHS Region 9'],                          # ID-MT/WY/UT/NV/OR/WA, OR-CA/NV/WA
    'US National':    [],                                                         # isolated
}


def build_adjacency_mask(locations):
    """Build binary adjacency mask with self-loops."""
    n = len(locations)
    loc_to_idx = {loc: i for i, loc in enumerate(locations)}
    A = np.eye(n, dtype=np.float32)
    for loc in locations:
        i = loc_to_idx[loc]
        for nb in HHS_NEIGHBORS.get(loc, []):
            if nb in loc_to_idx:
                j = loc_to_idx[nb]
                A[i, j] = 1.0
                A[j, i] = 1.0
    return A


# ============================================================
# 2. Load data
# ============================================================
print("[1/5] Loading data...")
t0 = time.time()

merged = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)

MODELS = config['models']
SEASONS = config['seasons']
FEATURE_COLS = config['feature_cols']
N_FEATURES = config['n_features']

LOCATIONS = sorted(merged['location'].unique())
N_LOCATIONS = len(LOCATIONS)
loc_to_idx = {loc: i for i, loc in enumerate(LOCATIONS)}

A_mask = build_adjacency_mask(LOCATIONS)
A_tensor = torch.FloatTensor(A_mask).to(DEVICE)

n_edges = int(A_mask.sum()) - N_LOCATIONS
print(f"  {len(merged):,} rows, {N_FEATURES} features, {N_LOCATIONS} locations")
print(f"  Adjacency: {n_edges} edges (excluding self-loops)")
print(f"  Locations: {LOCATIONS}")


# ============================================================
# 3. Graph-structured sequences
# ============================================================
def get_val_season(test_season):
    idx = SEASONS.index(test_season)
    if idx > 0:
        return SEASONS[idx - 1]
    return SEASONS[idx + 1]


def build_graph_sequences(data, lookback):
    """
    Build sequences grouped by (model_week, horizon, season).
    For each timestep, we need ALL locations.
    Returns: X (n_samples, n_locations, lookback, n_features), y (n_samples, n_locations)
    """
    X_list, y_list, meta_list = [], [], []

    for (h, season), h_data in data.groupby(['horizon', 'season']):
        # Check which model_weeks have all locations
        week_counts = h_data.groupby('model_week')['location'].nunique()
        full_weeks = sorted(week_counts[week_counts == N_LOCATIONS].index)

        if len(full_weeks) < lookback + 1:
            continue

        # Build per-location arrays aligned on full_weeks
        loc_features = {}
        loc_targets = {}
        loc_meta = {}
        for loc in LOCATIONS:
            ld = h_data[h_data['location'] == loc]
            ld = ld[ld['model_week'].isin(full_weeks)].sort_values('model_week')
            loc_features[loc] = ld[FEATURE_COLS].values
            loc_targets[loc] = ld['rel_error'].values
            loc_meta[loc] = ld[['model_week', 'scale', 'ensemble_value',
                                'target_value', 'ensemble_error']].reset_index(drop=True)

        n_weeks = len(full_weeks)
        # LEAK-FREE: shift lookback by (h+1) issue weeks
        shift = int(h) + 1
        start_t = lookback + shift - 1
        for t in range(start_t, n_weeks):
            X_graph = np.zeros((N_LOCATIONS, lookback, N_FEATURES), dtype=np.float32)
            y_graph = np.zeros(N_LOCATIONS, dtype=np.float32)
            for i, loc in enumerate(LOCATIONS):
                lo = t - shift - lookback + 1
                hi = t - shift + 1
                X_graph[i] = loc_features[loc][lo:hi]
                y_graph[i] = loc_targets[loc][t]

            X_list.append(X_graph)
            y_list.append(y_graph)

            ref_meta = loc_meta[LOCATIONS[0]].iloc[t]
            meta_list.append({
                'horizon': h,
                'season': season,
                'model_week': ref_meta['model_week'],
                'loc_scales': np.array([loc_meta[loc].iloc[t]['scale'] for loc in LOCATIONS]),
                'loc_ens_vals': np.array([loc_meta[loc].iloc[t]['ensemble_value'] for loc in LOCATIONS]),
                'loc_target_vals': np.array([loc_meta[loc].iloc[t]['target_value'] for loc in LOCATIONS]),
                'loc_ens_errors': np.array([loc_meta[loc].iloc[t]['ensemble_error'] for loc in LOCATIONS]),
            })

    return np.array(X_list), np.array(y_list), meta_list


# ============================================================
# 4. Models
# ============================================================
class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        assert out_dim % n_heads == 0
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj_mask):
        batch, n_nodes, _ = x.shape
        h = self.W(x).view(batch, n_nodes, self.n_heads, self.head_dim)
        score_src = (h * self.a_src).sum(dim=-1)
        score_dst = (h * self.a_dst).sum(dim=-1)
        e = self.leaky_relu(score_src.unsqueeze(1) + score_dst.unsqueeze(2))
        mask = adj_mask.unsqueeze(0).unsqueeze(-1)
        e = e.masked_fill(mask == 0, float('-inf'))
        alpha = torch.softmax(e, dim=2)
        alpha = self.dropout(alpha)
        h_perm = h.permute(0, 2, 1, 3)
        alpha_perm = alpha.permute(0, 3, 1, 2)
        out = torch.matmul(alpha_perm, h_perm)
        out = out.permute(0, 2, 1, 3).reshape(batch, n_nodes, -1)
        return out, alpha.detach()


class LSTM_GAT_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, gat_dim=32, num_layers=1,
                 n_gat_layers=1, n_heads=4, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GATLayer(hidden_dim, gat_dim, n_heads=n_heads, dropout=dropout))
        for _ in range(n_gat_layers - 1):
            self.gat_layers.append(GATLayer(gat_dim, gat_dim, n_heads=n_heads, dropout=dropout))
        self.fc = nn.Sequential(
            nn.Linear(gat_dim, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x, adj_mask):
        batch, n_nodes, lookback, n_feat = x.shape
        x_flat = x.reshape(batch * n_nodes, lookback, n_feat)
        lstm_out, _ = self.lstm(x_flat)
        h = self.drop(lstm_out[:, -1, :])
        h = h.reshape(batch, n_nodes, -1)
        for gat in self.gat_layers:
            h_new, _ = gat(h, adj_mask)
            h = F.elu(h_new)
        return self.fc(h).squeeze(-1)


# ============================================================
# 5. Training
# ============================================================
def train_gat(model, X_train, y_train, A, X_val=None, y_val=None,
              epochs=300, lr=1e-3, batch_size=32, patience=30):
    X_t = torch.FloatTensor(X_train).to(DEVICE)
    y_t = torch.FloatTensor(y_train).to(DEVICE)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

    use_val = X_val is not None and len(X_val) > 0
    if use_val:
        X_v = torch.FloatTensor(X_val).to(DEVICE)
        y_v = torch.FloatTensor(y_val).to(DEVICE)
        best_val_loss = float('inf')
        best_state = None
        wait = 0

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for bx, by in loader:
            pred = model(bx, A)
            loss = nn.MSELoss()(pred, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        scheduler.step(total_loss / len(X_train))

        if use_val:
            model.eval()
            with torch.no_grad():
                val_loss = nn.MSELoss()(model(X_v, A), y_v).item()
            model.train()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if use_val and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_gat(model, X_test, A):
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
    ('GAT_1L_h32', {'hidden_dim': 32, 'gat_dim': 32, 'n_gat_layers': 1, 'n_heads': 4, 'dropout': 0.1}),
    ('GAT_2L_h32', {'hidden_dim': 32, 'gat_dim': 32, 'n_gat_layers': 2, 'n_heads': 4, 'dropout': 0.1}),
    ('GAT_1L_h64', {'hidden_dim': 64, 'gat_dim': 64, 'n_gat_layers': 1, 'n_heads': 4, 'dropout': 0.1}),
]

print(f"\n[2/5] Building graph sequences (lookback={LOOKBACK})...")
X_all, y_all, meta_all = build_graph_sequences(merged, LOOKBACK)
print(f"  Total graph samples: {len(X_all)}")
print(f"  X shape: {X_all.shape}, y shape: {y_all.shape}")
for s in SEASONS:
    count = sum(1 for m in meta_all if m['season'] == s)
    print(f"  {s}: {count} samples")

print(f"\n[3/5] Running LOSO evaluation...")

all_config_results = {}
summary_rows = []

_FIX = os.environ.get("STS_ILI_GAT_CONFIG", "")
if _FIX:
    CONFIGS = [c for c in CONFIGS if c[0] == _FIX]
    assert CONFIGS, f"unknown STS_ILI_GAT_CONFIG {_FIX}"
for config_name, config_kwargs in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Config: {config_name}")
    print(f"{'='*60}")

    config_results = []

    for test_season in SEASONS:
        fm = fold_masks(meta_all, test_season)
        if fm is None:
            continue
        train_mask, val_mask, test_mask, val_season = fm

        if train_mask.sum() < 5 or test_mask.sum() < 3:
            continue

        model = LSTM_GAT_Model(N_FEATURES, **config_kwargs).to(DEVICE)
        model = train_gat(model, X_all[train_mask], y_all[train_mask], A_tensor,
                         X_all[val_mask] if val_mask.any() else None, y_all[val_mask] if val_mask.any() else None,
                         epochs=300, lr=1e-3, patience=30)
        preds = predict_gat(model, X_all[test_mask], A_tensor)
        counter = -preds

        test_indices = np.where(test_mask)[0]
        for idx_in_batch, idx_global in enumerate(test_indices):
            meta = meta_all[idx_global]
            for loc_i, loc in enumerate(LOCATIONS):
                config_results.append({
                    'location': loc,
                    'horizon': meta['horizon'],
                    'season': meta['season'],
                    'model_week': meta['model_week'],
                    'scale': meta['loc_scales'][loc_i],
                    'ensemble_value': meta['loc_ens_vals'][loc_i],
                    'target_value': meta['loc_target_vals'][loc_i],
                    'ensemble_error': meta['loc_ens_errors'][loc_i],
                    'counter_rel': counter[idx_in_batch, loc_i],
                    'counter_raw': counter[idx_in_batch, loc_i] * meta['loc_scales'][loc_i],
                })
        print(f"  Test={test_season}, Val={val_season} done")

    if config_results:
        rdf = pd.DataFrame(config_results)
        rdf['corrected'] = (rdf['ensemble_value'] + rdf['counter_raw']).clip(lower=0)
        rdf['corrected_error'] = rdf['corrected'] - rdf['target_value']
        all_config_results[config_name] = rdf

        for h in [0, 1, 2, 3]:
            hd = rdf[rdf['horizon'] == h]
            if len(hd) == 0:
                continue
            loc_corr = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()
            loc_orig = hd.groupby('location')['ensemble_error'].apply(lambda x: x.abs().mean()).mean()
            imp = (loc_orig - loc_corr) / loc_orig * 100
            summary_rows.append({
                'config': config_name, 'horizon': h,
                'mae': loc_corr, 'ens_mae': loc_orig, 'imp_vs_ens': imp
            })
            print(f"    h{h}: MAE {loc_orig:.3f} -> {loc_corr:.3f} ({imp:+.1f}%)")


# ============================================================
# 7. Summary and save
# ============================================================
print(f"\n{'='*60}")
print(f"[4/5] SUMMARY")
print(f"{'='*60}")

sdf = pd.DataFrame(summary_rows)

print(f"\n  {'Config':<18s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 50)
for cn in [c[0] for c in CONFIGS]:
    if cn not in all_config_results:
        continue
    vals = []
    for h in [0, 1, 2, 3]:
        row = sdf[(sdf['config'] == cn) & (sdf['horizon'] == h)]
        vals.append(f"{row['imp_vs_ens'].values[0]:+.1f}%" if len(row) > 0 else "N/A")
    print(f"  {cn:<18s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

# Best config
print(f"\n[5/5] Saving best GAT results...")

if summary_rows:
    best_name = None
    best_avg = -999
    for cn in sdf['config'].unique():
        avg = sdf[sdf['config'] == cn]['imp_vs_ens'].mean()
        if avg > best_avg:
            best_avg = avg
            best_name = cn

    best_df = all_config_results[best_name]
    best_df.to_csv(os.path.join(RES_DIR, 'gat_results_leakfree.csv'), index=False)
    sdf.to_csv(os.path.join(RES_DIR, 'gat_summary_leakfree.csv'), index=False)
    print(f"  Best config: {best_name} (avg imp: {best_avg:+.1f}%)")
    print(f"  Saved gat_results_leakfree.csv ({len(best_df)} rows)")

print(f"\n[DONE] {time.time()-t0:.1f}s")
