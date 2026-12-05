# -*- coding: utf-8 -*-
"""
29_old_lstm.py
LSTM error correction on old FluSight data (2010-2017).

Same approach as 16_lstm_tuning.py but adapted for old FluSight format.
21 models' cross-model errors as features, per-season sequence building.
Evaluation: 7-fold LOSO with val = temporally closest season.
"""

import os, sys, json, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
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
# 1. Load data
# ============================================================
print("[1/5] Loading data...")
t0 = time.time()

merged = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)

MODELS = config['models']
SEASONS = config['seasons']
LOCATIONS = config['locations']
FEATURE_COLS = config['feature_cols']
N_FEATURES = config['n_features']

print(f"  {len(merged):,} rows, {N_FEATURES} features")


# ============================================================
# 2. Sequence building (within each season)
# ============================================================
def get_val_season(test_season):
    """Pick val season: temporally closest to test, preferring previous."""
    idx = SEASONS.index(test_season)
    remaining = [s for s in SEASONS if s != test_season]
    # Previous season if available
    if idx > 0:
        return SEASONS[idx - 1]
    # Next season
    return SEASONS[idx + 1]


def build_sequences(data, lookback):
    """Build sequences within each (location, horizon, season)."""
    X_list, y_list, meta_list = [], [], []
    for (loc, h, season), group in data.groupby(['location', 'horizon', 'season']):
        group = group.sort_values('model_week').reset_index(drop=True)
        feats = group[FEATURE_COLS].values
        targets = group['rel_error'].values
        scales = group['scale'].values
        mweeks = group['model_week'].values
        ens_vals = group['ensemble_value'].values
        target_vals = group['target_value'].values
        ens_errors = group['ensemble_error'].values

        shift = int(h) + 1   # leak-free: lookback shifted back by h+1 weeks
        start_i = lookback + shift - 1
        for i in range(start_i, len(group)):
            lo = i - shift - lookback + 1
            hi = i - shift + 1
            X_list.append(feats[lo:hi])
            y_list.append(targets[i])
            meta_list.append({
                'location': loc, 'horizon': h, 'season': season,
                'model_week': mweeks[i], 'scale': scales[i],
                'ensemble_value': ens_vals[i], 'target_value': target_vals[i],
                'ensemble_error': ens_errors[i],
            })
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), meta_list


# ============================================================
# 3. Models
# ============================================================
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=1, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 16), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


def train_model(model, X_train, y_train, X_val=None, y_val=None,
                epochs=300, lr=1e-3, batch_size=256, patience=30):
    """Train with optional early stopping on validation set."""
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
            pred = model(bx)
            loss = nn.MSELoss()(pred, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        scheduler.step(total_loss / len(X_train))

        if use_val:
            model.eval()
            with torch.no_grad():
                val_loss = nn.MSELoss()(model(X_v), y_v).item()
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


def predict_model(model, X_test):
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test).to(DEVICE)
        preds = []
        for i in range(0, len(X_t), 4096):
            preds.append(model(X_t[i:i+4096]).cpu().numpy())
        return np.concatenate(preds)


# ============================================================
# 4. Configs
# ============================================================
CONFIGS = [
    ('LSTM_h32_l4',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 4, 300),
    ('LSTM_h32_l6',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 6, 300),
    ('LSTM_h64_l4',  LSTMModel, {'hidden_dim': 64, 'num_layers': 1, 'dropout': 0.1}, 4, 300),
    ('LSTM_h64_l6',  LSTMModel, {'hidden_dim': 64, 'num_layers': 1, 'dropout': 0.1}, 6, 300),
    ('LSTM_h32_2L_l4', LSTMModel, {'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.2}, 4, 300),
    ('LSTM_h32_2L_l6', LSTMModel, {'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.2}, 6, 300),
    ('LSTM_h32_l3',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 3, 300),
    ('LSTM_h32_l8',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 8, 300),
    ('GRU_h32_l4',   GRUModel,  {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 4, 300),
    ('GRU_h32_l6',   GRUModel,  {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 6, 300),
]


# ============================================================
# 5. LOSO evaluation
# ============================================================
_FIX = os.environ.get("STS_ILI_LSTM_CONFIG", "")
if _FIX:
    CONFIGS = [c for c in CONFIGS if c[0] == _FIX]
    assert CONFIGS, f"unknown STS_ILI_LSTM_CONFIG {_FIX}"
print(f"\n[2/5] Running {CV_MODE} evaluation for {len(CONFIGS)} configs...")

all_config_results = {}
summary_rows = []

for config_name, model_cls, model_kwargs, lookback, n_epochs in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Config: {config_name} (lookback={lookback})")
    print(f"{'='*60}")

    config_results = []

    # Build sequences once per lookback
    X_all, y_all, meta_all = build_sequences(merged, lookback)
    print(f"  Total sequences: {len(X_all)}")

    for test_season in SEASONS:
        fm = fold_masks(meta_all, test_season)
        if fm is None:
            continue
        train_mask, val_mask, test_mask, val_season = fm

        if train_mask.sum() < 10 or test_mask.sum() < 5:
            continue

        model = model_cls(N_FEATURES, **model_kwargs).to(DEVICE)
        model = train_model(model, X_all[train_mask], y_all[train_mask],
                          X_all[val_mask] if val_mask.any() else None, y_all[val_mask] if val_mask.any() else None,
                          epochs=n_epochs, lr=1e-3, patience=30)
        preds = predict_model(model, X_all[test_mask])
        counter = -preds

        test_meta = [meta_all[i] for i in range(len(meta_all)) if test_mask[i]]
        test_df = pd.DataFrame(test_meta)
        test_df['counter_rel'] = counter
        test_df['counter_raw'] = test_df['counter_rel'] * test_df['scale']
        test_df['corrected'] = (test_df['ensemble_value'] + test_df['counter_raw']).clip(lower=0)
        test_df['corrected_error'] = test_df['corrected'] - test_df['target_value']
        config_results.append(test_df)

        print(f"  Test={test_season}, Val={val_season} done")

    if config_results:
        rdf = pd.concat(config_results, ignore_index=True)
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
# 6. Summary
# ============================================================
print(f"\n{'='*60}")
print(f"[3/5] SUMMARY: All configs vs uncorrected ensemble")
print(f"{'='*60}")

sdf = pd.DataFrame(summary_rows)

print(f"\n  {'Config':<22s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 54)
for cn in [c[0] for c in CONFIGS]:
    if cn not in all_config_results:
        continue
    vals = []
    for h in [0, 1, 2, 3]:
        row = sdf[(sdf['config'] == cn) & (sdf['horizon'] == h)]
        vals.append(f"{row['imp_vs_ens'].values[0]:+.1f}%" if len(row) > 0 else "N/A")
    print(f"  {cn:<22s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

# Best per horizon
print(f"\n[4/5] Best config per horizon:")
best_combined = []
for h in [0, 1, 2, 3]:
    h_rows = sdf[sdf['horizon'] == h]
    if len(h_rows) > 0:
        best = h_rows.loc[h_rows['mae'].idxmin()]
        print(f"  h{h}: {best['config']} (MAE={best['mae']:.3f}, {best['imp_vs_ens']:+.1f}%)")
        best_rdf = all_config_results[best['config']]
        best_combined.append(best_rdf[best_rdf['horizon'] == h])

# ============================================================
# 7. Save best results
# ============================================================
print(f"\n[5/5] Saving...")

if best_combined:
    best_df = pd.concat(best_combined, ignore_index=True)
    best_df.to_csv(os.path.join(RES_DIR, 'lstm_best_results_leakfree.csv'), index=False)
    print(f"  Saved lstm_best_results_leakfree.csv ({len(best_df)} rows)")

sdf.to_csv(os.path.join(RES_DIR, 'lstm_tuning_summary_leakfree.csv'), index=False)
print(f"  Saved lstm_tuning_summary_leakfree.csv")

print(f"\n[DONE] {time.time()-t0:.1f}s")
