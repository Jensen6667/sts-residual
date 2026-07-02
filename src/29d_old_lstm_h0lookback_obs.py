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

# OBSERVATION-ENHANCED FEATURES (per advisor):
# Add normalized observed target_value + week-over-week delta as direct
# epidemic-state signal. Observable at any future issue date (no leak).
merged['target_rel'] = merged['target_value'] / merged['scale']
merged = merged.sort_values(['location', 'horizon', 'model_week']).reset_index(drop=True)
merged['target_lag1_rel'] = merged.groupby(['location', 'horizon'])['target_rel'].shift(1).fillna(0)
merged['target_delta_rel'] = (merged['target_rel'] - merged['target_lag1_rel']).fillna(0)
FEATURE_COLS = list(FEATURE_COLS) + ['target_rel', 'target_delta_rel']
N_FEATURES = len(FEATURE_COLS)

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
    """LEAK-FREE via h=0 lookback features for all horizons.

    For each prediction row (loc, h, season, model_week=T), the LSTM input
    is the past L rows of h=0 features at (loc, season, model_week < T).
    """
    X_list, y_list, meta_list = [], [], []
    # Pre-extract h=0 features per (location, season) for fast lookup
    h0_index = {}
    for (loc, season), g in data[data['horizon'] == 0].groupby(['location', 'season']):
        g = g.sort_values('model_week').reset_index(drop=True)
        h0_index[(loc, season)] = {
            'mweeks': g['model_week'].values,
            'feats': g[FEATURE_COLS].values,
        }
    for (loc, h, season), group in data.groupby(['location', 'horizon', 'season']):
        group = group.sort_values('model_week').reset_index(drop=True)
        targets = group['rel_error'].values
        scales = group['scale'].values
        mweeks = group['model_week'].values
        ens_vals = group['ensemble_value'].values
        target_vals = group['target_value'].values
        ens_errors = group['ensemble_error'].values

        h0 = h0_index.get((loc, season))
        if h0 is None or len(h0['mweeks']) < lookback + 1:
            continue
        h0_mw = h0['mweeks']; h0_feats = h0['feats']

        for i in range(len(group)):
            T = mweeks[i]
            sel = np.where(h0_mw < T)[0]
            if len(sel) < lookback:
                continue
            sel_idx = sel[-lookback:]
            X_list.append(h0_feats[sel_idx])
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
    # Trimmed for quick check: only main paper LSTM config.
    ('LSTM_h32_l4',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, 4, 300),
]


# ============================================================
# 5. LOSO evaluation
# ============================================================
print(f"\n[2/5] Running LOSO evaluation for {len(CONFIGS)} configs...")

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
        val_season = get_val_season(test_season)

        train_mask = np.array([m['season'] not in [test_season, val_season] for m in meta_all])
        val_mask = np.array([m['season'] == val_season for m in meta_all])
        test_mask = np.array([m['season'] == test_season for m in meta_all])

        if train_mask.sum() < 10 or test_mask.sum() < 5:
            continue

        model = model_cls(N_FEATURES, **model_kwargs).to(DEVICE)
        model = train_model(model, X_all[train_mask], y_all[train_mask],
                          X_all[val_mask], y_all[val_mask],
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
    best_df.to_csv(os.path.join(OUT_DIR, 'lstm_best_results_h0lookback_obs.csv'), index=False)
    print(f"  Saved lstm_best_results_h0lookback_obs.csv ({len(best_df)} rows)")

sdf.to_csv(os.path.join(OUT_DIR, 'lstm_tuning_summary_h0lookback_obs.csv'), index=False)
print(f"  Saved lstm_tuning_summary_h0lookback_obs.csv")

print(f"\n[DONE] {time.time()-t0:.1f}s")
