# -*- coding: utf-8 -*-
"""
16_lstm_tuning.py
Extended LSTM tuning + alternative time series methods.

Tasks:
  1. LSTM with broader hyperparameter search (lookback, hidden_dim, num_layers, lr)
  2. GRU as alternative
  3. Simple MLP baseline

All use the same cross-model features as 13_lstm_counter_error.py.
"""

import os, sys, time, json
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from epiweeks import Week

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, DATA_DIR, assign_scale

OUT_DIR = os.path.join(os.path.dirname(__file__), 'correction')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")

# ============================================================
# 1. Load and prepare data (same as 13)
# ============================================================
print("[1/5] Loading data...")
t0 = time.time()
df = pd.read_parquet(os.path.join(DATA_DIR, 'all_forecasts_with_errors.parquet'))
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
df['epiweek'] = df['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)

def assign_season(date):
    if date.month >= 10: return f"{date.year}-{date.year+1-2000:02d}"
    elif date.month <= 5: return f"{date.year-1}-{date.year-2000:02d}"
    else: return f"{date.year}-{date.year-2000:02d}"

df['season'] = df['reference_date'].apply(assign_season)
seasons = sorted(df['season'].unique())

INPUT_MODELS = [m for m in MODELS if m != 'FluSight-ensemble']

ens = df.groupby(['reference_date', 'horizon', 'location', 'season']).agg(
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
print(f"  Features: {N_FEATURES}, Rows: {len(merged):,}")

# ============================================================
# 2. Sequence building
# ============================================================
def build_sequences(data, lookback):
    X_list, y_list, meta_list = [], [], []
    for (loc, h), group in data.groupby(['location', 'horizon']):
        group = group.sort_values('reference_date').reset_index(drop=True)
        feats = group[FEATURE_COLS].values
        targets = group['rel_error'].values
        scales = group['scale'].values
        dates = group['reference_date'].values
        seasons_arr = group['season'].values
        ens_means = group['ensemble_mean'].values
        target_vals = group['target_value'].values
        ens_errors = group['ensemble_error'].values
        for i in range(lookback, len(group)):
            X_list.append(feats[i-lookback:i])
            y_list.append(targets[i])
            meta_list.append({
                'location': loc, 'horizon': h, 'season': seasons_arr[i],
                'reference_date': dates[i], 'scale': scales[i],
                'ensemble_mean': ens_means[i], 'target_value': target_vals[i],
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


class MLPModel(nn.Module):
    """Flatten sequence and use MLP."""
    def __init__(self, input_dim, seq_len, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * seq_len, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x.reshape(x.size(0), -1)).squeeze(-1)


def train_model(model, X_train, y_train, epochs=200, lr=1e-3, batch_size=256):
    X_t = torch.FloatTensor(X_train).to(DEVICE)
    y_t = torch.FloatTensor(y_train).to(DEVICE)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)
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
# 4. Hyperparameter configs
# ============================================================
CONFIGS = [
    # (name, model_class, kwargs, lookbacks, epochs)
    ('LSTM_h32_l4',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, [4], 300),
    ('LSTM_h32_l6',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, [6], 300),
    ('LSTM_h64_l4',  LSTMModel, {'hidden_dim': 64, 'num_layers': 1, 'dropout': 0.1}, [4], 300),
    ('LSTM_h64_l6',  LSTMModel, {'hidden_dim': 64, 'num_layers': 1, 'dropout': 0.1}, [6], 300),
    ('LSTM_h32_2L_l4', LSTMModel, {'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.2}, [4], 300),
    ('LSTM_h32_2L_l6', LSTMModel, {'hidden_dim': 32, 'num_layers': 2, 'dropout': 0.2}, [6], 300),
    ('LSTM_h32_l3',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, [3], 300),
    ('LSTM_h32_l8',  LSTMModel, {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, [8], 300),
    ('GRU_h32_l4',   GRUModel,  {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, [4], 300),
    ('GRU_h32_l6',   GRUModel,  {'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.1}, [6], 300),
    ('GRU_h64_l4',   GRUModel,  {'hidden_dim': 64, 'num_layers': 1, 'dropout': 0.1}, [4], 300),
    ('MLP_l4',       MLPModel,  {'hidden_dim': 64, 'dropout': 0.1}, [4], 300),
    ('MLP_l6',       MLPModel,  {'hidden_dim': 64, 'dropout': 0.1}, [6], 300),
]

# ============================================================
# 5. LOSO evaluation
# ============================================================
print("\n[2/5] Running LOSO evaluation for all configs...")

all_config_results = {}

for config_name, model_cls, model_kwargs, lookbacks, n_epochs in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Config: {config_name}")
    print(f"{'='*60}")

    config_results = []
    lb = lookbacks[0]

    for test_season in seasons:
        for h in [0, 1, 2, 3]:
            h_data = merged[merged['horizon'] == h].copy()
            X_all, y_all, meta_all = build_sequences(h_data, lb)

            train_mask = np.array([m['season'] != test_season for m in meta_all])
            test_mask = ~train_mask

            if train_mask.sum() < 10 or test_mask.sum() < 5:
                continue

            if model_cls == MLPModel:
                model = model_cls(N_FEATURES, lb, **model_kwargs).to(DEVICE)
            else:
                model = model_cls(N_FEATURES, **model_kwargs).to(DEVICE)

            model = train_model(model, X_all[train_mask], y_all[train_mask],
                              epochs=n_epochs, lr=1e-3)
            preds = predict_model(model, X_all[test_mask])
            counter = -preds

            test_meta = [meta_all[i] for i in range(len(meta_all)) if test_mask[i]]
            test_df = pd.DataFrame(test_meta)
            test_df['counter_rel'] = counter
            test_df['counter_raw'] = test_df['counter_rel'] * test_df['scale']
            test_df['corrected'] = (test_df['ensemble_mean'] + test_df['counter_raw']).clip(lower=0)
            test_df['corrected_error'] = test_df['corrected'] - test_df['target_value']
            config_results.append(test_df)

        print(f"  Test={test_season} done")

    if config_results:
        rdf = pd.concat(config_results, ignore_index=True)
        all_config_results[config_name] = rdf

        # Quick eval
        for h in [0, 1, 2, 3]:
            hd = rdf[rdf['horizon'] == h]
            if len(hd) == 0:
                continue
            loc_corr = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()

            fe = df[(df['model'] == 'FluSight-ensemble') & (df['horizon'] == h)]
            fe_matched = fe.merge(hd[['reference_date', 'location']].drop_duplicates(),
                                  on=['reference_date', 'location'])
            fe_locavg = fe_matched.groupby('location')['error'].apply(
                lambda x: x.abs().mean()).mean() if len(fe_matched) > 0 else float('nan')
            imp_fe = (fe_locavg - loc_corr) / fe_locavg * 100 if not np.isnan(fe_locavg) else float('nan')
            print(f"  h{h}: MAE={loc_corr:.1f}, vs FE ({imp_fe:+.1f}%)")


# ============================================================
# 6. Summary comparison
# ============================================================
print("\n" + "=" * 60)
print("[3/5] SUMMARY: All configurations vs FluSight-ensemble")
print("=" * 60)

summary_rows = []
for config_name, rdf in all_config_results.items():
    for h in [0, 1, 2, 3]:
        hd = rdf[rdf['horizon'] == h]
        if len(hd) == 0:
            continue
        loc_corr = hd.groupby('location')['corrected_error'].apply(lambda x: x.abs().mean()).mean()

        fe = df[(df['model'] == 'FluSight-ensemble') & (df['horizon'] == h)]
        fe_matched = fe.merge(hd[['reference_date', 'location']].drop_duplicates(),
                              on=['reference_date', 'location'])
        fe_locavg = fe_matched.groupby('location')['error'].apply(
            lambda x: x.abs().mean()).mean() if len(fe_matched) > 0 else float('nan')
        imp_fe = (fe_locavg - loc_corr) / fe_locavg * 100 if not np.isnan(fe_locavg) else float('nan')

        summary_rows.append({
            'config': config_name, 'horizon': h,
            'mae': loc_corr, 'fe_mae': fe_locavg, 'imp_vs_fe': imp_fe
        })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_DIR, 'tuning_summary.csv'), index=False)

# Print best per horizon
print(f"\n  {'Config':<22s} {'h0':>8s} {'h1':>8s} {'h2':>8s} {'h3':>8s}")
print("  " + "-" * 54)
for config_name in all_config_results:
    vals = []
    for h in [0, 1, 2, 3]:
        row = summary_df[(summary_df['config'] == config_name) & (summary_df['horizon'] == h)]
        if len(row) > 0:
            vals.append(f"{row['imp_vs_fe'].values[0]:+.1f}%")
        else:
            vals.append("N/A")
    print(f"  {config_name:<22s} {vals[0]:>8s} {vals[1]:>8s} {vals[2]:>8s} {vals[3]:>8s}")

# Best per horizon
print("\n  Best per horizon:")
for h in [0, 1, 2, 3]:
    h_rows = summary_df[summary_df['horizon'] == h]
    if len(h_rows) > 0:
        best = h_rows.loc[h_rows['mae'].idxmin()]
        print(f"  h{h}: {best['config']} (MAE={best['mae']:.1f}, vs FE {best['imp_vs_fe']:+.1f}%)")


# ============================================================
# 7. Save best model results
# ============================================================
print("\n[4/5] Saving best model results...")

# Find best config per horizon and combine
best_combined = []
for h in [0, 1, 2, 3]:
    h_rows = summary_df[summary_df['horizon'] == h]
    if len(h_rows) > 0:
        best_config = h_rows.loc[h_rows['mae'].idxmin(), 'config']
        best_rdf = all_config_results[best_config]
        best_combined.append(best_rdf[best_rdf['horizon'] == h])
        print(f"  h{h}: using {best_config}")

if best_combined:
    best_df = pd.concat(best_combined, ignore_index=True)
    best_df.to_csv(os.path.join(OUT_DIR, 'best_tuned_results.csv'), index=False)
    print(f"  Saved best_tuned_results.csv ({len(best_df)} rows)")


# ============================================================
# 8. Comparison plot
# ============================================================
print("\n[5/5] Generating comparison plot...")

fig, axes = plt.subplots(1, 4, figsize=(20, 6))
for idx, h in enumerate([0, 1, 2, 3]):
    ax = axes[idx]
    h_rows = summary_df[summary_df['horizon'] == h].sort_values('imp_vs_fe', ascending=False)
    if len(h_rows) == 0:
        continue

    colors = ['#e74c3c' if 'LSTM' in c else '#3498db' if 'GRU' in c else '#2ecc71'
              for c in h_rows['config']]
    bars = ax.barh(range(len(h_rows)), h_rows['imp_vs_fe'].values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(h_rows)))
    ax.set_yticklabels(h_rows['config'].values, fontsize=8)
    ax.set_xlabel('% Improvement vs FluSight-ensemble')
    ax.set_title(f'Horizon {h}')
    ax.axvline(0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='x')

plt.suptitle('Model Tuning: % Improvement vs FluSight-ensemble by Horizon', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'tuning_comparison.png'), dpi=150)
plt.close()
print("  Saved tuning_comparison.png")

print(f"\n[DONE] {time.time()-t0:.1f}s")
