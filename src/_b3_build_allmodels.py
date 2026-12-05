# -*- coding: utf-8 -*-
"""Batch 3: weekly-admission quantile forecasts of EVERY hub model, seasons 2023-24 .. 2025-26 (R2#15 survivorship, R2#19 rank
among submissions, R1#1 Google_SAI-FluEns / MetroCast-ensemble). Source: config.RAW_OUT when the file is there, otherwise
`git show HEAD:model-output/...` in the hub clone config.HUB_CLONE (HEAD must be the commit of SNAPSHOTS.md, 2026-05-22).
Output: data/all_models_quantiles.parquet (model, reference_date, horizon, target_end_date, location, q0.01 .. q0.99).
usage: python _b3_build_allmodels.py"""
import io
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from config import HUB_CLONE as REPO, RAW_OUT as RAW  # noqa: E402
QL = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
OUTP = os.path.join(BASE, 'data', 'all_models_quantiles.parquet')
PART = os.path.join(BASE, 'data', '_allmodels_parts')
os.makedirs(PART, exist_ok=True)


def git(*a, binary=False):
    r = subprocess.run(['git', '-C', REPO] + list(a), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace')[:300])
    return r.stdout if binary else r.stdout.decode('utf-8', 'replace')


files = [p for p in git('ls-tree', '-r', '--name-only', 'HEAD', 'model-output/').splitlines() if p.endswith('.csv') or p.endswith('.parquet')]
todo = []
for p in files:
    name = os.path.basename(p)
    d = name[:10]
    if '2023-10-14' <= d <= '2026-05-23':
        todo.append((os.path.basename(os.path.dirname(p)), d, p))
models = sorted({m for m, _, _ in todo})
print(f"{len(todo)} files of {len(models)} models", flush=True)
t0 = time.time()
n_git = 0
for mi, model in enumerate(models):
    part = os.path.join(PART, model + '.parquet')
    if os.path.exists(part):
        continue
    frames = []
    for m, d, p in todo:
        if m != model:
            continue
        local = os.path.join(RAW, model, os.path.basename(p))
        try:
            if os.path.exists(local) and p.endswith('.csv'):
                df = pd.read_csv(local, dtype={'location': str, 'output_type_id': str}, low_memory=False)
            else:
                raw = git('show', 'HEAD:' + p, binary=True)
                n_git += 1
                df = pd.read_csv(io.BytesIO(raw), dtype={'location': str, 'output_type_id': str}, low_memory=False) if p.endswith('.csv') else pd.read_parquet(io.BytesIO(raw))
        except Exception as ex:
            print('  skip', p, str(ex)[:80], flush=True)
            continue
        df = df[(df['target'] == 'wk inc flu hosp') & (df['output_type'] == 'quantile')]
        if df.empty:
            continue
        df = df.assign(horizon=pd.to_numeric(df['horizon'], errors='coerce'), tau=pd.to_numeric(df['output_type_id'], errors='coerce').round(3),
                       value=pd.to_numeric(df['value'], errors='coerce'))
        df = df[df['horizon'].isin([0, 1, 2, 3]) & df['tau'].isin(QL)]
        if df.empty:
            continue
        df['location'] = df['location'].astype(str).str.zfill(2)
        w = df.pivot_table(index=['reference_date', 'horizon', 'target_end_date', 'location'], columns='tau', values='value', aggfunc='first').reindex(columns=QL)
        w.columns = [f'q{q}' for q in QL]
        w = w.dropna().reset_index()
        for dc in ('reference_date', 'target_end_date'):
            w[dc] = pd.to_datetime(w[dc]).dt.strftime('%Y-%m-%d')
        w['location'] = w['location'].astype(str)
        w.insert(0, 'model', model)
        frames.append(w)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(part, index=False)
    else:
        pd.DataFrame(columns=['model']).to_parquet(part, index=False)
    print(f"[{mi + 1}/{len(models)}] {model}: {sum(len(f) for f in frames)} rows; git fetches so far {n_git}; {time.time() - t0:.0f}s", flush=True)
parts = [pd.read_parquet(os.path.join(PART, m + '.parquet')) for m in models]
allq = pd.concat([p for p in parts if len(p)], ignore_index=True)
allq['reference_date'] = pd.to_datetime(allq['reference_date'])
allq['target_end_date'] = pd.to_datetime(allq['target_end_date'])
allq['horizon'] = allq['horizon'].astype(int)
allq.to_parquet(OUTP, index=False)
print(f"saved {OUTP}: {len(allq)} rows, {allq['model'].nunique()} models, {allq['reference_date'].min().date()}..{allq['reference_date'].max().date()}; {time.time() - t0:.0f}s")
