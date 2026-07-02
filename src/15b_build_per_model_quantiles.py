# -*- coding: utf-8 -*-
"""
15b_build_per_model_quantiles.py
Build per-model quantile parquet (cache for subset WIS experiments).

Unlike 15_build_quantile_ensemble.py which averages across models,
this preserves the per-model breakdown so subsets can be aggregated on the fly.

Output: data/per_model_quantiles.parquet
  Columns: model, reference_date, horizon, target_end_date, location, target_value,
           q0.01, q0.025, ..., q0.975, q0.99
"""
import os, sys, glob, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS, DATA_DIR, RAW_OUT, TARGET_FILE

QUANTILE_LEVELS = ['0.01','0.025','0.05','0.1','0.15','0.2','0.25',
                   '0.3','0.35','0.4','0.45','0.5','0.55','0.6','0.65',
                   '0.7','0.75','0.8','0.85','0.9','0.95','0.975','0.99']

print("[1/3] Load target...")
target = pd.read_csv(TARGET_FILE)
target["date"] = pd.to_datetime(target["date"])
target["location"] = target["location"].astype(str).str.zfill(2)
tgt = target.set_index(["date", "location"])["value"].to_dict()

print("[2/3] Extract per-model quantile forecasts...")
t0 = time.time()
all_rows = []
for model in MODELS:
    d = os.path.join(RAW_OUT, model)
    csvs = sorted(glob.glob(os.path.join(d, "*.csv")))
    n = 0
    for f in csvs:
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        df["output_type_id"] = df["output_type_id"].astype(str).str.strip()
        q = df[(df["target"] == "wk inc flu hosp") & (df["output_type"] == "quantile") &
               (df["output_type_id"].isin(QUANTILE_LEVELS))].copy()
        if len(q) == 0: continue
        q["model"] = model
        q["reference_date"] = pd.to_datetime(q["reference_date"])
        q["target_end_date"] = pd.to_datetime(q["target_end_date"])
        q["location"] = q["location"].astype(str).str.zfill(2)
        q["value"] = pd.to_numeric(q["value"], errors="coerce")
        q["horizon"] = pd.to_numeric(q["horizon"], errors="coerce").astype(int)
        all_rows.append(q[["model","reference_date","horizon","target_end_date","location","output_type_id","value"]])
        n += 1
    print(f"  {model}: {n} files")

raw = pd.concat(all_rows, ignore_index=True)
print(f"  total raw rows: {len(raw):,}")

print("[3/3] Pivot wide...")
wide = raw.pivot_table(
    index=["model","reference_date","horizon","target_end_date","location"],
    columns="output_type_id", values="value", aggfunc="first"
).reset_index()
q_map = {q: f"q{q}" for q in QUANTILE_LEVELS if q in wide.columns}
wide.rename(columns=q_map, inplace=True)

# Target
wide["target_value"] = wide.apply(
    lambda r: tgt.get((r["target_end_date"], r["location"]), np.nan), axis=1)
wide = wide.dropna(subset=["target_value"])
wide = wide[wide["horizon"].isin([0,1,2,3])]

out = os.path.join(DATA_DIR, "per_model_quantiles.parquet")
wide.to_parquet(out, index=False)
print(f"\nSaved: {out}")
print(f"  shape={wide.shape}, models={wide['model'].nunique()}, dates={wide['reference_date'].nunique()}")
print(f"\n[DONE] {time.time()-t0:.1f}s")
