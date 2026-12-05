# -*- coding: utf-8 -*-
"""
27c_per_model_quantiles_ili.py

Build PER-MODEL quantile cache for old FluSight (2010-2017) ILI data.
Needed for subset-MC WIS evaluation.

Extracts quantiles from each component model's Bin distribution (same logic
as 27b_old_build_quantiles.py) but preserves per-model rows instead of
averaging to ensemble.

Output: old_flusight/per_model_quantiles_ili.parquet
  Columns: model, season, model_week, calendar_week, location, horizon,
           q0.01 ... q0.99, target_value
"""
import os, sys, json, glob, time
sys.stdout.reconfigure(line_buffering=True)
import pandas as pd
import numpy as np
from epiweeks import Year

COMP_DIR = os.environ.get("STS_ILI_COMPONENT_DIR", os.path.join(os.environ.get("STS_ILI_ARCHIVE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cdc-flusight-ensemble")), "model-forecasts", "component-models"))
OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')

QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
               0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
               0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QC = [f"q{q}" for q in QL]
TARGET_MAP = {'1 wk ahead': 0, '2 wk ahead': 1, '3 wk ahead': 2, '4 wk ahead': 3}

def parse_ew(fn):
    b = os.path.basename(fn); p = b.split('-')
    return int(p[0].replace('EW','')), int(p[1])

def ew_to_season(ew, y):
    if ew >= 40: return f"{y}/{y+1}"
    if ew <= 20: return f"{y-1}/{y}"
    return None

def ew_to_model_week(ew, y):
    # week number within the season as in the archive (Model.Week): the weeks after New Year continue from the last
    # MMWR week of the first calendar year, which has 53 weeks in 2014 and 52 in the other seasons
    return ew if ew >= 40 else ew + Year(y - 1).totalweeks()

def bins_to_q(starts, ends, probs, levels):
    cdf = np.concatenate([[0], np.cumsum(probs)])
    b = np.concatenate([starts, [ends[-1]]])
    out = np.zeros(len(levels))
    for i, q in enumerate(levels):
        idx = np.searchsorted(cdf, q, side='right') - 1
        idx = max(0, min(idx, len(probs) - 1))
        lo, hi = cdf[idx], cdf[idx+1]
        frac = (q - lo) / (hi - lo) if hi > lo else 0.5
        out[i] = b[idx] + frac * (b[idx+1] - b[idx])
    return out

with open(os.path.join(OUT_DIR, 'old_config.json')) as f:
    config = json.load(f)
MODELS = config['models']; SEASONS = config['seasons']; LOCATIONS = config['locations']
print(f"{len(MODELS)} models, {len(SEASONS)} seasons, {len(LOCATIONS)} locations")

t0 = time.time()
rows = []
for model in MODELS:
    d = os.path.join(COMP_DIR, model)
    if not os.path.isdir(d):
        print(f"  missing: {model}"); continue
    csvs = sorted(glob.glob(os.path.join(d, "*.csv")))
    n = 0
    for fp in csvs:
        ew, year = parse_ew(fp)
        s = ew_to_season(ew, year)
        if s is None or s not in SEASONS: continue
        mw = ew_to_model_week(ew, year)
        try: df = pd.read_csv(fp)
        except: continue
        lc = 'Location' if 'Location' in df.columns else 'location'
        tc = 'Target' if 'Target' in df.columns else 'target'
        yc = 'Type' if 'Type' in df.columns else 'type'
        vc = 'Value' if 'Value' in df.columns else 'value'
        sc = 'Bin_start_incl' if 'Bin_start_incl' in df.columns else 'bin_start_incl'
        ec = 'Bin_end_notincl' if 'Bin_end_notincl' in df.columns else 'bin_end_notincl'
        for tname, h in TARGET_MAP.items():
            for loc in LOCATIONS:
                bb = df[(df[lc]==loc) & (df[tc]==tname) & (df[yc]=='Bin')].copy()
                if len(bb)==0: continue
                bb[sc] = pd.to_numeric(bb[sc], errors='coerce')
                bb[ec] = pd.to_numeric(bb[ec], errors='coerce')
                bb[vc] = pd.to_numeric(bb[vc], errors='coerce')
                bb = bb.dropna(subset=[sc, ec, vc]).sort_values(sc)
                ps = bb[vc].sum()
                if ps < 0.9 or ps > 1.1: continue
                bb[vc] = bb[vc] / ps
                qs = bins_to_q(bb[sc].values, bb[ec].values, bb[vc].values, QL)
                r = {'model': model, 'season': s, 'model_week': mw,
                     'calendar_week': ew, 'location': loc, 'horizon': h}
                for qi, qn in enumerate(QC):
                    r[qn] = qs[qi]
                rows.append(r)
        n += 1
    print(f"  {model}: {n} files ({time.time()-t0:.0f}s elapsed)")

pm = pd.DataFrame(rows)
print(f"\nTotal rows: {len(pm):,}")

# Merge target values
prep = pd.read_parquet(os.path.join(OUT_DIR, 'old_flusight_prepared.parquet'))
tgt = prep[['season','model_week','location','horizon','target_value']].drop_duplicates(
    subset=['season','model_week','location','horizon'])
pm = pm.merge(tgt, on=['season','model_week','location','horizon'], how='inner')
print(f"After target merge: {len(pm):,}")

out = os.path.join(OUT_DIR, 'per_model_quantiles_ili.parquet')
pm.to_parquet(out, index=False)
print(f"Saved {out}, shape={pm.shape}")
print(f"[DONE] {time.time()-t0:.0f}s")
