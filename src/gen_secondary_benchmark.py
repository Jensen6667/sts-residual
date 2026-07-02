# -*- coding: utf-8 -*-
"""Secondary hospi benchmark: STS-Residual correction applied to AND evaluated
against the equal-weight mean of the 12 selected models (not the official
FluSight-ensemble). WIS/MAE via shifted quantiles, pooled + national."""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
               0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
               0.95, 0.975, 0.99])
QC = [f"q{q}" for q in QL]
MED = 11
PAIRS = [(i, 22 - i) for i in range(11)]


def wis(Q, y):
    w = 0.5 * np.abs(Q[:, MED] - y)
    for i, j in PAIRS:
        a = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, j]
        w = w + (a / 2) * ((hi - lo) + (2 / a) * np.maximum(0, lo - y)
                           + (2 / a) * np.maximum(0, y - hi))
    return w / (len(PAIRS) + 0.5)


own = pd.read_parquet(os.path.join(BASE, "data", "all_quantile_forecasts.parquet"))
own["reference_date"] = pd.to_datetime(own["reference_date"])
own["location"] = own["location"].astype(str).str.zfill(2)
bl = pd.read_csv(os.path.join(BASE, "correction", "blend_3way_results_honest.csv"))
bl = bl[["reference_date", "horizon", "location", "blend_correction"]]
bl["reference_date"] = pd.to_datetime(bl["reference_date"])
bl["location"] = bl["location"].astype(str).str.zfill(2)

m = own.merge(bl, on=["reference_date", "horizon", "location"], how="inner")
Qo = m[QC].values.astype(float)
Qc = np.maximum.accumulate(
    np.clip(Qo + m["blend_correction"].values[:, None], 0, None), axis=1)
y = m["target_value"].values.astype(float)
m["wis_o"], m["wis_c"] = wis(Qo, y), wis(Qc, y)
m["mae_o"], m["mae_c"] = np.abs(Qo[:, MED] - y), np.abs(Qc[:, MED] - y)

print(f"rows={len(m)}, locations={m.location.nunique()}\n")
for scope, df in [("Pooled (n=53)", m), ("US National", m[m.location == "US"])]:
    g = df.groupby("horizon").agg(
        wo=("wis_o", "mean"), wc=("wis_c", "mean"),
        mo=("mae_o", "mean"), mc=("mae_c", "mean")).reset_index()
    g["WIS_imp%"] = (1 - g.wc / g.wo) * 100
    g["MAE_imp%"] = (1 - g.mc / g.mo) * 100
    print(f"=== {scope} (vs equal-weight mean of 12) ===")
    print(g[["horizon", "WIS_imp%", "MAE_imp%"]].round(1).to_string(index=False))
    print()
