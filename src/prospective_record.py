# -*- coding: utf-8 -*-
"""Prospective record of the 2026-27 season (reported during peer review; not a table of the paper): the two files submitted every week to the CDC
FluSight forecast hub, CU-STS_base (the uncorrected base forecast) and CU-STS_Residual (the same forecast after the
STS-Residual shift), scored against one snapshot of the hub's target data.

Reads the hub files of the 2026-27 season (config.HUB_LIVE, environment variable STS_HUB_LIVE; `bash fetch_inputs.sh live`
exports them from the hub at the commit given in SNAPSHOTS.md; any checkout of the hub with these paths works):
  model-output/CU-STS_base/<reference date>-CU-STS_base.csv
  model-output/CU-STS_Residual/<reference date>-CU-STS_Residual.csv
  target-data/time-series.csv      every weekly snapshot of the target data (column as_of)
Writes report/prospective_rows.csv, one row per reference date x location x horizon whose target week has been observed
(_r4_build_tables.py formats it as the body of the table), and prints the table.
usage: python prospective_record.py [--asof YYYY-MM-DD] [--last-ref YYYY-MM-DD] [--hub PATH]"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import config

HOSP = "wk inc flu hosp"
QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
FIRST_REF = "2026-10-10"


def wis(Q, y):
    w = 0.5 * np.abs(Q[:, 11] - y)
    for i in range(11):
        al = 2 * QL[i]
        lo, hi = Q[:, i], Q[:, 22 - i]
        w = w + (al / 2) * ((hi - lo) + (2 / al) * np.maximum(0, lo - y) + (2 / al) * np.maximum(0, y - hi))
    return w / 11.5


def load(hub, ref, model):
    d = pd.read_csv(os.path.join(hub, "model-output", model, f"{ref}-{model}.csv"), dtype={"location": str, "output_type_id": str})
    d = d[(d["target"] == HOSP) & (d["output_type"] == "quantile")].copy()
    d["q"] = d["output_type_id"].astype(float).round(3)
    d["horizon"] = d["horizon"].astype(int)
    p = d.pivot_table(index=["location", "horizon", "target_end_date"], columns="q", values="value")
    return p[[round(q, 3) for q in QL]]


def truth_at(hub, asof=None):
    t = pd.read_csv(os.path.join(hub, "target-data", "time-series.csv"), dtype={"location": str}, na_values=["NA"],
                    usecols=["as_of", "target", "target_end_date", "location", "observation"])
    t = t[t["target"] == HOSP]
    snaps = sorted(t["as_of"].unique())
    snap = asof or snaps[-1]
    if snap not in snaps:
        raise SystemExit(f"no snapshot {snap} in target-data/time-series.csv; the last ones are {snaps[-4:]}")
    s = t[t["as_of"] == snap].dropna(subset=["observation"])
    return snap, s.set_index(["location", "target_end_date"])["observation"].astype(float)


def score(hub, asof=None, last_ref="2026-11-28"):
    snap, truth = truth_at(hub, asof)
    refs = sorted(os.path.basename(f)[:10] for f in glob.glob(os.path.join(hub, "model-output", "CU-STS_base", "*-CU-STS_base.csv")))
    refs = [r for r in refs if FIRST_REF <= r <= last_ref and os.path.exists(os.path.join(hub, "model-output", "CU-STS_Residual", f"{r}-CU-STS_Residual.csv"))]
    rows = []
    for ref in refs:
        b = load(hub, ref, "CU-STS_base")
        c = load(hub, ref, "CU-STS_Residual").reindex(b.index)
        loc, ted = b.index.get_level_values("location"), b.index.get_level_values("target_end_date")
        y = truth.reindex(pd.MultiIndex.from_arrays([loc, ted])).values.astype(float)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        Qb, Qc, yy = b.values.astype(float)[ok], c.values.astype(float)[ok], y[ok]
        f = b.index.to_frame(index=False)[ok].copy()
        f["ref"] = ref
        f["target_value"] = yy
        f["wis_b"], f["wis_c"] = wis(Qb, yy), wis(Qc, yy)
        f["lwis_b"], f["lwis_c"] = wis(np.log1p(np.maximum(Qb, 0)), np.log1p(yy)), wis(np.log1p(np.maximum(Qc, 0)), np.log1p(yy))
        f["ae_b"], f["ae_c"] = np.abs(Qb[:, 11] - yy), np.abs(Qc[:, 11] - yy)
        f["cov95_b"] = ((Qb[:, 1] <= yy) & (yy <= Qb[:, 21])).astype(float)
        f["cov95_c"] = ((Qc[:, 1] <= yy) & (yy <= Qc[:, 21])).astype(float)
        rows.append(f)
    if not rows:
        raise SystemExit(f"no scored forecast: check that {hub} is a checkout of the hub that holds the 2026-27 files")
    return snap, refs, pd.concat(rows, ignore_index=True)


def imp(g, a, b):
    return 100 * (1 - g[a].sum() / g[b].sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None, help="snapshot of the target data (default: the last one in the file)")
    ap.add_argument("--last-ref", default="2026-11-28", help="last reference date scored (the reported record stops at 2026-11-28)")
    ap.add_argument("--hub", default=config.HUB_LIVE, help="folder with model-output/ and target-data/ of cdcepi/FluSight-forecast-hub")
    a = ap.parse_args()
    snap, refs, M = score(a.hub, a.asof, a.last_ref)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report", "prospective_rows.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    M.to_csv(out, index=False)
    print(f"target data as of {snap}; reference dates {refs[0]} .. {refs[-1]} ({len(refs)}); {len(M)} scored rows -> {out}")
    print(f"{'scope':18s} h dates  rows   WIS base  WIS STS  imp%  log-WIS imp%  MAE imp%  95% cov base/STS")
    for name, m in [("Sub-national (52)", M["location"] != "US"), ("National", M["location"] == "US")]:
        for h in range(4):
            g = M[m & (M["horizon"] == h)]
            if len(g) == 0:
                continue
            print(f"{name:18s} {h} {g['ref'].nunique():5d} {len(g):5d} {g['wis_b'].mean():10.1f} {g['wis_c'].mean():8.1f} {imp(g, 'wis_c', 'wis_b'):5.1f} {imp(g, 'lwis_c', 'lwis_b'):13.1f} "
                  f"{imp(g, 'ae_c', 'ae_b'):9.1f}  {100 * g['cov95_b'].mean():.0f}/{100 * g['cov95_c'].mean():.0f}")
