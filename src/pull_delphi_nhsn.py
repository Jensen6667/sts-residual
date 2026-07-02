# -*- coding: utf-8 -*-
"""Pull Delphi Epidata NHSN flu hospital admissions issue (revision) history
for the STS-Residual realtime/backfill experiment.

Signal `confirmed_admissions_flu_ew` (NHSN), US-national + all states, seasons
2024-25 and 2025-26. Full issue history -> reconstruct each target week's value
as known at any past forecast date (as_of) and its first-released value.
Weekly signal: time_values / issues are EPIWEEKS (YYYYWW), not dates.

Keyless Delphi is rate-limited (~60 req/hr -> HTTP 429). Set a free key:
    DELPHI_API_KEY=xxxx python pull_delphi_nhsn.py
Resumable + incremental: geos already in the CSV are skipped; rows flush per geo.

Output: data/nhsn_realtime.csv  (+ .parquet if pandas available)
"""
import os, sys, json, time, csv, urllib.request
sys.stdout.reconfigure(line_buffering=True)

BASE = "https://api.delphi.cmu.edu/epidata/covidcast/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "nhsn_realtime")
SIGNAL = "confirmed_admissions_flu_ew"
SEASONS = {"2024-25": ("202440", "202530"), "2025-26": ("202540", "202626")}
ISSUE_MAX = "202626"
API_KEY = os.environ.get("DELPHI_API_KEY", "").strip()
DELAY = float(os.environ.get("DELPHI_DELAY", "0.5"))
COLS = ["geo_type", "geo_value", "time_value", "issue", "lag", "value",
        "stderr", "sample_size"]


def q(**params):
    params.setdefault("data_source", "nhsn")
    params.setdefault("time_type", "week")
    if API_KEY:
        params["api_key"] = API_KEY
    url = BASE + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    for a in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            print("   retry", a, repr(e))
            time.sleep(3 + 5 * a)
    return {"result": -1, "message": "failed", "epidata": []}


print(f"API key: {'set' if API_KEY else 'NONE (keyless, will hit 429 ~60 req)'}")

# resume: geos already saved
csvpath = OUT + ".csv"
done = set()
if os.path.exists(csvpath):
    with open(csvpath) as f:
        for row in csv.DictReader(f):
            done.add(row["geo_value"])
    print(f"resume: {len(done)} geos already saved -> skipping them")

# discover states
r0 = q(signals=SIGNAL, geo_type="state", geo_values="*", time_values="202506")
states = sorted({d["geo_value"] for d in (r0.get("epidata") or [])})
print(f"states found: {len(states)}")
geos = [("nation", "us")] + [("state", s) for s in states]

newfile = not os.path.exists(csvpath)
fout = open(csvpath, "a", newline="")
writer = csv.DictWriter(fout, fieldnames=COLS)
if newfile:
    writer.writeheader()

new_geos = 0
for geo_type, gv in geos:
    if gv in done:
        continue
    got = []
    for season, (t0, t1) in SEASONS.items():
        r = q(signals=SIGNAL, geo_type=geo_type, geo_values=gv,
              time_values=f"{t0}-{t1}", issues=f"{t0}-{ISSUE_MAX}")
        ep = r.get("epidata") or []
        if r.get("result") != 1:
            print(f"  !! {geo_type}/{gv} {season}: result={r.get('result')} "
                  f"msg={r.get('message')}")
        got += ep
        time.sleep(DELAY)
    for d in got:
        d["geo_type"] = geo_type
        writer.writerow({c: d.get(c) for c in COLS})
    fout.flush()
    new_geos += 1
    print(f"{geo_type}/{gv}: +{len(got)} rows")
fout.close()
print(f"done. {new_geos} new geos this run. CSV: {csvpath}")

# rebuild parquet from full CSV
try:
    import pandas as pd
    df = pd.read_csv(csvpath).drop_duplicates(
        ["geo_type", "geo_value", "time_value", "issue"])
    df.to_parquet(OUT + ".parquet", index=False)
    print(f"parquet: {OUT}.parquet  shape={df.shape}  geos={df.geo_value.nunique()}")
except Exception as e:
    print("parquet skipped:", repr(e))
