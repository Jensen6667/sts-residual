# -*- coding: utf-8 -*-
"""
47_ili_vs_cw.py
ILI: corrected forecast (CW quantiles + STS-Residual correction trained on EW)
     vs CDC CW (uncorrected). Shift-only, no shrink.
Outputs per-horizon loc-avg WIS, MAE, coverage and improvement %.
"""
import os, sys, time
sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), 'old_flusight')

QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25,
               0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
               0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
Q_COLS = [f'q{q}' for q in QL]
MIDX = int(np.argmin(np.abs(QL - 0.5)))


def wis_one(qs, obs):
    ae = abs(qs[MIDX] - obs)
    alphas, isc = [], []
    for i in range(len(QL)):
        for j in range(i+1, len(QL)):
            a = round(2*min(QL[i], 1-QL[j]), 4)
            if abs(QL[i]-a/2)<1e-6 and abs(QL[j]-(1-a/2))<1e-6:
                lo, hi = qs[i], qs[j]
                isc.append((hi-lo) + (2/a)*max(0,lo-obs) + (2/a)*max(0,obs-hi))
                alphas.append(a)
    if not isc:
        return ae
    v = 0.5*ae
    for a,s in zip(alphas, isc):
        v += (a/2)*s
    return v / (len(alphas)+0.5)


def cov(qs, obs, ci):
    a = 1 - ci
    li = int(np.argmin(np.abs(QL-a/2)))
    ui = int(np.argmin(np.abs(QL-(1-a/2))))
    return 1 if qs[li] <= obs <= qs[ui] else 0


print('[1/3] Loading CW quantiles + S=1 blend correction...')
t0 = time.time()
cw = pd.read_parquet(os.path.join(OUT_DIR, 'cdc_cw_quantiles.parquet'))
# Drop any stale blend_correction column that 34_old_improve_wis.py may have baked in.
if 'blend_correction' in cw.columns:
    cw = cw.drop(columns=['blend_correction'])
print(f'  CW quantiles: {len(cw):,} rows')

blend = pd.read_csv(os.path.join(OUT_DIR, 'blend_3way.csv'))
assert blend['scale'].nunique() == 1 and blend['scale'].iloc[0] == 1.0, \
    'blend_3way.csv is not the S=1 run -- expected EW-trained S=1 correction'
mk = ['season', 'model_week', 'location', 'horizon']
corr = blend[mk + ['blend_correction']]
print(f'  EW-trained corrections (S=1): {len(corr):,} rows')

df = cw.merge(corr, on=mk, how='inner')
print(f'  merged: {len(df):,} rows')

print('\n[2/3] Computing WIS / MAE / coverage...')
rows = []
for _, r in df.iterrows():
    obs = r['target_value']
    base_q = np.array([r[c] for c in Q_COLS], dtype=float)
    base_q = np.clip(base_q, 0, None)
    for i in range(1, len(base_q)):
        base_q[i] = max(base_q[i], base_q[i-1])
    corr_q = np.clip(base_q + r['blend_correction'], 0, None)
    for i in range(1, len(corr_q)):
        corr_q[i] = max(corr_q[i], corr_q[i-1])
    rows.append({
        'horizon': int(r['horizon']), 'location': r['location'],
        'wis_cw':     wis_one(base_q, obs),
        'wis_corr':   wis_one(corr_q, obs),
        'mae_cw':     abs(base_q[MIDX] - obs),
        'mae_corr':   abs(corr_q[MIDX] - obs),
        'cov95_cw':   cov(base_q, obs, 0.95),
        'cov95_corr': cov(corr_q, obs, 0.95),
        'cov50_cw':   cov(base_q, obs, 0.50),
        'cov50_corr': cov(corr_q, obs, 0.50),
    })
res = pd.DataFrame(rows)

print('\n[3/3] Aggregating (location-averaged)...\n')
def la(d, c): return d.groupby('location')[c].mean().mean()
print(f"{'':22}{'h0':>10}{'h1':>10}{'h2':>10}{'h3':>10}")
print('-'*62)
for label, ccw, cco in [('WIS','wis_cw','wis_corr'), ('MAE','mae_cw','mae_corr')]:
    vcw, vco = [], []
    for h in range(4):
        hd = res[res.horizon==h]
        vcw.append(la(hd, ccw)); vco.append(la(hd, cco))
    print(f"{label+' CW (uncorr)':22}" + ''.join(f'{v:>10.4f}' for v in vcw))
    print(f"{label+' Corrected':22}" + ''.join(f'{v:>10.4f}' for v in vco))
    imp = [(c-x)/c*100 for c,x in zip(vcw, vco)]
    print(f"{label+' improvement %':22}" + ''.join(f'{v:>+9.1f}%' for v in imp))
    print()

print(f"{'cov95 CW (uncorr)':22}" + ''.join(
    f"{la(res[res.horizon==h],'cov95_cw')*100:>9.0f}%" for h in range(4)))
print(f"{'cov95 Corrected':22}" + ''.join(
    f"{la(res[res.horizon==h],'cov95_corr')*100:>9.0f}%" for h in range(4)))
print(f"{'cov50 CW (uncorr)':22}" + ''.join(
    f"{la(res[res.horizon==h],'cov50_cw')*100:>9.0f}%" for h in range(4)))
print(f"{'cov50 Corrected':22}" + ''.join(
    f"{la(res[res.horizon==h],'cov50_corr')*100:>9.0f}%" for h in range(4)))

out = os.path.join(OUT_DIR, 'RESULT_ili_corrected_vs_cw.csv')
res.to_csv(out, index=False)
print(f"\n[DONE] {time.time()-t0:.1f}s   saved {out}")
