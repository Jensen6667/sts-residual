# -*- coding: utf-8 -*-
"""Realtime robustness, two scoring truths:
  A = scored vs FIRST-RELEASE (operational, current paper)
  B = scored vs FINALIZED     (final truth)
Both noclip vs clipK1, WIS+MAE, correction applied to FE quantiles,
pooled over the two NHSN seasons x 53 loc (<=03-07, FE-quantile coverage).
first-release truth = blend_RT.target_value; finalized truth = per_model_quantiles.target_value."""
import os, numpy as np, pandas as pd
B_ = os.path.dirname(os.path.abspath(__file__))
QL = np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,
               0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC = [f'q{q}' for q in QL]; MED = 11; PAIRS = [(i,22-i) for i in range(11)]
def wis(Q, y):
    w = 0.5*np.abs(Q[:,MED]-y)
    for i,j in PAIRS:
        a = 2*QL[i]; lo,hi = Q[:,i],Q[:,j]
        w = w + (a/2)*((hi-lo)+(2/a)*np.maximum(0,lo-y)+(2/a)*np.maximum(0,y-hi))
    return w/(len(PAIRS)+0.5)

pmq = pd.read_parquet(os.path.join(B_,'data','per_model_quantiles.parquet'))
fe = pmq[pmq.model=='FluSight-ensemble'][['reference_date','horizon','location','target_value']+QC].copy()
fe['reference_date'] = pd.to_datetime(fe['reference_date'])
fe['location'] = fe['location'].astype(str).str.zfill(2)
fe = fe.rename(columns={'target_value':'y_final'})

rows = []
for tag in ['2024-25','2025-26']:
    b = pd.read_csv(os.path.join(B_,'correction',f'blend_RT_{tag}.csv'))
    b = b[b.season==tag].copy()
    b['reference_date'] = pd.to_datetime(b['reference_date'])
    b = b[b.reference_date <= pd.Timestamp('2026-03-14')]
    b['location'] = b['location'].astype(str).str.zfill(2)
    s = b['scale'].values
    cK = lambda c: np.clip(c/s,-1,1)*s
    b['corr_clip'] = (b['w_hybrid']*cK(b['hybrid_correction'].values)
                      + b['w_lstm']*cK(b['lstm_correction'].values)
                      + b['w_gat']*cK(b['gat_correction'].values))
    b['corr_noclip'] = b['blend_correction'].values
    b = b.rename(columns={'target_value':'y_first'})
    rows.append(b.merge(fe, on=['reference_date','horizon','location'], how='inner'))
M = pd.concat(rows, ignore_index=True)
Qo = M[QC].values.astype(float)
print(f"rows={len(M)}  (first vs final differ on {(M['y_first']!=M['y_final']).mean()*100:.0f}% of rows)")
for truth, col in [('A: vs FIRST-RELEASE','y_first'), ('B: vs FINALIZED','y_final')]:
    y = M[col].values.astype(float)
    wo, mo = wis(Qo,y), np.abs(Qo[:,MED]-y)
    res = {}
    for nm in ['noclip','clip']:
        Qc = np.maximum.accumulate(np.clip(Qo+M[f'corr_{nm}'].values[:,None],0,None),axis=1)
        res[nm] = (wis(Qc,y), np.abs(Qc[:,MED]-y))
    print(f"\n=== {truth} — pooled imp% vs FE ===")
    print("       WIS_noclip  WIS_clipK1    MAE_noclip  MAE_clipK1")
    for h in [0,1,2,3]:
        mk = (M.horizon==h).values
        woh, moh = wo[mk].sum(), mo[mk].sum()
        print(f"  h{h}:   {100*(1-res['noclip'][0][mk].sum()/woh):+8.1f}  {100*(1-res['clip'][0][mk].sum()/woh):+8.1f}    "
              f"{100*(1-res['noclip'][1][mk].sum()/moh):+8.1f}  {100*(1-res['clip'][1][mk].sum()/moh):+8.1f}")
