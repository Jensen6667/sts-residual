# -*- coding: utf-8 -*-
"""Transfer subset-MC WIS for the 7-of-9 LEAK-FREE run (data/subset_mc_transfer_leakfree),
noclip vs clipK1, WITHOUT retraining. Rebuild each (iter,season)'s subset-ensemble
23-quantile vector as the quantile-wise mean of its 7 sampled models (per_model_quantiles),
shift by the existing point corrections from raw/mc*.parquet, score WIS vs the subset
ensemble. clipK1 caps each branch's normalized correction |c/S_l|<=1 before re-blending.
Self-check: rebuilt median should equal raw subset_mean_pred."""
import os, glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import STATE_POP

B = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(B, 'data', 'subset_mc_transfer_leakfree')
QL = np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,
               0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC = [f'q{q}' for q in QL]; MED = 11; PAIRS = [(i,22-i) for i in range(11)]
def wis(Q, y):
    w = 0.5*np.abs(Q[:,MED]-y)
    for i,j in PAIRS:
        a = 2*QL[i]; lo,hi = Q[:,i],Q[:,j]
        w = w + (a/2)*((hi-lo)+(2/a)*np.maximum(0,lo-y)+(2/a)*np.maximum(0,y-hi))
    return w/(len(PAIRS)+0.5)
zf = lambda l: l if str(l)=='US' else str(l).zfill(2)

slog = pd.read_csv(os.path.join(D,'logs','sampling_log.csv'))
scols = [c for c in slog.columns if c.startswith('season::')]
comp = {}
for _,r in slog.iterrows():
    for c in scols:
        comp[(int(r['mc_iter']), c.split('::')[1])] = str(r[c]).split(';')

pmq = pd.read_parquet(os.path.join(B,'data','per_model_quantiles.parquet'))
pmq['reference_date'] = pd.to_datetime(pmq['reference_date'])
pmq['location'] = pmq['location'].apply(zf)

raw = pd.concat([pd.read_parquet(f) for f in
                 sorted(glob.glob(os.path.join(D,'raw','mc*.parquet')))], ignore_index=True)
raw['reference_date'] = pd.to_datetime(raw['reference_date'])
raw['location'] = raw['location'].apply(zf)
raw['S'] = raw['location'].map(lambda l: STATE_POP.get(l,1e5)/1e5)

recs, chk = [], []
for (mc,season),models in comp.items():
    sr = raw[(raw.mc_iter==mc) & (raw.test_season==season)]
    if len(sr)==0: continue
    sub_q = (pmq[pmq.model.isin(models)]
             .groupby(['reference_date','horizon','location'])[QC].mean().reset_index())
    m = sr.merge(sub_q, on=['reference_date','horizon','location'], how='inner')
    if len(m)==0: continue
    Qb = m[QC].values.astype(float); y = m['target'].values.astype(float); S = m['S'].values
    base = m['subset_mean_pred'].values
    chk.append(np.nanmean(np.abs(Qb[:,MED]-base)))
    hc=m['h_pred'].values-base; lc=m['l_pred'].values-base; gc=m['g_pred'].values-base
    cK = lambda c: np.clip(c/S,-1,1)*S
    corr = {'base': np.zeros(len(m)),
            'noclip': m['blend_pred'].values-base,
            'clipK1': m['w_hybrid'].values*cK(hc)+m['w_lstm'].values*cK(lc)+m['w_gat'].values*cK(gc)}
    for name,c in corr.items():
        Qc = np.maximum.accumulate(np.clip(Qb+c[:,None],0,None),axis=1)
        t = m[['mc_iter','test_season','horizon','location']].copy()
        t['wis']=wis(Qc,y); t['method']=name; recs.append(t)

R = pd.concat(recs, ignore_index=True)
print(f"rebuild self-check |rebuilt_median - subset_mean_pred| = {np.mean(chk):.4f} (should be ~0)")
g = (R.groupby(['method','mc_iter','test_season','horizon','location'])['wis'].mean()
       .groupby(['method','mc_iter','test_season','horizon']).mean().reset_index())
piv = g.pivot_table(index=['mc_iter','test_season','horizon'], columns='method', values='wis').reset_index()
for meth in ['noclip','clipK1']:
    piv[f'imp_{meth}'] = (piv['base']-piv[meth])/piv['base']*100
print("=== transfer WIS imp% vs subset ensemble (loc-mean, mean over 30 runs) ===")
for h in [0,1,2,3]:
    d = piv[piv.horizon==h]
    print(f"  h{h}: noclip {d['imp_noclip'].mean():+6.1f}   clipK1 {d['imp_clipK1'].mean():+6.1f}"
          f"   (clipK1 win {(d['imp_clipK1']>0).mean()*100:.0f}%)")
