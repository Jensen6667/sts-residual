# -*- coding: utf-8 -*-
"""Revision 2026-11-17: numbers and LaTeX rows for the manuscript tables that still showed the originally submitted run.
Final run = nine-team target, GAT fixed, five seeds (correction/_team9_gat1l_seed[0-4]); read-only on the stored runs.
Outputs: report/r4/*.tex, report/r4/*.csv and a print-out.
usage: python _r4_tables.py"""
import glob
import os

import numpy as np
import pandas as pd

import _common_b3 as C

OUT = os.path.join(C.BASE, 'report', 'r4')
os.makedirs(OUT, exist_ok=True)
ABBR = {"01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI",
        "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
        "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
        "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
        "54": "WV", "55": "WI", "56": "WY", "72": "PR", "US": "US"}
BS = chr(92)


def num(x, d=1):
    return ('$-$' + f"{abs(x):.{d}f}") if x < 0 else f"{x:.{d}f}"


frames = [C.load_blend(f) for f in C.LOSO_FILES]
SC = [C.apply_and_score(f, 'blend_correction') for f in frames]
print(f"LOSO seeds: {len(SC)}; rows per seed {len(SC[0])}")
print("check Table 1: Sub WIS", C.fmt(np.mean([C.by_h(m, C.sub(m)) for m in SC], axis=0)), "| Nat", C.fmt(np.mean([C.by_h(m, C.nat(m)) for m in SC], axis=0)))

# ------------------------------------------------------------------ 1. per-location MAE / WIS improvement (Table S7)
def per_loc(m, o, c):
    g = m.groupby(['location', 'horizon'])[[o, c]].sum()
    return ((1 - g[c] / g[o]) * 100).unstack('horizon')


mae = sum(per_loc(m, 'ae_o', 'ae_c') for m in SC) / len(SC)
wis = sum(per_loc(m, 'wis_o', 'wis_c') for m in SC) / len(SC)
mae['mean'] = mae[[0, 1, 2, 3]].mean(axis=1)
wis['mean'] = wis[[0, 1, 2, 3]].mean(axis=1)
mae = mae.sort_values('mean', ascending=False)
mae.index = [ABBR[x] for x in mae.index]
wis.index = [ABBR[x] for x in wis.index]
mae.round(2).to_csv(os.path.join(OUT, 'per_location_mae_imp.csv'))
wis.round(2).to_csv(os.path.join(OUT, 'per_location_wis_imp.csv'))
names = list(mae.index)
half = (len(names) + 1) // 2
lines = []
for i in range(half):
    a = names[i]
    left = f"    {a:3s} & " + ' & '.join(f"{mae.loc[a, h]:5.1f}" for h in range(4)) + f" & {mae.loc[a, 'mean']:5.1f}"
    if i + half < len(names):
        b = names[i + half]
        right = f"{b:3s} & " + ' & '.join(f"{mae.loc[b, h]:5.1f}" for h in range(4)) + f" & {mae.loc[b, 'mean']:5.1f}"
    else:
        right = "    &       &       &       &       &      "
    lines.append(left + "   & " + right + " " + BS + BS)
open(os.path.join(OUT, 'tab_s7_rows.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print("\n== Table S7 footer: mean over 53 locations (MAE imp %):", ' / '.join(f"{mae[h].mean():.1f}" for h in range(4)), f"overall {mae['mean'].mean():.1f}")
print("   WIS: locations improved (of 53):", [int((wis[h] > 0).sum()) for h in range(4)], "| not improved:", {h: sorted(wis.index[wis[h] <= 0]) for h in range(4)})
print("   MAE: locations improved (of 53):", [int((mae[h] > 0).sum()) for h in range(4)])
print("   top-8 mean MAE reduction:", ', '.join(f"{a} {mae.loc[a, 'mean']:.1f}" for a in names[:9]))
print("   bottom-8:", ', '.join(f"{a} {mae.loc[a, 'mean']:.1f}" for a in names[-8:]))
print("   WIS CA:", wis.loc['CA'].round(1).tolist(), "WA:", wis.loc['WA'].round(1).tolist(), "HI:", wis.loc['HI'].round(1).tolist(), "AK:", wis.loc['AK'].round(1).tolist(), "PR:", wis.loc['PR'].round(1).tolist())

# CA / WA / isolated by season (WIS imp, 5-seed mean)
print("\n== CA, WA, AK, HI, PR by season (WIS imp %, h0/h1/h2/h3)")
for loc in ['06', '53', '02', '15', '72']:
    for se in sorted(SC[0]['season'].unique()):
        v = np.mean([C.by_h(m, (m['location'] == loc) & (m['season'] == se)) for m in SC], axis=0)
        print(f"   {ABBR[loc]} {se}: {C.fmt(v)}")

# ------------------------------------------------------------------ 2. peak timing and peak size (R4#2)
pmq = C.model_quantiles('FluSight-ensemble')
rows = []
for si, f in enumerate(frames):
    m = f[C.KEY + ['season', 'target_value', 'blend_correction']].merge(pmq[C.KEY + ['q0.5']], on=C.KEY, how='inner')
    m['fe'] = m['q0.5']
    m['co'] = (m['q0.5'] + m['blend_correction']).clip(lower=0)
    m['tdate'] = m['reference_date'] + pd.to_timedelta(m['horizon'] * 7, unit='D')
    for (loc, se, h), g in m.groupby(['location', 'season', 'horizon']):
        g = g.sort_values('tdate')
        if len(g) < 10:
            continue
        ip, ifc, ic = g['target_value'].values.argmax(), g['fe'].values.argmax(), g['co'].values.argmax()
        d = g['tdate'].values
        pk = g['target_value'].values.max()
        rows.append({'seed': si, 'location': loc, 'season': se, 'horizon': h,
                     't_fe': (d[ifc] - d[ip]) / np.timedelta64(7, 'D'), 't_co': (d[ic] - d[ip]) / np.timedelta64(7, 'D'),
                     'same_week': float(ifc == ic), 'm_fe': (g['fe'].values.max() - pk) / max(pk, 1), 'm_co': (g['co'].values.max() - pk) / max(pk, 1),
                     'at_pk_fe': (g['fe'].values[ip] - pk) / max(pk, 1), 'at_pk_co': (g['co'].values[ip] - pk) / max(pk, 1)})
pk = pd.DataFrame(rows)
pk.to_csv(os.path.join(OUT, 'peak_timing.csv'), index=False)
print("\n== peak timing / size, forecast-median trajectories by horizon (5 seeds pooled); Sub = 52 locations x 3 seasons, Nat = US x 3")
for scope, msk in [('Sub', pk['location'] != 'US'), ('Nat', pk['location'] == 'US')]:
    for h in range(4):
        g = pk[msk & (pk['horizon'] == h)]
        print(f"   {scope} h{h}: n {len(g) // 5:3d} | mean |timing error| weeks FE {g['t_fe'].abs().mean():.2f} -> STS {g['t_co'].abs().mean():.2f} | mean signed {g['t_fe'].mean():+.2f} -> {g['t_co'].mean():+.2f} | same peak week {100 * g['same_week'].mean():.0f}% "
              f"| median rel. error of the trajectory maximum {100 * g['m_fe'].median():+.1f}% -> {100 * g['m_co'].median():+.1f}% | mean |.| {100 * g['m_fe'].abs().mean():.1f}% -> {100 * g['m_co'].abs().mean():.1f}% "
              f"| forecast at the observed peak week, median rel. error {100 * g['at_pk_fe'].median():+.1f}% -> {100 * g['at_pk_co'].median():+.1f}%")

# ------------------------------------------------------------------ 3. season characteristics (R4#2)
ens = C.build_ens()
us = ens[(ens['location'] == 'US') & (ens['horizon'] == 0)].sort_values('reference_date')
print("\n== season characteristics (US) and WIS improvement of the blend (5 seeds)")
for se, g in us.groupby('season'):
    y = g['target_value'].values
    p = g.iloc[int(np.argmax(y))]
    gr = np.diff(np.log(np.maximum(y, 1)))
    sm = pd.Series(y).rolling(3, center=True, min_periods=1).mean().values
    npk = int(sum((sm[i] > sm[i - 1]) and (sm[i] >= sm[i + 1]) and (sm[i] > 0.5 * sm.max()) for i in range(1, len(sm) - 1)))
    up = int((np.diff(y[:int(np.argmax(y)) + 1]) > 0).sum())
    print(f"   {se}: weeks {len(y)} | US peak {int(p['target_value']):,} in week ending {p['reference_date'].date()} | max weekly growth {100 * (np.exp(gr.max()) - 1):.0f}% | weeks from 25% to 100% of peak "
          f"{int(np.argmax(y)) - int(np.argmax(y >= 0.25 * y.max()))} | local maxima above half the peak {npk} | Sub {C.fmt(np.mean([C.by_h(m, C.sub(m) & (m['season'] == se)) for m in SC], axis=0))} "
          f"| Nat {C.fmt(np.mean([C.by_h(m, C.nat(m) & (m['season'] == se)) for m in SC], axis=0))}")

# ------------------------------------------------------------------ 4. observed-state features (Table S6): variant fphase
print("\n== Table S6: residual-only (main) vs + observed-state signals (variant fphase: level, 1- and 2-week growth, national level)")
vf = sorted(glob.glob(os.path.join(C.BASE, 'correction', 'v_fphase_loso_s[0-4]', 'blend_3way_results_honest.csv')))
print("   fphase files:", len(vf))
if vf:
    SV = [C.apply_and_score(C.load_blend(f), 'blend_correction') for f in vf]
    for lab, S in [('Main', SC), ('+ observed state', SV)]:
        print(f"   {lab:18s} Sub WIS {C.fmt(np.mean([C.by_h(m, C.sub(m)) for m in S], axis=0))} | Sub MAE {C.fmt(np.mean([C.by_h(m, C.sub(m), 'ae_o', 'ae_c') for m in S], axis=0))} "
              f"| Nat WIS {C.fmt(np.mean([C.by_h(m, C.nat(m)) for m in S], axis=0))} | Nat MAE {C.fmt(np.mean([C.by_h(m, C.nat(m), 'ae_o', 'ae_c') for m in S], axis=0))}")

# ------------------------------------------------------------------ 5. named finished ensembles (R1#1): rows by season
nt = pd.read_csv(os.path.join(C.OUT, 'named_transfer.csv'))
NAMED = ['CU-ensemble', 'UMass-flusion', 'MIGHTE-Nsemble', 'UVAFluX-Ensemble']
lines = []
for model in NAMED:
    first = True
    for kind, klab in [('own', 'own residuals'), ('transfer', 'transfer')]:
        for se in ['2023-24', '2024-25', '2025-26', 'all']:
            x = nt[(nt['mode'] == 'loso') & (nt['model'] == model) & (nt['kind'] == kind) & (nt['method'] == 'STS') & (nt['season'] == se)].set_index('horizon')
            if len(x) < 4:
                print('   MISSING', model, kind, se)
                continue
            cells = [num(x.loc[h, 'sub_wis']) for h in range(4)] + [num(x.loc[h, 'sub_mae']) for h in range(4)] + [f"{x.loc[h, 'sub_cov95_o']:.0f}/{x.loc[h, 'sub_cov95_c']:.0f}" for h in range(4)]
            lines.append(f"    {model.replace('_', BS + '_') if first else '':18s} & {klab if se == '2023-24' else '':14s} & {'All' if se == 'all' else se.replace('-', '--')} & " + ' & '.join(cells) + " " + BS + BS)
            first = False
        lines.append("    " + BS + "addlinespace[2pt]")
open(os.path.join(OUT, 'tab_named_rows.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print("\n== named ensembles table rows written:", len(lines))
for mode in ['loso', 'forward']:
    for kind in ['own', 'transfer']:
        x = nt[(nt['mode'] == mode) & nt['model'].isin(NAMED) & (nt['kind'] == kind) & (nt['method'] == 'STS') & (nt['season'] == 'all')]
        print(f"   {mode} {kind} STS national WIS by model:")
        print(x.pivot_table(index='model', columns='horizon', values='nat_wis').round(1).to_string())
# negative season x horizon cells for the named ensembles (own residuals, LOSO)
x = nt[(nt['mode'] == 'loso') & nt['model'].isin(NAMED) & (nt['method'] == 'STS') & (nt['season'] != 'all')]
print("   LOSO season x horizon cells (Sub WIS) by kind: n and n<0:", x.groupby('kind')['sub_wis'].agg(n='size', neg=lambda s: int((s < 0).sum())).to_dict())
print(x[x['sub_wis'] < 0][['model', 'kind', 'season', 'horizon', 'sub_wis']].round(1).to_string())
print('\noutputs in', OUT)
