# -*- coding: utf-8 -*-
"""Batch 3: is the learnable seasonal residual tied to the calendar or to the epidemic phase? (R2#4, R4#1, R1#2)
Five seasons of the FluSight-ensemble (see _b3_more_seasons.py). The lookup table of the fixed two-term shift is keyed either on
the target epiweek (the paper) or on the number of weeks since the season's onset, where onset = the first week in which the
last OBSERVED national weekly admissions (week before the reference week; real-time available) reached theta per 100k.
Rows before the onset use key -1 (pre-onset bin). Also a location-specific onset (each location's own rate crossing theta).
Output report/batch3/onset_alignment.csv.   usage: python _b3_onset_align.py"""
import os

import numpy as np
import pandas as pd

import _common_b3 as C
import _b3_more_seasons as MS  # builds E (five seasons, FE own residuals) and prints its tables once

E = MS.E.copy()
tw_new = pd.read_csv(os.path.join(C.BASE, 'data', 'truth_weekly.csv'), dtype={'location': str})
tw_new['date'] = pd.to_datetime(tw_new['date'])
tw_old = MS.tr_old[['date', 'location', 'value']].copy()
tw_old['location'] = tw_old['location'].str.zfill(2)
truth = pd.concat([tw_old[tw_old['date'] < tw_new['date'].min()], tw_new[['date', 'location', 'value']]], ignore_index=True).drop_duplicates(['date', 'location'])
truth = truth[truth['location'].isin(C.STATE_POP)]
truth['rate'] = truth['value'] / truth['location'].map(lambda l: C.STATE_POP[l] / 1e5)
SEAS_START = {'2021-22': '2021-08-01', '2022-23': '2022-08-01', '2023-24': '2023-08-01', '2024-25': '2024-08-01', '2025-26': '2025-08-01'}


def onset_table(theta, per_location):
    """season, location -> first date d (week ending) with rate >= theta since Aug 1; national version uses the US series for every location."""
    out = {}
    for se, st in SEAS_START.items():
        t = truth[(truth['date'] >= pd.Timestamp(st)) & (truth['date'] < pd.Timestamp(st) + pd.Timedelta(days=365))]
        if per_location:
            for loc, g in t.groupby('location'):
                hit = g[g['rate'] >= theta].sort_values('date')
                out[(se, loc)] = hit['date'].iloc[0] if len(hit) else pd.NaT
        else:
            hit = t[(t['location'] == 'US') & (t['rate'] >= theta)].sort_values('date')
            d = hit['date'].iloc[0] if len(hit) else pd.NaT
            for loc in t['location'].unique():
                out[(se, loc)] = d
    return out


def add_key(e, theta, per_location):
    ot = onset_table(theta, per_location)
    od = pd.Series([ot.get((s, l), pd.NaT) for s, l in zip(e['season'], e['location'])], index=e.index)
    last_obs = e['reference_date'] - pd.Timedelta(days=7)            # the last observed week when the forecast is issued
    k = ((last_obs - od).dt.days // 7)
    k = k.where(od.notna() & (last_obs >= od), -1)                     # not yet started (as far as known at issue time)
    # the correction for horizon h concerns the week h weeks later: key on the target week's position, known in advance
    return (k + (k >= 0) * e['horizon']).clip(upper=30).astype(int)


def two_term_keyed(e, mode, keycol, w_ew=0.5, w_ma=0.5):
    seasons = sorted(e['season'].unique())
    h0 = e[e['horizon'] == 0][['location', 'reference_date', 'ensemble_error']].sort_values(['location', 'reference_date'])
    parts = []
    for loc, g in h0.groupby('location'):
        s = g.set_index('reference_date').sort_index()['ensemble_error']
        parts.append(pd.DataFrame({'location': loc, 'reference_date': s.index, 'ma_err': s.rolling('14D', min_periods=1).mean().shift(1).values}))
    ee = e.merge(pd.concat(parts, ignore_index=True), on=['location', 'reference_date'], how='left')
    out = []
    for T in seasons:
        tr_s = [s for s in seasons if s != T] if mode == 'loso' else [s for s in seasons if s < T]
        if not tr_s:
            continue
        tr, te = ee[ee['season'].isin(tr_s)], ee[ee['season'] == T].copy()
        look = tr.groupby([keycol, 'horizon'])['rel_error'].mean()
        ewv = pd.Series(pd.MultiIndex.from_arrays([te[keycol], te['horizon']]).map(look), index=te.index).fillna(0)
        te['tt'] = (w_ew * (-ewv * te['scale']) + w_ma * (-te['ma_err'].fillna(0))).clip(lower=-te['scale'], upper=te['scale'])
        out.append(te)
    return pd.concat(out, ignore_index=True)


print("\nonset dates (national, theta = 1.0 per 100k):", {s: str(onset_table(1.0, False).get((s, 'US')))[:10] for s in SEAS_START})
rows = []
for label, seasons in [('five seasons', MS.SEASONS), ('four seasons (2022-23 on)', MS.SEASONS[1:]), ('three seasons (paper window)', MS.SEASONS[2:])]:
    Es = E[E['season'].isin(seasons)].copy()
    print(f"\n===== {label}: fixed two-term shift on the FluSight-ensemble's own residuals; WIS improvement %, h0/h1/h2/h3 =====")
    variants = [('calendar epiweek (paper)', 'epiweek')]
    for theta in (0.5, 1.0, 1.5):
        Es[f'k_nat_{theta}'] = add_key(Es, theta, False)
        Es[f'k_loc_{theta}'] = add_key(Es, theta, True)
        variants += [(f'weeks since national onset, theta {theta}', f'k_nat_{theta}'), (f'weeks since location onset, theta {theta}', f'k_loc_{theta}')]
    for mode in ['loso', 'forward']:
        for vlab, key in variants:
            m = MS.score(two_term_keyed(Es, mode, key))
            s, n = C.by_h(m, C.sub(m)), C.by_h(m, C.nat(m))
            per = ' ; '.join(f"{se[2:]}: {C.by_h(m[m['season'] == se], C.sub(m[m['season'] == se]))[0]:.0f}/{C.by_h(m[m['season'] == se], C.sub(m[m['season'] == se]))[2]:.0f}" for se in sorted(m['season'].unique()))
            print(f"  {mode:7s} {vlab:42s} Sub {C.fmt(s)} | Nat {C.fmt(n)} | per season Sub h0/h2: {per}")
            for h in range(4):
                rows.append({'window': label, 'mode': mode, 'key': vlab, 'horizon': h, 'sub': s[h], 'nat': n[h]})
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'onset_alignment.csv'), index=False)
