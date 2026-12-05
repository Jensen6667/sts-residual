# -*- coding: utf-8 -*-
"""Batch 3 (R4#1, R1#2, R2#8, R2#4): five hospitalization seasons. The FluSight-ensemble of 2021-22 (forecasts from 2022-01-10)
and 2022-23 comes from the first hub (cdcepi/Flusight-forecast-data, old format: k wk ahead, forecast_date Monday; here
reference date = Saturday of that week, horizon = k-1; truth = that hub's final HHS values); 2023-24..2025-26 as in the paper.
The component models of the first two seasons are a different set, so only corrections that need the ensemble's own residuals
can be extended: the fixed two-term shift (epiweek lookup + half the 2-week mean h0 error), trained on the FluSight-ensemble's
own residuals. LOSO over 5 seasons and forward (expanding window, 4 test seasons). Output report/batch3/more_seasons.csv."""
import glob
import os

import numpy as np
import pandas as pd
from epiweeks import Week

import _common_b3 as C

from config import HUB1_CLONE as OLD  # noqa: E402  (clone of the first FluSight hub, see SNAPSHOTS.md)
HOL = [50, 51, 52, 53, 1]
fr = []
for p in sorted(glob.glob(os.path.join(OLD, 'data-forecasts', 'Flusight-ensemble', '*.csv'))):
    d = pd.read_csv(p, dtype={'location': str})
    d = d[(d['type'] == 'quantile') & d['target'].str.contains('wk ahead inc flu hosp')]
    k = d['target'].str.extract(r'^(\d+) wk')[0].astype(int)
    d = pd.DataFrame({'reference_date': pd.to_datetime(d['forecast_date']) + pd.Timedelta(days=5), 'horizon': k - 1, 'target_end_date': pd.to_datetime(d['target_end_date']),
                      'location': d['location'].str.zfill(2), 'tau': d['quantile'].astype(float).round(3), 'value': d['value'].astype(float)})
    fr.append(d[d['horizon'].between(0, 3)])
old = pd.concat(fr, ignore_index=True)
assert ((old['target_end_date'] - old['reference_date']).dt.days == 7 * old['horizon']).all()
oldw = old.pivot_table(index=['reference_date', 'horizon', 'target_end_date', 'location'], columns='tau', values='value', aggfunc='first').reindex(columns=list(C.QL))
oldw.columns = C.QCOLS
oldw = oldw.dropna().reset_index()
tr_old = pd.read_csv(os.path.join(OLD, 'data-truth', 'truth-Incident Hospitalizations.csv'), dtype={'location': str})
tr_old['date'] = pd.to_datetime(tr_old['date'])
oldw = oldw.merge(tr_old.rename(columns={'date': 'target_end_date', 'value': 'target_value'})[['target_end_date', 'location', 'target_value']], on=['target_end_date', 'location'], how='inner')
oldw['season'] = np.where(oldw['reference_date'] < pd.Timestamp('2022-08-01'), '2021-22', '2022-23')
new = C.model_quantiles('FluSight-ensemble').merge(C.build_ens()[C.KEY + ['season', 'target_value']], on=C.KEY, how='inner')
new['target_end_date'] = new['reference_date'] + pd.to_timedelta(7 * new['horizon'], unit='D')
E = pd.concat([oldw, new], ignore_index=True)
E = E[E['location'].isin(C.STATE_POP)].copy()
E['epiweek'] = E['target_end_date'].apply(lambda d: Week.fromdate(d.date()).week)
E['ensemble_mean'] = E['q0.5']
E['ensemble_error'] = E['ensemble_mean'] - E['target_value']
E['scale'] = E['location'].map(lambda l: C.STATE_POP[l] / 1e5)
E['rel_error'] = E['ensemble_error'] / E['scale']
SEASONS = sorted(E['season'].unique())
us = E[(E['location'] == 'US') & (E['horizon'] == 0)]
print('seasons:', {s: f"{g['reference_date'].min().date()}..{g['reference_date'].max().date()} ({g['reference_date'].nunique()} wks; US peak {int(g['target_value'].max()):,} on {g.loc[g['target_value'].idxmax(), 'reference_date'].date()})" for s, g in us.groupby('season')})


def score(t, col='tt'):
    Q = t[C.QCOLS].values.astype(float)
    y = t['target_value'].values.astype(float)
    Qc = np.maximum.accumulate((Q + t[col].values[:, None]).clip(min=0), axis=1)
    return t[C.KEY + ['season', 'epiweek']].assign(wis_o=C.wis_vec(Q, y), wis_c=C.wis_vec(Qc, y))


rows = []
for label, seasons in [('five seasons', SEASONS), ('four seasons (without 2021-22)', SEASONS[1:]), ('three seasons (paper window)', SEASONS[2:])]:
    Es = E[E['season'].isin(seasons)]
    for mode in ['loso', 'forward']:
        for tag, kw in [('fixed two-term', {}), ('lookup alone', {'w_ew': 1.0, 'w_ma': 0.0}), ('half of the 2-week error alone', {'w_ew': 0.0, 'w_ma': 0.5})]:
            t = C.two_term(Es, mode, **kw)
            m = score(t)
            hol = m['epiweek'].isin(HOL)
            print(f"  {label:32s} {mode:7s} {tag:30s} Sub {C.fmt(C.by_h(m, C.sub(m)))} | Nat {C.fmt(C.by_h(m, C.nat(m)))} | Sub non-holiday {C.fmt(C.by_h(m, C.sub(m) & ~hol))}")
            for h in range(4):
                rows.append({'window': label, 'mode': mode, 'method': tag, 'season': 'all', 'horizon': h, 'sub': C.by_h(m, C.sub(m))[h], 'nat': C.by_h(m, C.nat(m))[h], 'sub_nonholiday': C.by_h(m, C.sub(m) & ~hol)[h]})
            if tag == 'fixed two-term':
                for se in sorted(m['season'].unique()):
                    ms = m[m['season'] == se]
                    hs = ms['epiweek'].isin(HOL)
                    print(f"        {se}: Sub {C.fmt(C.by_h(ms, C.sub(ms)))} | Nat {C.fmt(C.by_h(ms, C.nat(ms)))} | Sub holiday weeks {C.fmt(C.by_h(ms, C.sub(ms) & hs))} | Sub other weeks {C.fmt(C.by_h(ms, C.sub(ms) & ~hs))}")
                    for h in range(4):
                        rows.append({'window': label, 'mode': mode, 'method': tag, 'season': se, 'horizon': h, 'sub': C.by_h(ms, C.sub(ms))[h], 'nat': C.by_h(ms, C.nat(ms))[h],
                                     'sub_nonholiday': C.by_h(ms, C.sub(ms) & ~hs)[h]})
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, 'more_seasons.csv'), index=False)
