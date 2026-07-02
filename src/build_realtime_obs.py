# -*- coding: utf-8 -*-
"""Build the realtime observation table for the hospi backfill experiment.
Per (location FIPS, target_end_date Saturday): the FIRST-RELEASED (earliest
issue) and FINALIZED (latest issue) NHSN flu-admission counts from Delphi.
Also verifies coverage against the hospi forecast targets for the NHSN
seasons (2024-25, 2025-26). Output: data/realtime_obs.parquet
"""
import os
import pandas as pd
from epiweeks import Week

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')

FIPS = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO',
        '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA', '15': 'HI',
        '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY',
        '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN',
        '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH',
        '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
        '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD',
        '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT', '51': 'VA', '53': 'WA',
        '54': 'WV', '55': 'WI', '56': 'WY', '72': 'PR'}
ABBR2FIPS = {v: k for k, v in FIPS.items()}
ABBR2FIPS['US'] = 'US'

# ── Delphi: first-release (min issue) + finalized (max issue) per (geo, epiweek)
d = pd.read_parquet(os.path.join(D, 'nhsn_realtime.parquet')).sort_values('issue')
agg = d.groupby(['geo_value', 'time_value']).agg(
    first_release=('value', 'first'), first_issue=('issue', 'first'),
    finalized=('value', 'last'), final_issue=('issue', 'last'),
    n_issues=('issue', 'size')).reset_index()
agg['location'] = agg['geo_value'].str.upper().map(ABBR2FIPS)
agg = agg.dropna(subset=['location'])

def ew_enddate(tv):
    y, w = int(str(tv)[:4]), int(str(tv)[4:])
    return pd.Timestamp(Week(y, w, system='cdc').enddate())

agg['target_end_date'] = agg['time_value'].map(ew_enddate)
obs = agg[['location', 'target_end_date', 'time_value', 'first_release',
           'finalized', 'first_issue', 'final_issue', 'n_issues']]
obs.to_parquet(os.path.join(D, 'realtime_obs.parquet'), index=False)
print(f"realtime_obs: {len(obs)} rows, {obs.location.nunique()} locations, "
      f"weeks {obs.time_value.min()}-{obs.time_value.max()}")
print(f"backfill: median first->final change = "
      f"{((obs.finalized - obs.first_release) / obs.first_release.clip(lower=1) * 100).median():.1f}%")

# ── verify coverage vs hospi forecast targets for the NHSN seasons
f = pd.read_parquet(os.path.join(D, 'all_forecasts_with_errors.parquet'),
                    columns=['model', 'reference_date', 'horizon', 'target_end_date',
                             'location', 'forecast_median', 'target_value'])

def season(dt):
    return (f"{dt.year}-{dt.year + 1 - 2000:02d}" if dt.month >= 10
            else f"{dt.year - 1}-{dt.year - 2000:02d}")

f['season'] = f['reference_date'].map(season)
nhsn = f[f.season.isin(['2024-25', '2025-26']) & (f.horizon >= 0)].copy()
m = nhsn.merge(obs[['location', 'target_end_date', 'first_release', 'finalized']],
               on=['location', 'target_end_date'], how='left')
cov = m['first_release'].notna().mean() * 100
print(f"\nNHSN-season forecast rows (h>=0): {len(m):,}   matched to realtime obs: {cov:.1f}%")
un = m[m.first_release.isna()][['location', 'target_end_date']].drop_duplicates()
print(f"unmatched (loc,week) pairs: {len(un)}")
print(un.head(8).to_string(index=False))
chk = (m[m.first_release.notna() & (m.horizon == 0) & (m.location == 'US')]
       .drop_duplicates('target_end_date').sort_values('target_end_date'))
print("\nUS h0: target_end_date | hospi target_value | Delphi finalized | first_release")
print(chk[['target_end_date', 'target_value', 'finalized', 'first_release']].head(10).to_string(index=False))
