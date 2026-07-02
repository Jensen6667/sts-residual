# -*- coding: utf-8 -*-
"""Build realtime input parquets for the backfill experiment, to feed the
ACTUAL main pipeline (16c/22b/23b) unchanged. For a given test season, that
season's target_value and error are replaced by the FIRST-RELEASED (Delphi)
values; all other seasons keep finalized values. Output:
  data/all_forecasts_RT_<season>.parquet   (same schema as the original)
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
df = pd.read_parquet(os.path.join(D, 'all_forecasts_with_errors.parquet'))
df['reference_date'] = pd.to_datetime(df['reference_date'])
df['target_end_date'] = pd.to_datetime(df['target_end_date'])
orig_cols = list(df.columns)

obs = pd.read_parquet(os.path.join(D, 'realtime_obs.parquet'))[
    ['location', 'target_end_date', 'first_release']]
obs['target_end_date'] = pd.to_datetime(obs['target_end_date'])


def season(d):
    return (f"{d.year}-{d.year + 1 - 2000:02d}" if d.month >= 10
            else (f"{d.year - 1}-{d.year - 2000:02d}" if d.month <= 5
                  else f"{d.year}-{d.year - 2000:02d}"))


df['season'] = df['reference_date'].map(season)
m = df.merge(obs, on=['location', 'target_end_date'], how='left')

for ts in ['2024-25', '2025-26']:
    d = m.copy()
    mask = (d['season'] == ts) & d['first_release'].notna()
    n_season = int((d['season'] == ts).sum())
    print(f"{ts}: swapping {int(mask.sum())} / {n_season} season rows to first-release")
    d.loc[mask, 'target_value'] = d.loc[mask, 'first_release']
    d.loc[mask, 'error'] = d.loc[mask, 'forecast_median'] - d.loc[mask, 'first_release']
    d = d[orig_cols]
    out = os.path.join(D, f'all_forecasts_RT_{ts}.parquet')
    d.to_parquet(out, index=False)
    print(f"  saved {out}  rows={len(d)}")
