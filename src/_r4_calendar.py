# -*- coding: utf-8 -*-
"""Revision 2026-11-17 (R2#9): was the observation of the week ending R-7 days published by the Wednesday submission
deadline of the forecasts with reference date R (Saturday)? Evidence = the commit history of the hub's target-data file
(clone of the hub with its history, config.HUB_CLONE) and, for the two NHSN seasons, the first issue dates in the Delphi
revision history (data/realtime_obs.parquet). Read-only.
usage: python _r4_calendar.py"""
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from config import HUB_CLONE as REPO  # noqa: E402
PATH = 'target-data/target-hospital-admissions.csv'


def git(*a):
    return subprocess.run(['git', '-C', REPO] + list(a), capture_output=True, text=True, encoding='utf-8', errors='replace').stdout


log = git('log', '--format=%H|%aI', '--', PATH).strip().splitlines()
rows = []
for ln in log:
    sha, iso = ln.split('|')
    t = pd.Timestamp(iso).tz_convert('America/New_York')
    txt = git('show', f'{sha}:{PATH}')
    if not txt:
        continue
    d = pd.read_csv(io.StringIO(txt), usecols=lambda c: c in ('date', 'location'), dtype=str)
    mx = d['date'].max()
    rows.append({'sha': sha[:8], 'commit_time': t, 'max_date': pd.Timestamp(mx), 'n_loc_at_max': int((d['date'] == mx).sum())})
c = pd.DataFrame(rows).sort_values('commit_time').reset_index(drop=True)
c['dow'] = c['commit_time'].dt.day_name()
c.to_csv(os.path.join(BASE, 'report', 'r4', 'target_data_commits.csv'), index=False)
print(f"{len(c)} commits of {PATH}: {c['commit_time'].min().date()} -> {c['commit_time'].max().date()}")

f = pd.read_parquet(os.path.join(BASE, 'data', 'all_forecasts_with_errors.parquet'), columns=['reference_date'])
refs = sorted(pd.to_datetime(f['reference_date']).unique())


def season(d):
    return f"{d.year}-{d.year + 1 - 2000:02d}" if d.month >= 10 else f"{d.year - 1}-{d.year - 2000:02d}"


out = []
for R in refs:
    R = pd.Timestamp(R)
    deadline = (R - pd.Timedelta(days=3)).tz_localize('America/New_York') + pd.Timedelta(hours=23)   # Wednesday 23:00 ET
    prev = c[c['commit_time'] <= deadline]
    if len(prev) == 0:
        continue
    last = prev.iloc[-1]
    # first commit that contains week R-7
    has = c[c['max_date'] >= R - pd.Timedelta(days=7)]
    first = has.iloc[0] if len(has) else None
    out.append({'season': season(R), 'reference_date': R.date(), 'last_commit_before_deadline': last['commit_time'].strftime('%Y-%m-%d %a %H:%M'),
                'latest_week_in_it': last['max_date'].date(), 'lag_weeks_at_deadline': int((R - last['max_date']).days // 7),
                'n_loc': last['n_loc_at_max'], 'week_R-7_first_committed': first['commit_time'].strftime('%Y-%m-%d %a %H:%M') if first is not None else None,
                'hours_before_deadline': round((deadline - first['commit_time']).total_seconds() / 3600, 1) if first is not None else np.nan})
o = pd.DataFrame(out)
o.to_csv(os.path.join(BASE, 'report', 'r4', 'calendar_check.csv'), index=False)
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 200)
print("\nBy season: number of reference dates and the lag (in weeks) between the reference date and the latest observed week in the hub file at the Wednesday 23:00 ET deadline")
print(o.groupby('season')['lag_weeks_at_deadline'].value_counts().unstack(fill_value=0).to_string())
print("\nReference dates for which week R-7 was NOT in the hub file by the deadline:")
print(o[o['lag_weeks_at_deadline'] > 1].to_string())
print("\nHours between the first commit containing week R-7 and the deadline (positive = before the deadline), by season:")
print(o.groupby('season')['hours_before_deadline'].describe().round(1).to_string())
print("\nWeekday of the first commit containing week R-7, by season:")
o['dow'] = o['week_R-7_first_committed'].str.slice(11, 14)
print(o.groupby('season')['dow'].value_counts().unstack(fill_value=0).to_string())

# Delphi first issues (NHSN seasons)
rt = pd.read_parquet(os.path.join(BASE, 'data', 'realtime_obs.parquet'))
rt['target_end_date'] = pd.to_datetime(rt['target_end_date'])
print("\nDelphi revision history, columns:", rt.columns.tolist())
print(rt[['first_issue', 'final_issue', 'n_issues']].head(3).to_string())
