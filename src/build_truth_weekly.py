# -*- coding: utf-8 -*-
"""Weekly observed admissions for all weeks and locations (data/truth_weekly.csv: date, location, value), read by
config.static_feats (observed-state features of the variant runs), _b3_allmodels.py and _b3_onset_align.py.
It is the hub target file (config.TARGET_FILE, see SNAPSHOTS.md) reduced to three columns and sorted by location and date.
usage: python build_truth_weekly.py"""
import os

import pandas as pd

import config

t = pd.read_csv(config.TARGET_FILE, dtype={'location': str})[['date', 'location', 'value']]
t = t.sort_values(['location', 'date'], kind='stable').reset_index(drop=True)
os.makedirs(os.path.dirname(config.TRUTH_WEEKLY), exist_ok=True)
t.to_csv(config.TRUTH_WEEKLY, index=False, lineterminator='\n')
print(f"{config.TRUTH_WEEKLY}: {len(t):,} rows, {t['location'].nunique()} locations, {t['date'].min()} to {t['date'].max()}")
