# Data sources

All inputs are **public third-party data that we do not redistribute**. Fetch each source and
place it under this `data/` directory (or point the environment variables in `src/config.py`
at your own locations). Nothing in this folder is committed except this README.

## 1. Influenza hospitalization forecasts — CDC FluSight
- Component-model probabilistic forecasts, seasons 2023–24 to 2025–26, 53 locations, horizons 0–3.
- Source: **CDC FluSight forecast hub** — https://github.com/cdcepi/FluSight-forecast-hub
- Ground-truth weekly admissions: NHSN, distributed via HealthData.gov and mirrored in the
  hub's `target-data/`.
- Used by `01_build_error_matrix.py`, which expects the raw forecasts under `data/raw_out/`
  and the target file at `data/target-hospital-admissions.csv`
  (override with `STS_RAW_OUT` / `STS_TARGET_FILE`).

## 2. Influenza-like illness (ILI) forecasts — FluSight Network
- 21 component models, seasons 2010–11 to 2016–17, 11 HHS regions; the constant-weight (CW) ensemble.
- Source: **FluSight Network `cdc-flusight-ensemble` archive** —
  https://github.com/FluSightNetwork/cdc-flusight-ensemble
- Files used:
  - `scores/point_ests.csv` → `40_old_subset_mc.py`  (env `STS_ILI_POINT_ESTS`)
  - `writing/comparison/data/lagged_truth.rds` → `51_backfill.py`
    (first-released vs final wILI; env `STS_ILI_LAGGED_TRUTH`)

## 3. NHSN admissions revision history — Delphi Epidata (real-time / backfill robustness)
- First-released vs finalized weekly admissions for 2024–25 and 2025–26.
- Source: **Delphi Epidata API** (covidcast; data source `nhsn`, signal
  `confirmed_admissions_flu_ew`).
- Fetch with:
  ```bash
  DELPHI_API_KEY=<your key> python src/pull_delphi_nhsn.py
  ```
  Register a free key at https://cmu-delphi.github.io/delphi-epidata/api/api_keys.html
  (keyless works but is rate-limited to ~60 requests/hour). Output:
  `data/nhsn_realtime.{csv,parquet}`.

These are all third-party datasets, subject to their providers' own terms of use.
