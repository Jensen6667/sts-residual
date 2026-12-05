# Versions of the third-party inputs

The analysis reads public data that other groups maintain and keep updating. This file records the version of each
source behind the numbers of the paper. `fetch_inputs.sh` checks the three git repositories out at these commits.

| Input | Source | Version used | Used for |
|---|---|---|---|
| Hospitalization forecasts, seasons 2023-24 to 2025-26 | https://github.com/cdcepi/FluSight-forecast-hub , folder `model-output/` | commit `7f810f5bdeab5865186bdcf7afabba0c306341b6` (22 May 2026) | every hospitalization analysis |
| Observed hospital admissions | same repository, `target-data/target-hospital-admissions.csv` | commit `84ced0768641839334572560f57fc53facd57ce2` (21 October 2026); git blob `df260ca47a1dd6dfd3fbe498eac44815b5d2562f`, 611,081 bytes, 13,038 rows, last week ending 17 October 2026 | truth of every hospitalization analysis |
| Files of the 2026-27 season | same repository: `model-output/CU-STS_base/`, `model-output/CU-STS_Residual/`, `target-data/time-series.csv` | target-data snapshot `as_of` 2 December 2026, which scores the reference dates 10 October to 28 November 2026; exported from commit `d5c0830e8af2c5aa284d28416fde7def44ccc94f` (2 December 2026) | prospective record (reported during peer review; not a table of the paper) |
| Forecasts and truth of 2021-22 and 2022-23 | https://github.com/cdcepi/Flusight-forecast-data | commit `c42804d2507ac590b4d900c28143db289f7d5645` (30 November 2023, head of `master`) | Table S27 and the four-season runs |
| ILI forecasts, seasons 2010-11 to 2016-17 | https://github.com/FluSightNetwork/cdc-flusight-ensemble | commit `a348416cdb8720a0011fdca60a860ed600d4edbe` (8 November 2019, head of branch `first-papers`) | every ILI analysis |
| NHSN admissions as first released | Delphi Epidata API, COVIDcast endpoint, source `nhsn`, signal `confirmed_admissions_flu_ew` | weekly issues 202447 to 202623, pulled on 17 June 2026 (`src/pull_delphi_nhsn.py`); the pulled table is in the data archive | real-time analysis (Table S11) |
| State boundaries | https://www2.census.gov/geo/tiger/GENZ2021/shp/cb_2021_us_state_20m.zip | 2021 cartographic boundary file (`fetch_inputs.sh maps`; read from the server when no local copy exists) | maps of Fig. 3 |

Notes

- The target data are revised every week, so the target file is pinned separately from the forecast files.
- The input tables built from a checkout of the hub at the commit above (`01_build_error_matrix.py`,
  `15b_build_per_model_quantiles.py`, `15_build_quantile_ensemble.py`) were compared with the tables used for the
  paper and are identical.
- The ILI training table built from the archive at the commit above (`27_old_data_prep.py`) is identical to the
  one used for the paper. The benchmark table (`34b_build_cw_quantiles.py`) agrees with the one of the first
  version of the paper on every scored row of the other six seasons, and the table of the component models
  (`27c_per_model_quantiles_ili.py`) on every row of those seasons; both differ in the week numbers of the
  2014/15 season (see the ILI note in `README.md`).
- `target-data/time-series.csv` holds every weekly snapshot of the target data. Any commit of the hub from
  2 December 2026 on can therefore be used for the prospective record; the snapshot is selected with
  `--asof 2026-12-02`.
- The forecast files stay under the licences chosen by their providers (see the three repositories). They are not
  redistributed with this code or with the data archive.
