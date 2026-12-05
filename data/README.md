# Inputs

The analysis reads public data maintained by other groups. `bash fetch_inputs.sh` (repository root) puts them in
this folder at the versions used in the paper; the versions are listed in `SNAPSHOTS.md`. Nothing in this folder
is committed except this file.

```
data/
  FluSight-forecast-hub/            cdcepi/FluSight-forecast-hub at the pinned commit: model-output/, target-data/
  target-hospital-admissions.csv    the hub's target file as released on 21 October 2026
  hub_2026-27/                      hub files of the 2026-27 season: our two models and target-data/time-series.csv
  Flusight-forecast-data/           first FluSight hub (2021-22, 2022-23): seven models and the truth file
  cdc-flusight-ensemble/            FluSight Network archive: scores/ and the constant-weight ensemble
                                    (with `ili-components`: the forecast files of the component models)
  cb_2021_us_state_20m.zip          US Census state boundaries
```

Any of these can live elsewhere: set the environment variable given in `src/config.py` (`STS_HUB_CLONE`,
`STS_RAW_OUT`, `STS_TARGET_FILE`, `STS_HUB_LIVE`, `STS_HUB1_CLONE`, `STS_ILI_ARCHIVE`).

## Sources and licences

1. **Influenza hospitalization forecasts, 2023-24 to 2025-26, and the 2026-27 files.** CDC FluSight forecast hub,
   https://github.com/cdcepi/FluSight-forecast-hub . Forecasts are licensed by each team in
   `model-metadata/<model>.yml`; the twelve models analysed in the paper are CC BY 4.0.
2. **Observed hospital admissions.** National Healthcare Safety Network (NHSN) weekly admissions, as distributed
   in the hub's `target-data/` folder.
3. **Hospitalization forecasts of 2021-22 and 2022-23.** First FluSight hub,
   https://github.com/cdcepi/Flusight-forecast-data . CC BY 4.0 unless a team's metadata file states otherwise;
   the seven models read here are CC BY 4.0.
4. **ILI forecasts, 2010-11 to 2016-17.** FluSight Network archive,
   https://github.com/FluSightNetwork/cdc-flusight-ensemble (branch `first-papers`). The forecasts are distributed
   under CC BY-NC-SA 4.0 (`guidelines.md` of the archive).
5. **NHSN admissions as first released.** Delphi Epidata API, COVIDcast endpoint, source `nhsn`, signal
   `confirmed_admissions_flu_ew`. The table pulled for the paper is in the data archive
   (`src/data/nhsn_realtime.csv`). To pull it again:
   ```
   cd src
   DELPHI_API_KEY=<your key> python pull_delphi_nhsn.py
   ```
   A key is free (https://cmu-delphi.github.io/delphi-epidata/api/api_keys.html); without one the API allows about
   60 requests per hour. The API serves the current state of its database, so a new pull is not guaranteed to
   equal the table pulled on 17 June 2026.
6. **State boundaries.** US Census Bureau cartographic boundary file,
   https://www2.census.gov/geo/tiger/GENZ2021/shp/cb_2021_us_state_20m.zip (public domain), for the maps of
   Fig. 3. Without a local copy the figure script reads it from the Census server.

The forecast files stay under the licences of their providers and are not redistributed with this code or with
the data archive.
