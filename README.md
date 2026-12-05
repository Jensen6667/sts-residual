# STS-Residual

Code for *Learning shared forecast-error structure to improve ensemble forecasts of seasonal respiratory
outbreaks* (Yuchen Qin, Hongru Du and Sen Pei).

Component models in a forecasting ensemble share systematic errors that averaging cannot remove: they tend to
under-predict during epidemic growth and over-predict just after peaks. STS-Residual learns that shared residual
from past forecasts and shifts the ensemble to cancel it. The correction has three branches (a seasonal
epiweek-mean term, a temporal LSTM and a spatial GAT), combined with weights chosen per horizon and applied by
shifting every quantile of the base ensemble.

The method is evaluated on CDC FluSight influenza hospitalization forecasts (2023-24 to 2025-26, 53 locations) and
on FluSight Network ILI forecasts (2010-11 to 2016-17, 11 regions), leave-one-season-out and chronologically, with
WIS, MAE and interval coverage.

- Preprint of the first version: https://doi.org/10.64898/2026.07.20.26358508 (medRxiv)
- Data archive (model outputs and result tables of the paper): https://doi.org/10.5281/zenodo.24851435
- Archived copy of this code: https://doi.org/10.5281/zenodo.24869464 (all releases; release v1.0.0 is
  https://doi.org/10.5281/zenodo.24869465)

This release is the code of the revised manuscript.

## Contents

| Path | What it is |
|---|---|
| `src/` | all scripts; run them from inside `src/` |
| `src/reproduce_tables.sh` | rebuilds every table, figure and quoted number from the archived runs |
| `fetch_inputs.sh` | fetches the public third-party inputs at the versions used in the paper |
| `SNAPSHOTS.md` | those versions (commits, release dates, pull dates) |
| `data/README.md` | the sources, their licences and where each input is expected |
| `requirements.txt` | Python packages with the versions of the final runs |

The data archive is a separate Zenodo record with two zip files. Unpacked at the root of this repository they add
`src/data`, `src/correction`, `src/old_flusight` and `src/report`:

- `sts-residual-results-main.zip`: the final hospitalization runs (network predictions, blends and blend weights
  of every seed, leave-one-season-out and chronological), the control runs of Table S13, the ILI runs, the NHSN
  vintages of the real-time analysis, the target file, the result tables behind every table of the paper and the
  source data of the figures (`src/report/source_data/`).
- `sts-residual-results-variants.zip`: the additional runs (observed-state features, delayed inputs, real-time
  inputs, single ensembles, leave-team-out, model subsets, four seasons, training on the largest jurisdictions).

The archive holds our model outputs and public surveillance data. Forecast files of other groups are not
redistributed; the tables built from them are rebuilt from the public repositories (next section).

## System requirements

- **Software.** Python 3.11 with the packages of `requirements.txt`, which lists the versions of the final runs
  (numpy 1.26.4, pandas 3.0.0, scipy 1.16.2, scikit-learn 1.8.0, statsmodels 0.14.6, PyTorch 2.8.0, pyarrow 22.0.0,
  epiweeks 2.4.0, matplotlib 3.10.6, geopandas 1.1.3 and its dependencies). The shell scripts need bash and git 2.25
  or later (on Windows: Git Bash).
- **Tested on.** Windows 11 with Python 3.11.9 and PyTorch 2.8.0 (CPU build): the final runs of the paper and the
  reproduction of every table and figure. Linux (SLURM cluster, Apptainer container with PyTorch 2.9.0, one NVIDIA
  GPU): the additional runs of `variants/*.txt`.
- **Hardware.** A desktop or laptop computer; no non-standard hardware and no GPU. About 3 GB of disk space for the
  public inputs and 1 GB for the unpacked data archive.

## Installation

```
git clone https://github.com/Jensen6667/sts-residual
cd sts-residual
pip install -r requirements.txt
```

This takes a few minutes on a desktop computer; PyTorch is the largest package (on Linux the CPU build is enough:
`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`). Nothing is compiled or installed
besides the Python packages: the scripts are run from inside `src/`.

Scripts read their paths from `src/config.py`. Inputs are looked for under `data/`, results are written next to
the scripts (`src/data`, `src/correction`, `src/old_flusight`, `src/report`); every input location can be changed
with the environment variable named in `config.py`. The settings of the paper are the defaults (training target =
mean of the nine team models, per-capita scale).

## Demo

The demo runs the code on the data of the paper. It needs the public inputs and `sts-residual-results-main.zip`
of the data archive:

```
bash fetch_inputs.sh                 # public inputs at the pinned versions, about 2.5 GB, a few minutes
# unpack sts-residual-results-main.zip here (repository root)
cd src
bash reproduce_tables.sh inputs      # input tables built from the fetched repositories, about 7 minutes
```

1. *Evaluation, no training.* Score the archived corrections of the five seeds against the FluSight-ensemble:
   ```
   python _table1_rows_twosided.py correction/_team9_gat1l_seed[0-4]/blend_3way_results_honest.csv
   ```
   Expected output, within a few seconds: `5 seed files; 16483 scored rows` and the eight hospitalization rows of
   Table 1 (WIS improvement across states 10.7, 7.6, 4.6 and 1.9% at horizons 0 to 3; national 20.0, 13.8, 8.6
   and 3.7%).
2. *Training.* Train the correction for one random seed (LSTM, GAT, blend, scores) and write it to a folder of
   its own:
   ```
   STS_GNN_CONFIG=GAT_1L_h32 STS_RUN_LABEL=demo bash _rerun_team9.sh 0 team9 loso
   ```
   Expected output, after about 12 minutes on a CPU: the folder `correction/_team9_demo_seed0/` with the
   predictions of the two networks, the blended correction of every forecast (`blend_3way_results_honest.csv`)
   and its scores (`honest_blend_eval.csv`), and the lines
   ```
   Pooled       WIS%: [13.8, 10.3, 5.9, 2.8]  MAE%: [13.3, 9.5, 4.4, 2.4]
   National     WIS%: [19.0, 13.7, 7.7, 4.0]  MAE%: [20.1, 13.1, 5.9, 4.0]
   Sub-national WIS%: [9.9, 7.7, 4.4, 1.8]  MAE%: [8.3, 6.8, 3.2, 1.0]
   ```
   (WIS and MAE improvement of seed 0 at horizons 0 to 3). On the Windows configuration listed above, the
   predictions of the two networks and the blend weights are identical, byte for byte, to the archived files of
   seed 0 in `correction/_team9_gat1l_seed0/`; the blend file differs only in that the new run stores the
   corrections after the safeguard (see Notes).

Times were measured on a 12-core desktop computer.

## Using the code on other forecasts

The scripts read forecasts in the format of the FluSight forecast hub (hubverse): weekly reference dates,
horizons of 0 to 3 weeks and 23 quantile levels. To train the correction on other forecasts of this format (a
later season, another set of models, another hub):

1. **Forecasts.** One CSV file per model and reference date, `<model>/<YYYY-MM-DD>-<model>.csv`, with the hub
   columns `reference_date`, `target`, `horizon`, `target_end_date`, `location`, `output_type`, `output_type_id`
   and `value`. Set `STS_RAW_OUT` to the folder that holds the model folders.
2. **Observations.** A CSV file with the columns `date` (the Saturday that ends the week), `location` and `value`.
   Set `STS_TARGET_FILE` to it.
3. **Settings.** In `src/config.py`: `MODELS` lists the models that are read, `_NON_TEAM` those that do not enter
   the training target (the ensemble that is corrected, other aggregates, baselines), and `STATE_POP` holds the
   population of every location, which sets the scale of the correction. Elsewhere: the name of the target
   (`wk inc flu hosp`) is written in `01_build_error_matrix.py`, `15b_build_per_model_quantiles.py` and
   `15_build_quantile_ensemble.py`; the neighbours of every location (`STATE_NEIGHBORS`) in
   `22b_gnn_leakfree.py`; the ensemble that is corrected and scored is named `FluSight-ensemble` in the training
   and scoring scripts. A season runs from October to May (`assign_season`).
4. **Input tables.** `python 01_build_error_matrix.py`, `python 15b_build_per_model_quantiles.py`,
   `python 15_build_quantile_ensemble.py` and `python build_truth_weekly.py` (the first four steps of
   `reproduce_tables.sh inputs`).
5. **Training.** `STS_GNN_CONFIG=GAT_1L_h32 bash _rerun_team9.sh <seed> team9 loso` (leave-one-season-out) or
   `... forward` (each season corrected with networks trained on earlier seasons only). The output folder holds
   `blend_3way_results_honest.csv`, one row per forecast (reference date, horizon, location) with the correction
   of each branch and of the blend in the unit of the target (`hybrid_correction` is the seasonal branch,
   `lstm_correction`, `gat_correction`, `blend_correction`) and the blend weights.
6. **Applying and scoring.** `_common_b3.apply_and_score` adds the correction to the 23 quantiles of a forecast
   (values below zero are set to zero) and returns the WIS, the absolute error and the interval coverage before
   and after; `_table1_rows_twosided.py` and `_seed_table.py` summarize them by horizon.

At least two seasons are needed. In the chronological design the first season is not corrected, the second
receives the seasonal branch alone (no earlier held-out season is available to estimate the blend weights), and
the full blend starts with the third.

## Reproducing the tables and figures

No training is needed.

```
bash fetch_inputs.sh                 # public inputs at the pinned versions, about 2.5 GB, into data/
# unpack the two zip files of the data archive here
cd src
bash reproduce_tables.sh             # inputs, tables, figures; a log per step in src/logs_reproduce/
```

The script prints one line `ok <step>` per step and ends with `0 step(s) failed`; it takes about 15 minutes after
the download.

`reproduce_tables.sh inputs` builds the input tables from the fetched repositories, `tables` recomputes the
tables and the numbers quoted in the text, `figures` draws the figures. Results go to `src/report/`; the LaTeX
bodies of the supplementary tables go to `src/report/r4_tables/`.

`STS_SOURCE_DATA=1 bash reproduce_tables.sh figures` also writes the values that the figures draw to
`src/report/source_data/`: one CSV file per panel or group of panels, named after the figure, and a list of the
files with a description of each (`manifest.csv`). These are the tables of the Source Data file of the paper; a
copy is in the data archive.

Figures S1, S3, S7 and S8 and the completeness counts of the ILI archive read the forecast files of the 21 ILI
component models (about 3 GB more): `bash fetch_inputs.sh ili-components` before `reproduce_tables.sh`, which then
takes about 10 minutes longer. Without them these steps are skipped.

## Re-running the corrections

Each chain is seeded (`STS_SEED`) and writes to its own folder. Run from `src/`, after
`bash reproduce_tables.sh inputs`.

```
# final run, one seed (0-4): LSTM -> GAT -> blend -> scores
STS_GNN_CONFIG=GAT_1L_h32 STS_RUN_LABEL=gat1l bash _rerun_team9.sh 0 team9 loso      # correction/_team9_gat1l_seed0/
STS_GNN_CONFIG=GAT_1L_h32 STS_RUN_LABEL=gat1l bash _rerun_team9.sh 0 team9 forward   # correction/_team9_forward_gat1l_seed0/

# an additional run: one line of variants/*.txt = the arguments of _variant_chain.sh
bash _variant_chain.sh fphase 0 loso STS_EXTRA_FEATS=lvl,gr1,gr2,nat                 # correction/v_fphase_loso_s0/

# ILI, fixed architectures (Table S28): one line of variants/ili.txt
bash _ili_chain.sh ilifix 0 loso STS_ILI_LSTM_CONFIG=LSTM_h32_l4 STS_ILI_GAT_CONFIG=GAT_1L_h32
```

`_rerun_team9.sh` writes its intermediate files to fixed paths in `correction/`, so do not run two of them in one
directory at the same time; `_variant_chain.sh` and `_ili_chain.sh` can run in parallel. The `submit_*.slurm`
files are the SLURM jobs used for the runs made on a GPU cluster (set the account, `STS_DIR` and
`STS_CONTAINER_DIR`). `variants/*.txt` lists the additional runs reported in the paper:

| List | Runs | Used in |
|---|---|---|
| `feat.txt` | `fphase` (observed-state features), `fall` (seven real-time signals) | Table S6, text |
| `named.txt` | `lag1` (inputs one week older), `own-*` (one finished ensemble corrected with its own residuals) | Tables S20, S24, S25 |
| `lto.txt` | `lto-*` (one team left out of training) | Table S25 |
| `rt.txt` | `rt2425`, `rt2526` (first-released observations) | Table S11 |
| `s4.txt` | `s4cal`, `s4onset` (four seasons, six-model pool) | text |
| `size.txt` | `trlarge*`, `trmedlarge` (networks trained on the largest jurisdictions) | text |
| `ili.txt` | `ilifix` (ILI, fixed architectures, five seeds) | Table S28 |

## Where each table and figure comes from

Paths are relative to `src/`. "Printed" means the numbers are in the log of the step (`logs_reproduce/`). The
names of the figure scripts follow the numbering of the first version of the paper.

### Main text

| Item | Scripts | Output |
|---|---|---|
| Fig. 1 | `paper_fig1_combined.py` | `report/paper_fig1_combined_team9_cvd.pdf` |
| Fig. 2 | schematic, drawn by hand | |
| Table 1, hospitalizations | `_table1_rows_twosided.py` | `report/table1_hosp_rows.tex` |
| Table 1, ILI | `53_honest_blend_eval.py`; `_r4_ili_tests.py` (p-values) | `report/honest_blend_eval.csv`; printed |
| Table 1, every test in full (number of pairs, Wilcoxon statistic, unrounded p-value) | `table1_tests.py` | `report/table1_tests.csv` |
| Fig. 3 | `_r4_seedmean.py`, `paper_fig4_5row.py` | `report/paper_fig4_5row_r1.pdf` |

### Supplementary tables

| Table | Scripts | Output |
|---|---|---|
| S1, S2, S4 | descriptive, no computation | |
| S3 | `_b3_sensitivity.py` (hospitalizations); `gen_si_tables.py` (ILI) | `report/batch3/fold_hyperparameters.csv`; printed |
| S5 | `_b3_table_s5.py` | `report/batch3/table_s5_nine_team_mean.csv` |
| S6 | `_r4_tables.py`; runs `fphase` | printed |
| S7 | `_r4_tables.py` | `report/r4/tab_s7_rows.tex` |
| S8 | `gen_si_tables.py` | printed |
| S9 | `_r4_ablation.sh`, `_r4_ablation_score.py` (hospitalizations); `50_ablation.py`, `gen_ablation_table.py` (ILI) | `report/r4/ablation_final.csv`, `report/ablation_results.csv` |
| S10 | `37b_subset_mc_leakfree.py` (command in `submit_subset_r1.slurm`), `_r4_subset_score.py` | `report/r4/subset_transfer_r1_runs.csv` |
| S11 | `pull_delphi_nhsn.py`, `build_realtime_obs.py`, `build_realtime_parquet.py`; runs `rt2425`, `rt2526`; `_r4_rt_score.py` | `report/r4_tables/backfill.tex` |
| S12 | `_seed_table.py` | `report/seed_table_forward_gat1l.csv`, `report/seed_table_loso_gat1l.csv` |
| S13 | `_seed_table.py` | `report/seed_table_*.csv` |
| S14 | `_shared_error.py` | `report/shared_error_team9.csv` |
| S15, S16 | `_bootstrap_decomp.py` | `report/bootstrap_ci_team9.csv`, `report/wis_decomposition_team9.csv` |
| S17 | `_simple_baselines.py`, `_b3_postproc.py` | `report/simple_baselines_team9.csv`, `report/batch3/postproc_baselines.csv` |
| S18 | `_b3_postproc.py` | `report/batch3/postproc_baselines.csv` |
| S19, S21, S23, S26 | `_b3_sensitivity.py` | `report/batch3/holiday_sensitivity.csv`, `phase_threshold_sensitivity.csv`, `aggregation_rules.csv`, `fold_hyperparameters.csv` |
| S20 | `_r4_more.py`, `_b3_sensitivity.py`; runs `lag1` | printed |
| S22 | `_b3_state_size.py` | `report/batch3/state_size_table.csv` |
| S24 | `_r4_named_table.py`; runs `own-*` | `report/r4_tables/named.tex` |
| S25 | `_b3_named_transfer.py`; runs `lto-*`, `own-*` | `report/batch3/named_transfer.csv` |
| S27 | `_b3_more_seasons.py`, `_b3_onset_align.py` | `report/batch3/more_seasons.csv`, `onset_alignment.csv` |
| S28 | `_b3_ili.py`, `_b3_ili_variants.py`; runs `ilifix` | `report/batch3/ili_baselines.csv`, `ili_variants_scores.csv` |

`_r4_build_tables.py` formats Tables S17 to S19, S21 to S23 and S25 to S28 from these files
(`report/r4_tables/*.tex`).

### Supplementary figures

| Figure | Scripts | Output |
|---|---|---|
| S1, S3 | `si_fig1_ili.py` (`SI_FIG1_HORIZON=0`, `2`) | `report/si_fig1_ili_h0.pdf`, `si_fig1_ili_h2.pdf` |
| S2 | `paper_fig1_combined.py` (`FIG1_HORIZON=2`) | `report/paper_fig1_combined_h2_team9_cvd.pdf` |
| S4 | `paper_fig3_national_performance.py` | `report/paper_fig3_national_performance_r1.pdf` |
| S5, S6 | `_r4_figs.py` | `report/si_fig_epiweek_profile.pdf`, `si_fig_improvement_vs_size.pdf` |
| S7, S8 | `si_fig1_ili.py` (`SI_FIG1_UNZOOM=1`) | `report/si_fig1_ili_h0_full.pdf`, `si_fig1_ili_h2_full.pdf` |

### Numbers quoted in the text

| Statement | Scripts |
|---|---|
| How often the safeguard changes the correction; share of weeks with all nine team models; the full blend against the seasonal branch alone, by season and seed | `text_numbers.py` |
| Observation available by the submission deadline | `_r4_calendar.py` |
| Transfer to models outside the training pool, survivorship, rank among submissions | `_b3_build_allmodels.py`, `_b3_allmodels.py` |
| Seven real-time signals; full pipeline on four seasons | `_b3_score_variants.py` (runs `fall`, `s4cal`, `s4onset`) |
| Networks trained on the largest jurisdictions | `_b3_size_train.py` |
| 2021-22 as a fifth fold | `_b3_more_seasons.py` |
| Alaska, Hawaii and Puerto Rico against the other jurisdictions | `_r4_more.py` |
| California and Washington by season; timing of the peak | `_r4_tables.py` |
| Completeness of the ILI archive | `_b3_ili_exclusions.py` |
| ILI: bootstrap intervals, shared errors, coverage, how often the safeguard changes the correction | `_b3_ili.py` |

## Notes

- **Seeds.** The hospitalization results are means over seeds 0 to 4 (three seeds for some additional runs; the
  table captions say which). A chain with a fixed seed gives the same files when it is repeated on the same
  machine and library versions. We have not tested whether a GPU or another PyTorch version gives identical
  files.
- **ILI.** The correction is trained on the residuals of the median of the point forecasts of the 21 component
  models (`27_old_data_prep.py`) and applied to the constant-weight ensemble of the archive, which is also the
  benchmark (`34b_build_cw_quantiles.py`); the constant-weight ensemble does not enter the training target. The
  ILI rows of Table 1 and the ILI parts of Tables S3, S8 and S9 and of Figs 3 and S4 come from the run of the
  first version of the paper, made before seeds were fixed. Its files are in the data archive
  (`old_flusight/hybrid_results.csv`, `lstm_best_results_leakfree.csv`, `gat_results_leakfree.csv`,
  `blend_3way_honest.csv`); running `28_old_hybrid.py`, `29b_old_lstm_leakfree.py`, `30b_old_gat_leakfree.py` and
  `31b_old_blend_honest.py` again gives slightly different networks. The seeded ILI runs are those of Table S28.
  Weeks are numbered as in the archive (`Model.Week`): the weeks after New Year continue from the last MMWR week
  of the first calendar year, which has 53 weeks in the 2014/15 season. The first version of the paper counted 52
  in every season and so paired the 2015 forecasts of that season with the observations of the week before; the
  ILI numbers of the revised paper differ from the first version for this reason and because the safeguard is now
  applied to the ILI corrections.
- **Safeguard.** The archived blend files of the final run, of the two control runs of Table S13 and of the ILI
  runs store the blend of the unclipped branches. The scoring scripts apply the safeguard of the paper (each
  branch clipped to one scale unit before blending; the weights are selected on the unclipped branches) when
  they read a blend file (`_common_b3.load_blend`, `_ili_blend.load_ili_blend`), so the tables are not affected.
  The files of the additional hospitalization runs, and of any new run of `_rerun_team9.sh`, `_ili_chain.sh` or
  `31b_old_blend_honest.py`, store the clipped blend.
- **Tables S9 and S26.** The generated rows of the hospitalization block of Table S9 print the best entry of each
  column in bold, which the manuscript does not. In Table S26 the four cells of the chronological 2024-25 fold
  were set to "n/a" by hand in the manuscript.
- **Fig. 2** is a schematic and has no script.
- **Prospective record.** Not a table of the paper: `prospective_record.py` scores the two forecasts we submit
  every week to the CDC FluSight forecast hub in 2026-27 (`CU-STS_base`, the uncorrected ensemble, and
  `CU-STS_Residual`, the same ensemble after the correction) against the hub's target data. The record reported
  during peer review uses the snapshot of 2 December 2026 and the reference dates 10 October to 28 November 2026
  (`reproduce_tables.sh` runs it with `--asof 2026-12-02`; `bash fetch_inputs.sh live` fetches the files).
- **Tags in comments.** Tags such as `R2#9` refer to the reviewer comment an analysis answers (reviewer 2,
  comment 9); `_b3_` and `_r4_` in file names are the labels of the revision rounds in which a script was written.

## Scripts of the first version

These scripts produced the first version of the paper and are kept for reference; no table or figure of the
revised manuscript depends on them: `16_lstm_tuning.py`, `16d_lstm_h0lookback_obs.py`, `17_wis_evaluation.py`,
`20_blend_hybrid_lstm.py`, `22_gnn_spatial.py`, `22d_gnn_leakfree_obs.py`, `23_blend_with_gat.py`,
`27b_old_build_quantiles.py`, `29c_old_lstm_h0lookback.py`, `29d_old_lstm_h0lookback_obs.py`, `30_old_gat.py`,
`31_old_blend.py`, `33_old_vs_cdc_ensemble.py`, `34_old_improve_wis.py`, `37_subset_mc.py`,
`39_subset_mc_wis.py`, `40_old_subset_mc.py`, `41_old_subset_mc_wis.py`, `46_hospi_vs_flusight_ens.py`,
`47_ili_vs_cw.py`, `51_backfill.py`, `compute_rt_wis_AB.py`, `compute_transfer_wis_clip.py`,
`fig2_v2_insets.py`, `find_umap_seeds.py`, `gen_secondary_benchmark.py`.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The third-party data stay under the licences of their
providers (`data/README.md`). To cite the code, use the DOI of its Zenodo record; to cite the method, cite the
paper.
