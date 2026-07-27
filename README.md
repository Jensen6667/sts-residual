# STS-Residual

Code for *Learning shared forecast-error structure to improve ensemble forecasts of seasonal
respiratory outbreaks* (Qin, Du & Pei, 2026).

Component models in a forecasting ensemble share systematic errors that averaging can't remove:
they tend to under-predict during epidemic growth and over-predict just after peaks. STS-Residual
learns that shared residual from past forecasts and shifts the ensemble to cancel it. The
correction has three parts (a seasonal epiweek-mean term, a temporal LSTM, and a spatial GAT),
combined by a per-horizon adaptive blend and applied by shifting every quantile of the base
ensemble.

Tested on CDC FluSight influenza hospitalization forecasts (2023-24 to 2025-26) and FluSight
Network ILI forecasts (2010-11 to 2016-17), leave-one-season-out, scoring WIS, MAE and coverage.

Preprint: https://doi.org/10.64898/2026.07.20.26358508 (medRxiv). Zenodo archive: doi TBD.

## Setup

```
pip install -r requirements.txt
```

Python 3.9+; `torch` drives the LSTM/GAT (a GPU helps but isn't needed). Everything lives in
`src/` and imports a shared `config.py`, so run scripts from the repo root as
`python src/<script>.py`. Paths default to this repo and can be pointed elsewhere with the env
vars in `src/config.py`; the hospitalization normalization used in the paper is
`STS_SCALE_MODE=pop`.

## Data

No input data is shipped here; it is all public third-party data. `data/README.md` has the
sources (CDC FluSight hub, the FluSight Network `cdc-flusight-ensemble` archive, and NHSN
admission vintages from the Delphi Epidata API) and where to drop each file.

## What runs what

**Data prep**
`01_build_error_matrix.py` (hospi errors); `15_build_quantile_ensemble.py`,
`15b_build_per_model_quantiles.py` (hospi quantiles); `27b_old_build_quantiles.py`,
`27c_per_model_quantiles_ili.py` (ILI quantiles); `build_realtime_parquet.py`,
`build_realtime_obs.py` (NHSN first-released vintages).

**Correction: hospitalization**
LSTM `16c_lstm_h0lookback.py` (the variant used in the paper; `16_`, `16d_` are the tuning and
observed-state versions); GAT `22b_gnn_leakfree.py` (`22_`, `22d_` earlier / observed-state);
blend `23b_blend_honest.py` (`20_`, `23_` earlier).

**Correction: ILI**
`28_old_hybrid.py`, `29c_old_lstm_h0lookback.py`, `30b_old_gat_leakfree.py`,
`31b_old_blend_honest.py` (the `29d`/`30`/`31` files are earlier or observed-state variants).

**Evaluation**
`46_hospi_vs_flusight_ens.py` (headline hospi WIS/MAE/coverage vs FluSight-ensemble);
`47_ili_vs_cw.py` (ILI vs constant-weight); `53_honest_blend_eval.py` (the detailed SI
performance tables); `50_ablation.py` (branch ablation); `gen_secondary_benchmark.py`
(mean-of-12 benchmark); `gen_ablation_table.py`, `gen_si_tables.py` (format the LaTeX SI tables).

**Robustness**
composition: `37_subset_mc.py` + `39_subset_mc_wis.py` (hospi), `40_old_subset_mc.py` +
`41_old_subset_mc_wis.py` (ILI); transfer: `37b_subset_mc_leakfree.py` +
`compute_transfer_wis_clip.py`. real-time / backfill: `pull_delphi_nhsn.py` →
`compute_rt_wis_AB.py` (hospi), `51_backfill.py` (ILI).

**Figures**
`paper_fig1_combined.py`, `paper_fig3_national_performance.py`, `paper_fig4_5row.py`,
`si_fig1_ili.py`, and `fig2_v2_insets.py` (the inset panels of the Fig 2 framework diagram; the
diagram itself is assembled separately). `find_umap_seeds.py` picks the Fig 1 seeds.

## A typical run

```
python src/01_build_error_matrix.py
python src/15_build_quantile_ensemble.py
python src/15b_build_per_model_quantiles.py
STS_SCALE_MODE=pop python src/16c_lstm_h0lookback.py
STS_SCALE_MODE=pop python src/22b_gnn_leakfree.py
STS_SCALE_MODE=pop python src/23b_blend_honest.py
python src/46_hospi_vs_flusight_ens.py          # headline numbers
python src/paper_fig1_combined.py               # figures -> figures/
```

ILI is the same shape with the `27-31` scripts; the robustness and SI-table scripts are the ones
listed above. NHSN vintages need a key:
`DELPHI_API_KEY=<key> python src/pull_delphi_nhsn.py` (never commit the key).

## License

MIT license, see `LICENSE`.
