#!/bin/bash
# Rebuild the tables and the numbers quoted in the text from the archived runs. Nothing is trained.
# Before: `bash ../fetch_inputs.sh` (third-party inputs) and unpack the data archive at the repository root.
#   bash reproduce_tables.sh             inputs, tables and figures
#   bash reproduce_tables.sh inputs      input tables, built from the fetched repositories
#   bash reproduce_tables.sh tables      tables and text numbers (the input tables must exist)
#   bash reproduce_tables.sh figures     figures (after `tables`)
# Every step writes logs_reproduce/<step>.log; a failed step is reported and the script goes on.
# The table and figure each step belongs to is given in ../README.md.
set -u
cd "$(dirname "$0")"
PY=${STS_PYTHON:-python}
mkdir -p logs_reproduce report/batch3 report/r4 report/r4_tables
L5=(correction/_team9_gat1l_seed[0-4]/blend_3way_results_honest.csv)           # final run, leave-one-season-out, five seeds
F5=(correction/_team9_forward_gat1l_seed[0-4]/blend_3way_results_honest.csv)   # final run, chronological, five seeds
ILI=${STS_ILI_ARCHIVE:-../data/cdc-flusight-ensemble}
fail=0
step() {
  local name=$1
  shift
  if "$@" > "logs_reproduce/$name.log" 2>&1; then echo "ok      $name"; else echo "FAILED  $name   (logs_reproduce/$name.log)"; fail=$((fail + 1)); fi
}

inputs() {
  step 01_error_matrix       $PY 01_build_error_matrix.py
  step 15b_model_quantiles   $PY 15b_build_per_model_quantiles.py
  step 15_quantile_ensemble  $PY 15_build_quantile_ensemble.py
  step truth_weekly          $PY build_truth_weekly.py
  step realtime_obs          $PY build_realtime_obs.py
  step realtime_tables       $PY build_realtime_parquet.py
  step all_models            $PY _b3_build_allmodels.py
  step four_seasons          $PY _b3_build_4s.py
  step ili_prepared          $PY 27_old_data_prep.py
  step ili_cw_quantiles      $PY 34b_build_cw_quantiles.py
  if [ -d "$ILI/model-forecasts/component-models" ]; then
    step ili_model_quantiles $PY 27c_per_model_quantiles_ili.py
  else
    echo "skipped ili_model_quantiles (component models not fetched: bash ../fetch_inputs.sh ili-components)"
  fi
}

tables() {
  # main text
  step table1_hosp           $PY _table1_rows_twosided.py "${L5[@]}"
  step table1_ili            $PY 53_honest_blend_eval.py
  step table1_ili_tests      $PY _r4_ili_tests.py
  step table1_tests          $PY table1_tests.py
  step seed_mean             $PY _r4_seedmean.py
  # supplementary tables
  step sensitivity           $PY _b3_sensitivity.py
  step si_tables_ili         $PY gen_si_tables.py
  step nine_team_mean        $PY _b3_table_s5.py
  step r4_tables             $PY _r4_tables.py
  step ablation_blends       bash _r4_ablation.sh
  step ablation_hosp         $PY _r4_ablation_score.py
  step ablation_ili          $PY 50_ablation.py
  step ablation_ili_rows     $PY gen_ablation_table.py
  step subset_transfer       $PY _r4_subset_score.py
  step realtime              $PY _r4_rt_score.py
  step seeds_loso            $PY _seed_table.py loso_gat1l "${L5[@]}"
  step seeds_forward         $PY _seed_table.py forward_gat1l "${F5[@]}"
  step seeds_selected_gat    $PY _seed_table.py loso_select_23b_iso correction/_team9_seed[0-4]/blend_3way_results_honest.csv
  step seeds_all12           $PY _seed_table.py all12_select_local correction/_all12_seed[0-2]/blend_3way_results_honest.csv
  step shared_error          $PY _shared_error.py correction/_team9_gat1l_seed0/blend_3way_results_honest.csv
  step bootstrap             $PY _bootstrap_decomp.py "${L5[@]}"
  step bootstrap_block2      env STS_BOOT_BLOCK=2 $PY _bootstrap_decomp.py "${L5[@]}"
  step bootstrap_block8      env STS_BOOT_BLOCK=8 $PY _bootstrap_decomp.py "${L5[@]}"
  step simple_baselines      $PY _simple_baselines.py
  step postprocessing        $PY _b3_postproc.py
  step lag_and_isolated      $PY _r4_more.py
  step state_size            $PY _b3_state_size.py
  step named_ensembles       $PY _r4_named_table.py
  step leave_team_out        $PY _b3_named_transfer.py
  step more_seasons          $PY _b3_onset_align.py
  step prospective           $PY prospective_record.py --asof 2026-12-02
  step ili_extra             $PY _b3_ili_variants.py
  # numbers quoted in the text
  step all_hub_models        $PY _b3_allmodels.py
  step variants              $PY _b3_score_variants.py
  step size_training         $PY _b3_size_train.py
  step calendar              $PY _r4_calendar.py
  step text_numbers          $PY text_numbers.py
  if [ -d "$ILI/model-forecasts/component-models" ]; then step ili_exclusions $PY _b3_ili_exclusions.py; fi
  # LaTeX bodies of the supplementary tables -> report/r4_tables/
  step latex_tables          $PY _r4_build_tables.py
}

figures() {
  step fig1                  env FIG1_POOL=team9 FIG1_STYLE=cvd FIG1_PAIRWISE=1 $PY paper_fig1_combined.py
  step figS2                 env FIG1_HORIZON=2 FIG1_POOL=team9 FIG1_STYLE=cvd FIG1_PAIRWISE=1 $PY paper_fig1_combined.py
  step fig3                  env FIG4_REV=1 FIG4_BLEND=correction/_r4_final_seedmean.csv $PY paper_fig4_5row.py
  step figS4                 env FIG3_REV=1 FIG3_BLEND=correction/_r4_final_seedmean.csv $PY paper_fig3_national_performance.py
  step figS5_S6              $PY _r4_figs.py
  if [ -f old_flusight/per_model_quantiles_ili.parquet ]; then
    step figS1               env SI_FIG1_HORIZON=0 $PY si_fig1_ili.py
    step figS3               env SI_FIG1_HORIZON=2 $PY si_fig1_ili.py
    step figS7               env SI_FIG1_HORIZON=0 SI_FIG1_UNZOOM=1 $PY si_fig1_ili.py
    step figS8               env SI_FIG1_HORIZON=2 SI_FIG1_UNZOOM=1 $PY si_fig1_ili.py
  else
    echo "skipped figS1, figS3, figS7, figS8 (old_flusight/per_model_quantiles_ili.parquet missing: fetch ili-components, then 'inputs')"
  fi
}

case "${1:-all}" in
  inputs) inputs ;;
  tables) tables ;;
  figures) figures ;;
  all) inputs; tables; figures ;;
  *) echo "usage: bash reproduce_tables.sh [inputs|tables|figures|all]" >&2; exit 2 ;;
esac
echo "$fail step(s) failed"
[ "$fail" -eq 0 ]
