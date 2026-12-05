#!/bin/bash
# Revision rerun: training target = mean of the 9 team models (R2#5), truth refreshed to final values, season
# 2025-26 to its end (R2#20), deterministic seed (R1#4 / R2#7). Runs the main chain and keeps the outputs in
# correction/_<POOL>[_<MODE>]_seed<SEED>/ ; canonical files are restored afterwards.
#   bash _rerun_team9.sh [SEED] [POOL] [MODE]
#     POOL = team9 (default) | all12 (same data, old 12-model target: isolates the target change)
#     MODE = loso (default, v1 cross-validation) | forward (expanding window: train on earlier seasons only)
#   env STS_BLEND=23c_blend_cv.py (default; fast, honest inner validation) | 23b_blend_honest.py (v1 code, ~1.5 h)
#       STS_INNER_HONEST (default: 0 for loso = v1 behaviour, 1 for forward) and STS_GNN_CONFIG are passed through
#       (see 23c_blend_cv.py / 22b_gnn_leakfree.py); STS_RUN_LABEL=<tag> is appended to the output directory name.
# NEVER run two instances in one directory: the chain writes its intermediates to fixed canonical paths.
set -u
SEED=${1:-0}
POOL=${2:-team9}
MODE=${3:-loso}
BLEND=${STS_BLEND:-23c_blend_cv.py}
LABEL=${STS_RUN_LABEL:-}
cd "$(dirname "$0")"
if [ "$MODE" = loso ]; then OUT=correction/_${POOL}${LABEL:+_$LABEL}_seed$SEED; else OUT=correction/_${POOL}_${MODE}${LABEL:+_$LABEL}_seed$SEED; fi
BK=correction/_canonical_2026-07
mkdir -p $OUT $BK
CANON="best_tuned_results_h0lookback.csv tuning_summary_h0lookback.csv gnn_results_leakfree.csv gnn_summary_leakfree.csv blend_3way_results_honest.csv blend_hybrid_gat_results.csv blend_lstm_gat_results.csv"
for f in $CANON; do [ -f correction/$f ] && cp -n correction/$f $BK/ 2>/dev/null; done
export STS_SCALE_MODE=pop STS_TARGET_POOL=$POOL STS_SEED=$SEED STS_CV_MODE=$MODE
if [ "$MODE" = forward ]; then export STS_INNER_HONEST=${STS_INNER_HONEST:-1}; else export STS_INNER_HONEST=${STS_INNER_HONEST:-0}; fi
log() { echo "[$POOL $MODE seed$SEED $(date '+%H:%M:%S')] $*"; }
log "blend script $BLEND; STS_INNER_HONEST=$STS_INNER_HONEST; STS_GNN_CONFIG=${STS_GNN_CONFIG:-(select)}; out $OUT"
restore() { for f in $CANON; do cp -f $BK/$f correction/$f 2>/dev/null; done; cp -f $BK/honest_blend_eval.csv report/honest_blend_eval.csv 2>/dev/null; }
# step NAME CMD...: run one stage; on a non-zero exit restore the canonical files and abort, so that a later stage can
# never blend the LSTM / GAT files left by an earlier run. Log file = log_<NAME>.txt; the blend keeps the historical
# name log_23b.txt.
step() { local name=$1; shift; "$@" > $OUT/log_$name.txt 2>&1; local rc=$?; log "$name exit $rc"
  if [ $rc -ne 0 ]; then tail -n 5 $OUT/log_$name.txt; restore; log "FAILED at $name (rc=$rc): canonical files restored; $OUT holds only the logs"; exit 1; fi; }
log "1/4 LSTM (16c)";  step 16c python 16c_lstm_h0lookback.py
log "2/4 GAT (22b)";   step 22b python 22b_gnn_leakfree.py
log "3/4 blend ($BLEND)"; step 23b python $BLEND
log "4/4 eval (53)";   step 53 python 53_honest_blend_eval.py
for f in $CANON; do cp -f correction/$f $OUT/ 2>/dev/null; done
cp -f correction/blend_3way_results_honest_weights.csv $OUT/ 2>/dev/null
cp -f report/honest_blend_eval.csv $OUT/honest_blend_eval.csv 2>/dev/null
python - <<'PYEOF' || true
import pandas as pd, os, sys
seed = os.environ.get("STS_SEED", "0")
d = pd.read_csv("report/honest_blend_eval.csv"); h = d[d["dataset"] == "hospi"]
pool = os.environ.get("STS_TARGET_POOL", "team9"); mode = os.environ.get("STS_CV_MODE", "loso")
print(f"########## {pool} {mode} seed{seed}: honest blend vs FluSight-ensemble (final truth, full 2025-26) ##########")
for scope in ["Pooled", "National", "Sub-national"]:
    s = h[(h["scope"] == scope) & (h["tag"] == "honest")].sort_values("horizon")
    if len(s): print(f"{scope:12s} WIS%: {[round(x,1) for x in s['wis_imp%']]}  MAE%: {[round(x,1) for x in s['mae_imp%']]}")
PYEOF
restore
log "DONE: outputs in $OUT; canonical files restored"
