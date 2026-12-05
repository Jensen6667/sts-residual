#!/bin/bash
# Revision 2026-11-17: branch ablation on the final run (nine-team target, GAT fixed, five seeds). Re-runs only the blend
# (23c, a few seconds) with the branches restricted; the stored LSTM / GAT predictions of each seed are reused.
#   bash _r4_ablation.sh            -> correction/_r4_ablation/<MODE>_<BRANCHES>_s<SEED>.csv
set -u
cd "$(dirname "$0")"
export STS_SCALE_MODE=pop STS_TARGET_POOL=team9 STS_CLIP=1
mkdir -p correction/_r4_ablation
for MODE in loso forward; do
  if [ "$MODE" = forward ]; then export STS_INNER_HONEST=1; SRC=_team9_forward_gat1l_seed; else export STS_INNER_HONEST=0; SRC=_team9_gat1l_seed; fi
  export STS_CV_MODE=$MODE
  for SEED in 0 1 2 3 4; do
    D=correction/${SRC}${SEED}
    for BR in S T G S,T S,G T,G S,T,G; do
      TAG=$(echo $BR | tr -d ',')
      OUT=correction/_r4_ablation/${MODE}_${TAG}_s${SEED}.csv
      [ -f "$OUT" ] && continue
      STS_BLEND_BRANCHES=$BR STS_LSTM_FILE=$D/best_tuned_results_h0lookback.csv STS_GAT_FILE=$D/gnn_results_leakfree.csv STS_BLEND_OUT=$OUT python 23c_blend_cv.py > correction/_r4_ablation/log_${MODE}_${TAG}_s${SEED}.txt 2>&1 || echo "FAILED $MODE $BR $SEED"
    done
  done
done
ls correction/_r4_ablation/*.csv | grep -v weights | wc -l
