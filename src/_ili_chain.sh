#!/bin/bash
# ILI chain (revision batch 3): LSTM (29b) -> GAT (30b) -> blend (_ili_blend_cv.py); results in old_flusight/v_<NAME>_<MODE>_s<SEED>/
#   bash _ili_chain.sh NAME SEED MODE [KEY=VAL ...]   e.g. STS_ILI_LSTM_CONFIG=LSTM_h32_l4 STS_ILI_GAT_CONFIG=GAT_1L_h32
set -u
NAME=$1; SEED=$2; MODE=$3; shift 3
cd "$(dirname "$0")"
export STS_SEED=$SEED STS_CV_MODE=$MODE
for kv in "$@"; do export "$kv"; done
OUT=old_flusight/v_${NAME}_${MODE}_s${SEED}
mkdir -p "$OUT"
export STS_ILI_DIR="$OUT"
PY=${STS_PYTHON:-python}
if [ -f "$OUT/DONE" ]; then echo "[$NAME $MODE s$SEED] already done"; exit 0; fi
env | grep "^STS_" | sort > "$OUT/env.txt"
for st in 29b_old_lstm_leakfree 30b_old_gat_leakfree _ili_blend_cv; do
  $PY $st.py > "$OUT/log_$st.txt" 2>&1; rc=$?
  echo "[$NAME $MODE s$SEED $(date +%H:%M:%S)] $st exit $rc"
  if [ $rc -ne 0 ]; then tail -n 5 "$OUT/log_$st.txt"; echo "FAILED at $st" > "$OUT/FAILED"; exit 1; fi
done
rm -f "$OUT/FAILED"; date > "$OUT/DONE"
