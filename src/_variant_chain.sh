#!/bin/bash
# Variant runner (revision batch 3, 2026-11-11): LSTM (16c) -> GAT (22b) -> blend (23c) with all intermediates in
# correction/v_<NAME>_<MODE>_s<SEED>/ (STS_CORR_DIR), so several variants can run concurrently in one code directory.
#   bash _variant_chain.sh NAME SEED MODE [KEY=VAL ...]
#     MODE = loso | forward; KEY=VAL pairs are exported (e.g. STS_DROP_MODEL=CU-ensemble STS_EXTRA_FEATS=lvl,gr1,gr2)
# Defaults: STS_SCALE_MODE=pop STS_TARGET_POOL=team9 STS_GNN_CONFIG=GAT_1L_h32 STS_CLIP=1; STS_INNER_HONEST 0 (loso) / 1 (forward).
set -u
NAME=$1; SEED=$2; MODE=$3; shift 3
cd "$(dirname "$0")"
export STS_SCALE_MODE=pop STS_TARGET_POOL=team9 STS_GNN_CONFIG=GAT_1L_h32 STS_CLIP=1 STS_SEED=$SEED STS_CV_MODE=$MODE
if [ "$MODE" = forward ]; then export STS_INNER_HONEST=1; else export STS_INNER_HONEST=0; fi
for kv in "$@"; do export "$kv"; done
OUT=correction/v_${NAME}_${MODE}_s${SEED}
mkdir -p "$OUT"
export STS_CORR_DIR="$OUT"
PY=${STS_PYTHON:-python}
log() { echo "[$NAME $MODE s$SEED $(date '+%H:%M:%S')] $*"; }
if [ -f "$OUT/DONE" ]; then log "already done"; exit 0; fi
env | grep '^STS_' | sort > "$OUT/env.txt"
for st in 16c_lstm_h0lookback 22b_gnn_leakfree 23c_blend_cv; do
  tag=${st%%_*}
  $PY $st.py > "$OUT/log_$tag.txt" 2>&1; rc=$?
  log "$st exit $rc"
  if [ $rc -ne 0 ]; then tail -n 5 "$OUT/log_$tag.txt"; echo "FAILED at $st" > "$OUT/FAILED"; exit 1; fi
done
rm -f "$OUT"/*.png "$OUT/FAILED"
date > "$OUT/DONE"
log "DONE -> $OUT"
