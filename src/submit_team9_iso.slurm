#!/bin/bash
#SBATCH --account=CHANGE_ME          # your allocation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=sts_iso
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# usage: STS_DIR=<directory of the scripts> STS_CONTAINER_DIR=<containers> sbatch submit_team9_iso.slurm <SEED> [POOL]
# <STS_DIR>/pylibs holds the packages the container lacks (pip install --target pylibs epiweeks pyarrow).
# The container needs a GPU it has kernels for (pytorch 2.7.0 does not support cuda capability 7.0, e.g. V100 cards:
# the training scripts stop at once with "no kernel image is available"); exclude such nodes on your cluster.
# Isolated variant of submit_team9.slurm. The chain (16c -> 22b -> 23b -> 53) writes its intermediates to fixed
# canonical paths (correction/best_tuned_results_h0lookback.csv, gnn_results_leakfree.csv, ...), so concurrent seed
# jobs in one directory would overwrite each other's inputs. Each job therefore runs in its own copy of the
# working directory, <STS_DIR>_<POOL>_s<SEED>, and copies correction/_<POOL>_seed<SEED>/ back.
SEED=${1:-0}
POOL=${2:-team9}
case "$SEED" in ''|*[!0-9]*) echo "bad SEED '$SEED' (must be an integer)"; exit 2;; esac
MAIN=${STS_DIR:?set STS_DIR to the directory that holds the scripts}
WORK=${MAIN}_${POOL}_s$SEED
set -e
rsync -a --delete --exclude '/correction/_team9_seed*' --exclude '/correction/_all12_seed*' --exclude '/logs' "$MAIN/" "$WORK/"
cd "$WORK"
module load apptainer/1.5.0
SIF=${STS_CONTAINER_DIR:?set STS_CONTAINER_DIR to the directory that holds the pytorch-<version>.sif containers}/pytorch-2.7.0.sif
echo "SEED=$SEED POOL=$POOL host=$(hostname) work=$WORK"; nvidia-smi -L
apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $SIF python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())"
set +e
apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $SIF bash _rerun_team9.sh $SEED $POOL
rc=$?
mkdir -p "$MAIN/correction/_${POOL}_seed$SEED"
rsync -a "$WORK/correction/_${POOL}_seed$SEED/" "$MAIN/correction/_${POOL}_seed$SEED/"
if [ $rc -ne 0 ]; then echo "=== FAILED $POOL seed $SEED (chain rc=$rc; only the logs were copied back) ==="; exit $rc; fi
md5sum "$WORK"/correction/_${POOL}_seed$SEED/*.csv
echo "=== DONE $POOL seed $SEED ==="
