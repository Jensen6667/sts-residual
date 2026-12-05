#!/bin/bash
#SBATCH --account=CHANGE_ME          # your allocation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=sts_subset_r1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# <STS_DIR>/pylibs holds the packages the container lacks (pip install --target pylibs epiweeks pyarrow).
# Revision (2026-11-17): subset-transfer experiment (SI Table S10) re-run on the refreshed data, 2025-26 to its end.
# Same invocation as the June run (7 of 9 team models drawn per season, ensemble-only inputs, 10 iterations), no date cutoff.
MAIN=${STS_DIR:?set STS_DIR to the directory that holds the scripts}
cd $MAIN
module load apptainer/1.5.0
echo "host=$(hostname) $(date)"; nvidia-smi -L
SIF=
for v in 2.9.0 2.11.0 2.13.0; do
  c=${STS_CONTAINER_DIR:?set STS_CONTAINER_DIR to the directory that holds the pytorch-<version>.sif containers}/pytorch-$v.sif
  if apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $c python -c "import torch, pandas, pyarrow, epiweeks; assert torch.cuda.is_available(); print('container', '$v', 'torch', torch.__version__)"; then SIF=$c; break; fi
done
if [ -z "$SIF" ]; then echo 'no usable pytorch container'; exit 3; fi
apptainer exec --nv --env STS_SCALE_MODE=pop --env SUBSET_MC_CUTOFF=none --env PYTHONPATH=$MAIN/pylibs $SIF \
  python 37b_subset_mc_leakfree.py --mc 10 --per-season-models --ensemble-only --fixed '' --n 7 --out correction/subset_mc_transfer_r1
rc=$?
if [ $rc -eq 0 ]; then echo "=== DONE subset r1 $(date) ==="; else echo "=== FAILED subset r1 rc=$rc $(date) ==="; fi
exit $rc
