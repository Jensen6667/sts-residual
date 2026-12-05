#!/bin/bash
#SBATCH --account=CHANGE_ME          # your allocation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=sts_team9
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Example SLURM job for one seed of the main chain on a GPU node (the paper's final run was done on a CPU instead; see README).
# usage: STS_DIR=<directory of the scripts> STS_CONTAINER_DIR=<containers> sbatch submit_team9.slurm <SEED>
# <STS_DIR>/pylibs holds the packages the container lacks (pip install --target pylibs epiweeks pyarrow).
SEED=${1:-0}
MAIN=${STS_DIR:?set STS_DIR to the directory that holds the scripts}
cd "$MAIN"
mkdir -p logs
module load apptainer/1.5.0
SIF=${STS_CONTAINER_DIR:?set STS_CONTAINER_DIR to the directory that holds the pytorch-<version>.sif containers}/pytorch-2.7.0.sif
echo "SEED=$SEED  host=$(hostname)"; nvidia-smi | head -12
apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $SIF python -c "import torch, pandas, pyarrow, epiweeks, sklearn, scipy; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'pandas', pandas.__version__)"
apptainer exec --nv --env PYTHONPATH=$MAIN/pylibs $SIF bash _rerun_team9.sh $SEED
echo "=== DONE seed $SEED ==="
